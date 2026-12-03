import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit

from src import repo2dataset


CLI = Path(__file__).resolve().parents[1] / "src" / "repo2dataset.py"
REPO = "example/sample"
DIFF = b"""diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -1 +1 @@
-value = 0
+value = 1
"""


def read_export(output):
    rows = [json.loads(line) for line in (output / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    return rows, manifest


class GitHubExportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def test_cli_converts_url_and_refreshes_existing_dataset(self):
        source = self.root / "source"
        source.mkdir()
        env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                   GIT_CONFIG_COUNT="1")
        env["GIT_CONFIG_KEY_0"] = f"url.{source.as_uri()}.insteadOf"
        env["GIT_CONFIG_VALUE_0"] = f"https://github.com/{REPO}.git"

        def git(*args):
            return subprocess.check_output(
                ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
                cwd=source, env=env, stderr=subprocess.PIPE,
            ).decode("utf-8").strip()

        git("init", "--quiet")
        (source / "tests").mkdir()
        (source / "tests" / "helpers.py").write_bytes(b"helper = True\n")
        (source / "app.py").write_bytes(b"value = 0\n")
        (source / "binary.py").write_bytes(b"\x00\xff")
        if os.name != "nt":
            (source / "alias.py").symlink_to("app.py")
        git("add", ".")
        git("commit", "--quiet", "-m", "Initial version")
        (source / "app.py").write_bytes(b"value = 1\n")
        git("commit", "--quiet", "-am", "Fix the default value")

        output = self.root / "dataset"
        cmd = [
            sys.executable, str(CLI), "extract", "--repo", f"https://github.com/{REPO}.git/",
            "--pr-limit", "0", "--output", str(output),
        ]

        def run_success(*options):
            result = subprocess.run(cmd + list(options), env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            rows, manifest = read_export(output)
            self.assertEqual(manifest["total"], len(rows))
            self.assertEqual(manifest["by_source"], Counter(row["source"] for row in rows))
            self.assertEqual(manifest["revisions"][REPO], git("rev-parse", "HEAD"))
            return rows

        rows = run_success()
        self.assertEqual([row["source"] for row in rows], ["code", "commit"])
        self.assertEqual(rows[0]["path"], "app.py")
        self.assertEqual(rows[0]["response"], "value = 1\n")
        self.assertIn("\n@@ ", rows[1]["response"])
        self.assertIn("+value = 1", rows[1]["response"])
        self.assertEqual(run_success(), rows)

        updated = 'value = "café"\n'
        (source / "app.py").write_bytes(updated.encode("utf-8"))
        git("commit", "--quiet", "-am", "Update example")
        rows = run_success("--include-tests", "--code-only")
        self.assertEqual({row["path"]: row["response"] for row in rows},
                         {"app.py": updated, "tests/helpers.py": "helper = True\n"})

        invalid = subprocess.run(cmd + ["--repo", "https://example.invalid/example/sample"],
                                 env=env, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertNotIn("Traceback", invalid.stderr)
        self.assertEqual(read_export(output)[0], rows)

        source.rename(self.root / "unavailable-source")
        failed = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("Git clone failed", failed.stderr)
        self.assertEqual(read_export(output)[0], rows)

    def test_merged_prs_emit_real_diffs_and_failed_rebuild_preserves_export(self):
        def respond(request, timeout):
            url = urlsplit(request.full_url)
            self.assertEqual(url.hostname, "api.github.com")
            if url.path == "/search/issues":
                self.assertEqual(parse_qs(url.query)["q"], [f"repo:{REPO} is:pr is:merged"])
                items = [
                    {"number": 5, "title": "Correct default", "labels": [{"name": "bug"}], "body": "Use 1."},
                    {"number": 6, "title": "Update README"},
                    {"number": 7, "title": "Fix binary fixture"},
                ]
                return io.BytesIO(json.dumps({"items": items}).encode("utf-8"))
            self.assertEqual(request.get_header("Accept"), "application/vnd.github.diff")
            if url.path == f"/repos/{REPO}/pulls/5":
                return io.BytesIO(DIFF)
            self.assertEqual(url.path, f"/repos/{REPO}/pulls/7")
            return io.BytesIO(b"diff --git a/test.bin b/test.bin\nBinary files differ\n")

        output = self.root / "dataset"
        options = {"include_code": False, "include_commits": False, "log": lambda _: None}
        with patch.object(repo2dataset, "urlopen", side_effect=respond):
            repo2dataset.build_dataset([REPO], output, **options)
        rows, manifest = read_export(output)
        self.assertEqual(manifest["by_source"], {"pr": 1})
        self.assertEqual([(row["ref"], row["response"]) for row in rows], [("#5", DIFF.decode())])
        files = sorted(output.iterdir())
        before = [file.read_bytes() for file in files]

        with patch.object(repo2dataset, "urlopen", side_effect=URLError("network unavailable")):
            with self.assertRaisesRegex(repo2dataset.DatasetError, "network unavailable"):
                repo2dataset.build_dataset([REPO], output, **options)
        self.assertEqual(sorted(output.iterdir()), files)
        self.assertEqual([file.read_bytes() for file in files], before)


if __name__ == "__main__":
    unittest.main()
