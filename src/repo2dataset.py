#!/usr/bin/env python3
"""Turn GitHub repos into AI training datasets.

Exports source files, merged bug-fix pull requests, and fix commits
as structured JSONL examples.

Repo discovery sources:
  - github : GitHub API search (default, needs GITHUB_TOKEN for high limits)
  - hf     : 40M repo metadata dataset on HuggingFace (pip install datasets)

Usage:
  python src/repo2dataset.py search --source hf --language python --limit 5
  python src/repo2dataset.py extract --repo gruns/icecream --output ./dataset
  python src/repo2dataset.py all --source hf --language python --domain cli --output ./dataset
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

GITHUB_API = "https://api.github.com"
REPO_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+")
FIX_WORDS = re.compile(r"\b(?:bug(?:s|fix(?:es)?)?|fix(?:es|ed|ing)?|hotfix|"
                       r"patch|resolv(?:e|es|ed|ing)|error(?:s)?|crash(?:es|ed|ing)?)\b",
                       re.IGNORECASE)
SOURCE_SUFFIXES = {
    ".py", ".pyi", ".rs", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".go",
    ".java", ".rb", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".cs", ".kt",
    ".kts", ".swift", ".scala", ".zig", ".rl", ".sh", ".bash", ".zsh", ".ps1",
    ".php", ".lua", ".cu", ".cuh", ".sql", ".html", ".css", ".vue", ".svelte",
    ".dart", ".ex", ".exs", ".r", ".jl", ".pl", ".cmake",
}
SOURCE_FILENAMES = {"makefile", "cmakelists.txt", "dockerfile"}
SKIP_DIRS = {"node_modules", "vendor", ".git", "target", "build", "dist", "__pycache__",
             ".venv", "venv", "env", ".tox", "egg-info", "site-packages"}
TEST_DIRS = {"test", "tests", "spec", "specs", "__tests__"}
TEST_MARKERS = ("test_", "test-", "test.", "spec_", "spec-", "spec.")
TEST_SUFFIXES = ("_test", "-test", ".test", "_spec", "-spec", ".spec")
MAX_SOURCE_BYTES = 50_000


class DatasetError(Exception):
    """A build or input error the user can act on."""


def normalize_repo(value):
    repo = value.strip()
    if "://" in repo:
        parsed = urlsplit(repo)
        if parsed.scheme not in {"https", "http"} or parsed.netloc.lower() not in {
            "github.com", "www.github.com"
        }:
            raise DatasetError("Use owner/repo or a GitHub repository URL.")
        repo = parsed.path.strip("/")
    repo = repo.rstrip("/")
    if repo.endswith(".git"):
        repo = repo[:-4]
    if not REPO_NAME.fullmatch(repo) or repo.split("/")[1] in {".", ".."}:
        raise DatasetError("Use owner/repo or the GitHub repository's main URL.")
    return repo


def github_token(explicit=None):
    return explicit or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")


def eprint(*a, **kw):
    print(*a, file=sys.stderr, **kw)


def github_read(path, token=None, *, params=None, accept="application/vnd.github+json"):
    url = f"{GITHUB_API}{path}"
    if params:
        url += "?" + urlencode(params)
    headers = {"Accept": accept, "User-Agent": "repo2dataset"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urlopen(Request(url, headers=headers), timeout=30) as response:
            return response.read()
    except HTTPError as exc:
        message = f"GitHub API returned HTTP {exc.code} for {path}"
        if exc.code == 429 or exc.headers.get("X-RateLimit-Remaining") == "0":
            message += " (rate limit reached; wait or set GITHUB_TOKEN)"
        exc.close()
        raise DatasetError(message) from exc
    except (URLError, OSError) as exc:
        raise DatasetError(f"Could not read {path} from the GitHub API: {exc}") from exc


def gh_api(path, token=None, *, params=None):
    try:
        return json.loads(github_read(path, token, params=params))
    except ValueError as exc:
        raise DatasetError(f"GitHub returned invalid JSON for {path}") from exc


def search_repos(language, domain=None, min_stars=1000, limit=10, source="github", token=None):
    if min_stars < 0 or not 1 <= limit <= 100:
        raise DatasetError("Use a nonnegative star count and a repository limit from 1 to 100.")
    if source == "hf":
        return search_repos_hf(language, domain, min_stars, limit)
    q = f"language:{language} stars:>={min_stars}"
    if domain:
        q += f" topic:{domain}"
    data = gh_api("/search/repositories", token, params={"q": q, "sort": "stars", "per_page": limit})
    return [{
        "full_name": r["full_name"],
        "stars": r["stargazers_count"],
        "description": r["description"],
        "language": r["language"],
        "url": r["html_url"],
        "open_issues": r["open_issues_count"],
        "pushed_at": r["pushed_at"],
    } for r in data.get("items", [])]

def search_repos_hf(language, domain=None, min_stars=1000, limit=10):
    """Search repos using the HuggingFace 40M metadata dataset."""
    try:
        from datasets import load_dataset
    except ImportError:
        eprint("HuggingFace datasets library not installed. Run: pip install datasets")
        return []

    eprint("Loading repo metadata from HuggingFace (40M dataset)...")
    ds = load_dataset("ibragim-bad/github-repos-metadata-40M", split="sample", streaming=True)

    results = []
    for row in ds:
        lang = (row.get("language") or "").lower()
        if lang != language.lower():
            continue
        stars = row.get("watchers_count") or 0
        if stars < min_stars:
            continue
        name = row.get("repo_name") or ""
        if not name or "/" not in name:
            continue
        results.append({
            "full_name": name,
            "stars": stars,
            "description": row.get("description") or "",
            "language": row.get("language") or language,
            "url": f"https://github.com/{name}",
        })
        if len(results) >= limit:
            break

    results.sort(key=lambda r: r["stars"], reverse=True)
    eprint(f"  Found {len(results)} repos matching {language} >= {min_stars}★")
    return results

def run_git(*args, cwd=None):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    try:
        result = subprocess.run(
            ["git", *args], cwd=cwd, env=env, capture_output=True, timeout=120
        )
    except FileNotFoundError as exc:
        raise DatasetError("Install Git and make sure it is on PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise DatasetError(f"Git {args[0]} timed out.") from exc
    if result.returncode:
        errors = result.stderr.decode("utf-8", errors="replace").strip().splitlines()
        detail = errors[-1] if errors else f"exit code {result.returncode}"
        raise DatasetError(f"Git {args[0]} failed: {detail}")
    return result.stdout


def clone_repo(repo, repo_dir, depth):
    run_git("clone", "--quiet", "--no-checkout", "--no-tags", "--depth", str(depth),
            f"https://github.com/{repo}.git", str(repo_dir))
    return run_git("rev-parse", "--verify", "HEAD", cwd=repo_dir).decode("ascii").strip()


def is_test_file(path):
    stem = path.stem.lower()
    return (
        any(part.lower() in TEST_DIRS for part in path.parts[:-1])
        or stem in {"test", "tests", "spec", "specs", "conftest"}
        or stem.startswith(TEST_MARKERS)
        or stem.endswith(TEST_SUFFIXES)
        or path.stem.endswith(("Test", "Tests", "Spec", "Specs"))
    )


def code_examples(repo, repo_dir, revision, include_tests, max_files):
    # Read the pinned Git tree without checking out files or following symlinks.
    tree = run_git("ls-tree", "-r", "-z", "-l", revision, cwd=repo_dir)
    count = 0
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        metadata, filename = entry.split(b"\t", 1)
        mode, _, oid, size = metadata.split()
        if mode not in {b"100644", b"100755"} or not 0 < int(size) <= MAX_SOURCE_BYTES:
            continue
        try:
            path = PurePosixPath(filename.decode("utf-8"))
        except UnicodeDecodeError:
            continue
        if path.suffix.lower() not in SOURCE_SUFFIXES and path.name.lower() not in SOURCE_FILENAMES:
            continue
        if any(part.lower() in SKIP_DIRS for part in path.parts[:-1]):
            continue
        if not include_tests and is_test_file(path):
            continue

        blob = run_git("cat-file", "blob", oid.decode("ascii"), cwd=repo_dir)
        if b"\0" in blob or blob.startswith(b"version https://git-lfs.github.com/spec/v1"):
            continue
        try:
            content = blob.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if not content.strip():
            continue
        yield {
            "instruction": f"Write the file `{path}` from {repo}",
            "response": content,
            "repo": repo,
            "source": "code",
            "path": str(path),
        }
        count += 1
        if count >= max_files:
            break


def bugfix_pr_examples(repo, limit, token=None):
    data = gh_api("/search/issues", token, params={
        "q": f"repo:{repo} is:pr is:merged", "sort": "created", "per_page": limit,
    })
    for item in data["items"][:limit]:
        title = item["title"]
        if not (FIX_WORDS.search(title) or any(FIX_WORDS.search(label["name"])
                                               for label in item.get("labels", []))):
            continue
        number = item["number"]
        diff = github_read(f"/repos/{repo}/pulls/{number}", token, accept="application/vnd.github.diff")
        if diff and not diff.startswith(b"diff --git "):
            raise DatasetError(f"GitHub did not return a diff for {repo}#{number}.")
        if b"\n@@ " not in diff:
            continue
        body = (item.get("body") or "").strip()
        yield {
            "instruction": f"{title}\n\n{body}" if body else title,
            "response": diff.decode("utf-8", errors="replace"),
            "repo": repo,
            "source": "pr",
            "ref": f"#{number}",
        }


def fix_commit_examples(repo, repo_dir, revision, limit):
    history = run_git("log", "-z", "--format=%H%x00%B", f"--max-count={limit}",
                      revision, cwd=repo_dir)
    fields = history.rstrip(b"\0").split(b"\0") if history else []
    for raw_sha, raw_message in zip(fields[::2], fields[1::2]):
        sha = raw_sha.decode("ascii")
        message = raw_message.decode("utf-8", errors="replace").strip()
        if not message or not FIX_WORDS.search(message.splitlines()[0]):
            continue
        diff = run_git("show", "--format=", "--first-parent", "-m", "--no-color", "--no-ext-diff",
                       "--no-textconv", sha, "--", cwd=repo_dir)
        if b"\n@@ " not in diff:
            continue
        yield {
            "instruction": message,
            "response": diff.decode("utf-8", errors="replace"),
            "repo": repo,
            "source": "commit",
            "ref": sha[:8],
        }


def write_examples(output, examples):
    count = 0
    for row in examples:
        output.write(json.dumps(row, ensure_ascii=False) + "\n")
        count += 1
    return count


def publish_dataset(staging, output_dir):
    dataset = output_dir / "dataset.jsonl"
    manifest = output_dir / "manifest.json"
    for destination in (dataset, manifest):
        if destination.is_symlink() or (destination.exists() and not destination.is_file()):
            raise DatasetError(f"Cannot replace {destination}. Use a different output directory.")

    backup = staging / "previous-dataset.jsonl"
    if dataset.exists():
        shutil.copy2(dataset, backup)
    (staging / dataset.name).replace(dataset)
    try:
        (staging / manifest.name).replace(manifest)
    except OSError:
        if backup.exists():
            backup.replace(dataset)
        else:
            dataset.unlink()
        raise


def build_dataset(repos, output_dir, *, include_code=True, include_tests=False, max_files=200,
                  include_prs=True, pr_limit=50, include_commits=True, commit_limit=100,
                  token=None, log=eprint):
    """Build one UTF-8 JSONL dataset and its manifest for the requested repositories."""
    repo_names = {}
    for value in repos:
        repo = normalize_repo(value)
        repo_names.setdefault(repo.lower(), repo)
    if not repo_names:
        raise DatasetError("Choose at least one GitHub repository.")
    if max_files < 0 or commit_limit < 0 or not 0 <= pr_limit <= 100:
        raise DatasetError("File and commit limits must be nonnegative. The PR limit is 0 to 100.")
    use_code = include_code and max_files > 0
    use_prs = include_prs and pr_limit > 0
    use_commits = include_commits and commit_limit > 0
    if not any((use_code, use_prs, use_commits)):
        raise DatasetError("Enable at least one source with a positive limit.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lock = output_dir / ".repo2dataset.lock"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as exc:
        raise DatasetError(f"A dataset build already has a lock in {output_dir}.") from exc
    try:
        with TemporaryDirectory(prefix=".repo2dataset-", dir=output_dir) as temp:
            staging = Path(temp)
            counts = {}
            revisions = {}
            with (staging / "dataset.jsonl").open("w", encoding="utf-8", newline="\n") as output:
                for repo in repo_names.values():
                    log(f"\nProcessing {repo}...")
                    with TemporaryDirectory(prefix="repo-", dir=staging) as work:
                        repo_dir = Path(work) / "git"
                        sources = {}
                        if use_code or use_commits:
                            # Include one more generation so the oldest scanned commit has a parent.
                            revision = clone_repo(repo, repo_dir, commit_limit + 1 if use_commits else 1)
                            revisions[repo] = revision
                        if use_code:
                            sources["code"] = code_examples(repo, repo_dir, revision, include_tests, max_files)
                        if use_prs:
                            sources["pr"] = bugfix_pr_examples(repo, pr_limit, token)
                        if use_commits:
                            sources["commit"] = fix_commit_examples(repo, repo_dir, revision, commit_limit)
                        for source, examples in sources.items():
                            added = write_examples(output, examples)
                            counts[source] = counts.get(source, 0) + added
                            log(f"  {added} {source} examples")

            total = sum(counts.values())
            if total == 0:
                raise DatasetError("No examples matched. Try another repository or enable more sources.")
            manifest = {
                "total": total,
                "by_source": counts,
                "repos": list(repo_names.values()),
                "revisions": revisions,
                "generated_by": "repo2dataset",
            }
            (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            publish_dataset(staging, output_dir)
    finally:
        lock.unlink()
    log(f"\nSaved {total} examples to {output_dir / 'dataset.jsonl'}")
    log(f"Manifest: {output_dir / 'manifest.json'}")
    return manifest


HF_API = "https://huggingface.co/api"

def hf_search_datasets(query="", task=None, limit=20):
    """Search HuggingFace datasets."""
    params = f"search={query}&sort=downloads&direction=-1&limit={limit}"
    if task:
        params += f"&filter={task}"
    url = f"{HF_API}/datasets?{params}"
    try:
        with urlopen(Request(url, headers={"User-Agent": "repo2dataset"}), timeout=15) as r:
            return json.loads(r.read())
    except Exception as e:
        eprint(f"HF API error: {e}")
        return []

def hf_download_dataset(name, split="train", output_dir="."):
    """Download a HuggingFace dataset to disk (uses datasets library)."""
    try:
        from datasets import load_dataset
    except ImportError:
        eprint("Need datasets library. Run: pip install datasets")
        return
    eprint(f"Downloading {name} (split={split})...")
    ds = load_dataset(name, split=split)
    out = Path(output_dir) / name.replace("/", "_")
    out.mkdir(parents=True, exist_ok=True)
    fout = out / f"{split}.jsonl"
    for row in ds:
        fout.open("a").write(json.dumps(row, default=str) + "\n")
    eprint(f"Saved {len(ds)} rows to {fout}")

def cmd_hf(args):
    if args.hf_cmd == "search":
        results = hf_search_datasets(args.query, args.task, args.limit)
        if not results:
            eprint("No datasets found.")
            return
        for ds in results:
            d = ds.get("cardData") or {}
            desc = d.get("description", "") or ""
            if len(desc) > 120:
                desc = desc[:117] + "..."
            tags = ", ".join(ds.get("tags", [])[:4])
            print(f"{ds['id']:50s} {ds.get('downloads', 0):>8,}↓  {tags:30s}  {desc}")
    elif args.hf_cmd == "download":
        hf_download_dataset(args.name, args.split, args.output)
    elif args.hf_cmd == "info":
        url = f"{HF_API}/datasets/{args.name}"
        try:
            with urlopen(Request(url, headers={"User-Agent": "repo2dataset"}), timeout=15) as r:
                ds = json.loads(r.read())
        except Exception as e:
            eprint(f"Error: {e}")
            return
        d = ds.get("cardData") or {}
        print(f"Name:        {ds['id']}")
        print(f"Downloads:   {ds.get('downloads', 0):,}")
        print(f"Likes:       {ds.get('likes', 0):,}")
        print(f"Tags:        {', '.join(ds.get('tags', []))}")
        print(f"Description: {d.get('description', 'N/A')}")
        print(f"Configs:     {', '.join(d.get('configs', []))}")
        print(f"License:     {d.get('license', 'N/A')}")

def find_repos(args):
    return search_repos(args.language, args.domain, args.min_stars, args.limit, args.source, args.token)


def cmd_search(args):
    repos = find_repos(args)
    if not repos:
        eprint("No repos found.")
        return
    print(json.dumps(repos, indent=2))


def build_from_args(args, repos):
    build_dataset(
        repos, args.output,
        include_tests=args.include_tests, max_files=args.max_files,
        include_prs=not args.code_only, pr_limit=args.pr_limit,
        include_commits=not args.code_only, commit_limit=args.commit_limit,
        token=args.token,
    )


def cmd_extract(args):
    build_from_args(args, [args.repo])


def cmd_all(args):
    repos = find_repos(args)
    if not repos:
        raise DatasetError("No repos matched the search criteria.")
    build_from_args(args, [repo["full_name"] for repo in repos])


def cmd_tui(args):
    """Simple interactive TUI."""
    print("\n=== repo2dataset Interactive ===\n")
    mode = input("Mode [build-dataset / browse-hf / quit]: ").strip() or "build-dataset"

    if mode == "browse-hf":
        while True:
            q = input("\nSearch HuggingFace datasets (or Enter to list popular, 'q' to quit): ").strip()
            if q.lower() == "q":
                break
            limit = int(input("Results per page [20]: ").strip() or "20")
            results = hf_search_datasets(q, limit=limit)
            if not results:
                print("No results.")
                continue
            print(f"\n{'Dataset':50s} {'Downloads':>8s}  {'Tags':30s}  Description")
            print("-" * 120)
            pages = [results[i:i+20] for i in range(0, len(results), 20)]
            for page in pages:
                for ds in page:
                    d = ds.get("cardData") or {}
                    desc = (d.get("description", "") or "")[:80]
                    tags = ", ".join(ds.get("tags", [])[:3])
                    print(f"{ds['id']:50s} {ds.get('downloads', 0):>8,}↓  {tags:30s}  {desc}")
                pick = input("\nEnter dataset name to download, or press Enter for more: ").strip()
                if pick:
                    spl = input("Split [train]: ").strip() or "train"
                    out = input("Output dir [./hf-datasets]: ").strip() or "./hf-datasets"
                    hf_download_dataset(pick, spl, out)
                    break
        return

    if mode == "quit":
        return
    if mode != "build-dataset":
        raise DatasetError("Choose build-dataset, browse-hf, or quit.")

    direct_repo = input("GitHub URL or owner/repo (Enter to search): ").strip()
    if direct_repo:
        repo_names = [normalize_repo(direct_repo)]
    else:
        mode_source = input("Repo source [github/hf]: ").strip().lower() or "github"
        if mode_source not in {"github", "hf"}:
            raise DatasetError("Choose github or hf for repo search.")
        language = input("Programming language [Python]: ").strip() or "Python"
        domain = input("GitHub topic (optional): ").strip() or None
        stars = int(input("Min stars [1000]: ").strip() or "1000")
        limit = int(input("Number of repos [3]: ").strip() or "3")
        repos = search_repos(language, domain, stars, limit, mode_source, args.token)
        if not repos:
            raise DatasetError("No repos matched the search criteria.")
        for i, repo in enumerate(repos, 1):
            print(f"{i}. {repo['full_name']} ({repo['stars']}★) — {repo['description'] or 'no description'}")
        picks = input("Pick repo numbers separated by commas (Enter for all): ").strip()
        if picks:
            indices = [int(index.strip()) for index in picks.split(",")]
            if any(index < 1 or index > len(repos) for index in indices):
                raise DatasetError("Select repository numbers shown in the list.")
            repos = [repos[index - 1] for index in indices]
        repo_names = [repo["full_name"] for repo in repos]

    include_tests = input("Include test files? (y/N): ").strip().lower() == "y"
    include_code = input("Include source code? (Y/n): ").strip().lower() != "n"
    include_history = input("Include merged bug-fix PRs and fix commits? (Y/n): ").strip().lower() != "n"
    output = input("Output directory [./dataset]: ").strip() or "./dataset"
    build_dataset(repo_names, output, include_code=include_code, include_tests=include_tests,
                  include_prs=include_history, include_commits=include_history, token=args.token)


def main():
    p = argparse.ArgumentParser(description="repo2dataset — GitHub repos → AI training data")
    p.add_argument("--token", help="GitHub token (or GITHUB_TOKEN env var)")

    sub = p.add_subparsers(dest="cmd")

    # search
    sp = sub.add_parser("search", help="Search for repos matching criteria")
    sp.add_argument("--source", choices=["github", "hf"], default="github", help="Repo source (github API or HuggingFace dataset)")
    sp.add_argument("--language", "-l", default="python", help="Programming language")
    sp.add_argument("--domain", "-d", help="Topic/domain filter")
    sp.add_argument("--min-stars", type=int, default=1000)
    sp.add_argument("--limit", type=int, default=10)

    # extract
    ep = sub.add_parser("extract", help="Extract dataset from a single repo")
    ep.add_argument("--repo", "-r", required=True, help="GitHub repo URL or owner/repo")
    ep.add_argument("--output", "-o", default="./dataset", help="Output directory")
    ep.add_argument("--include-tests", action="store_true", help="Include test files")
    ep.add_argument("--max-files", type=int, default=200, help="Max source files to export (default: 200)")
    ep.add_argument("--pr-limit", type=int, default=50, help="Merged PRs to scan (0 disables, default: 50)")
    ep.add_argument("--commit-limit", type=int, default=100, help="Commits to scan (0 disables, default: 100)")
    ep.add_argument("--code-only", action="store_true", help="Export source files without fetching PR or commit history")

    # all
    ap = sub.add_parser("all", help="Search + extract dataset from multiple repos")
    ap.add_argument("--source", choices=["github", "hf"], default="github", help="Repo source")
    ap.add_argument("--language", "-l", default="python")
    ap.add_argument("--domain", "-d", help="Topic filter")
    ap.add_argument("--min-stars", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--output", "-o", default="./dataset")
    ap.add_argument("--include-tests", action="store_true")
    ap.add_argument("--max-files", type=int, default=200)
    ap.add_argument("--pr-limit", type=int, default=50)
    ap.add_argument("--commit-limit", type=int, default=100)
    ap.add_argument("--code-only", action="store_true")

    # tui
    sub.add_parser("tui", help="Interactive mode (asks questions)")

    # hf
    hp = sub.add_parser("hf", help="HuggingFace dataset operations")
    hfs = hp.add_subparsers(dest="hf_cmd")
    hf_search = hfs.add_parser("search", help="Search HuggingFace datasets")
    hf_search.add_argument("--query", "-q", default="", help="Search query")
    hf_search.add_argument("--task", help="Filter by task (e.g. text-classification)")
    hf_search.add_argument("--limit", "-l", type=int, default=20)
    hf_dl = hfs.add_parser("download", help="Download a HuggingFace dataset")
    hf_dl.add_argument("--name", "-n", required=True, help="Dataset name (e.g. ibragim-bad/github-repos-metadata-40M)")
    hf_dl.add_argument("--split", "-s", default="train", help="Dataset split")
    hf_dl.add_argument("--output", "-o", default="./hf-datasets", help="Output directory")
    hf_info = hfs.add_parser("info", help="Show dataset info")
    hf_info.add_argument("name", help="Dataset name")

    args = p.parse_args()
    if not args.cmd:
        p.print_help()
        return

    args.token = github_token(args.token)
    commands = {
        "search": cmd_search, "extract": cmd_extract, "all": cmd_all,
        "tui": cmd_tui, "hf": cmd_hf,
    }
    try:
        commands[args.cmd](args)
    except (DatasetError, OSError, ValueError, EOFError) as exc:
        eprint(f"Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
