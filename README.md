# repo2dataset

Turn a GitHub repository into a JSONL dataset for code model training. The
exporter can collect source files, merged bug-fix pull requests, and fix commits.

## Convert a GitHub repo

Install Python 3.8 or newer and Git. The GitHub exporter uses Python's standard
library.

```bash
git clone https://github.com/CodeMasterCody3D/repo2dataset.git
cd repo2dataset
python3 src/repo2dataset.py extract --repo https://github.com/gruns/icecream --output ./my-dataset
```

Replace the example URL with your repository URL, or pass `owner/repo`. Use
`--code-only` to export files without calling the GitHub API for pull requests:

```bash
python3 src/repo2dataset.py extract --repo gruns/icecream --code-only --output ./my-dataset
```

You can also run `python3 src/repo2dataset.py tui` and paste the URL when prompted.
For the desktop app, install Tkinter for your Python, run `python3 src/gui.py`,
paste the URL in **GitHub URL or owner/repo**, and select **Build Dataset**.

## What gets exported

- **Source files.** The default branch's latest commit is read directly from Git.
  Each eligible UTF-8 file becomes one row with the full file contents. Empty
  files, binaries, symlinks, submodules, common vendor and build directories,
  and files over 50,000 bytes are skipped. The default limit is 200 files per repo (`--max-files`).
  Use `--include-tests` to include files recognized as tests.
- **Merged bug-fix PRs.** The exporter scans the most recent merged PRs and uses
  titles or labels to identify likely fixes. A row includes the PR title,
  description, and its text diff. Change the 50-PR scan limit with `--pr-limit`
  (0–100).
- **Fix commits.** The exporter scans recent Git history for fix-related commit
  subjects. A row includes the commit message and its text diff. Change the
  100-commit scan limit with `--commit-limit`. Set either history limit to
  `0` to disable that source.

The selected output folder receives `dataset.jsonl` and `manifest.json`. The
manifest lists row counts by source, repositories, and the source Git
revisions. A successful rerun replaces the two files. Builds that fail or find
no examples exit with an error and preserve existing exports.

Each line in `dataset.jsonl` is a JSON object. The `source` field is `code`,
`pr`, or `commit`. Files carry a `path`. History rows carry a PR number or
short commit SHA in `ref` and contain actual text diffs.

```jsonl
{"instruction":"Write the file `src/main.rs` from owner/repo","response":"fn main() {}\n","repo":"owner/repo","source":"code","path":"src/main.rs"}
{"instruction":"Fix a missing default value","response":"diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-value = None\n+value = 0\n","repo":"owner/repo","source":"pr","ref":"#240"}
```

## Search and batch export

```bash
python3 src/repo2dataset.py search --language python --domain cli --limit 5
python3 src/repo2dataset.py all --language rust --domain cli --limit 3 --output ./rust-dataset
```

GitHub is the default search source. For the optional
[Hugging Face repository index](https://huggingface.co/datasets/ibragim-bad/github-repos-metadata-40M),
install `datasets` and pass `--source hf` to `search` or `all`.

Public repos work without a token. Set `GITHUB_TOKEN` (or `GH_TOKEN`) for
authenticated GitHub API requests and higher rate limits. Private repos also
need read access through your configured Git credentials.

Run the extraction regression tests with `python3 -m unittest discover -s tests`.
