#!/usr/bin/env python3
"""Tkinter GUI for repo2dataset."""

import json
import threading
from pathlib import Path
from queue import Empty, Queue
from tkinter import ttk, messagebox, scrolledtext
import tkinter as tk
from urllib.request import Request, urlopen

if __package__:
    from . import repo2dataset
else:
    import repo2dataset


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("repo2dataset")
        self.geometry("900x750")

        self.repos = []
        self.output_dir = Path("./dataset")
        self.repo_busy = False

        # Notebook with tabs
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True)

        self.build_tab = ttk.Frame(self.nb)
        self.hf_tab = ttk.Frame(self.nb)
        self.nb.add(self.build_tab, text="Build Dataset")
        self.nb.add(self.hf_tab, text="HF Datasets")

        self._build_dataset_tab()
        self._build_hf_tab()

    def _build_hf_tab(self):
        f = ttk.Frame(self.hf_tab, padding=10)
        f.pack(fill="x")

        row = 0
        ttk.Label(f, text="Search:").grid(row=row, column=0, sticky="w")
        self.hf_query = ttk.Entry(f, width=50)
        self.hf_query.grid(row=row, column=1, sticky="ew", padx=5)

        ttk.Label(f, text="Task:").grid(row=row, column=2, sticky="w", padx=(10,0))
        self.hf_task = ttk.Combobox(f, values=["", "text-classification", "text-generation",
            "image-classification", "object-detection", "summarization", "translation"],
            state="readonly", width=22)
        self.hf_task.set("")
        self.hf_task.grid(row=row, column=3, sticky="ew", padx=5)
        row += 1

        bf = ttk.Frame(f)
        bf.grid(row=row, column=0, columnspan=4, pady=5)
        ttk.Button(bf, text="Search Datasets", command=self._hf_search).pack(side="left", padx=2)
        self.hf_dl_btn = ttk.Button(bf, text="Download Selected", command=self._hf_download, state="disabled")
        self.hf_dl_btn.pack(side="left", padx=2)

        # Results
        ttk.Label(self.hf_tab, text="Datasets (click to select):").pack(anchor="w", padx=10)
        rlf = ttk.Frame(self.hf_tab)
        rlf.pack(fill="both", expand=True, padx=10)
        scroll = ttk.Scrollbar(rlf)
        scroll.pack(side="right", fill="y")
        self.hf_list = tk.Listbox(rlf, yscrollcommand=scroll.set)
        self.hf_list.pack(side="left", fill="both", expand=True)
        scroll.config(command=self.hf_list.yview)

        self.hf_datasets = []

        # Log
        ttk.Label(self.hf_tab, text="Log:").pack(anchor="w", padx=10)
        self.hf_log = scrolledtext.ScrolledText(self.hf_tab, height=8, state="disabled")
        self.hf_log.pack(fill="x", padx=10, pady=5)

        self.hf_progress = ttk.Progressbar(self.hf_tab, mode="indeterminate")
        self.hf_progress.pack(fill="x", padx=10)

    def _hf_log(self, msg):
        self.hf_log.configure(state="normal")
        self.hf_log.insert("end", msg + "\n")
        self.hf_log.see("end")
        self.hf_log.configure(state="disabled")
        self.update_idletasks()

    def _hf_search(self):
        self.hf_list.delete(0, "end")
        self.hf_datasets = []
        self.hf_dl_btn.configure(state="disabled")
        q = self.hf_query.get().strip()
        task = self.hf_task.get() or None

        def run():
            self.hf_progress.start()
            self._hf_log(f"Searching HF datasets (query='{q}', task={task or 'any'})...")
            params = f"search={q}&sort=downloads&direction=-1&limit=50"
            if task:
                params += f"&filter={task}"
            try:
                with urlopen(Request(f"{repo2dataset.HF_API}/datasets?{params}", headers={"User-Agent": "repo2dataset"}), timeout=15) as r:
                    results = json.loads(r.read())
            except Exception as e:
                self._hf_log(f"Error: {e}")
                self.hf_progress.stop()
                return
            if not results:
                self._hf_log("No datasets found.")
                self.hf_progress.stop()
                return
            for ds in results:
                d = ds.get("cardData") or {}
                desc = (d.get("description", "") or "")[:90]
                tags = ", ".join(ds.get("tags", [])[:3])
                label = f"{ds['id']:45s} {ds.get('downloads', 0):>10,}↓  {tags:25s}  {desc}"
                self.hf_datasets.append(ds)
                self.hf_list.insert("end", label)
            self._hf_log(f"Found {len(results)} datasets. Select one and click Download.")
            self.hf_dl_btn.configure(state="normal")
            self.hf_progress.stop()

        threading.Thread(target=run, daemon=True).start()

    def _hf_download(self):
        sel = self.hf_list.curselection()
        if not sel:
            return
        ds = self.hf_datasets[sel[0]]
        name = ds["id"]

        def run():
            self.hf_progress.start()
            self.hf_dl_btn.configure(state="disabled")
            self._hf_log(f"Downloading {name}...")
            try:
                from datasets import load_dataset
            except ImportError:
                self._hf_log("Need datasets library. Run: pip install datasets")
                self.hf_progress.stop()
                self.hf_dl_btn.configure(state="normal")
                return
            spl = "train"
            try:
                data = load_dataset(name, split=spl, streaming=True)
                out = Path(f"./hf-datasets/{name.replace('/', '_')}")
                out.mkdir(parents=True, exist_ok=True)
                fout = out / f"{spl}.jsonl"
                count = 0
                for row in data:
                    fout.open("a").write(json.dumps(row, default=str) + "\n")
                    count += 1
                self._hf_log(f"Saved {count} rows to {fout}")
            except Exception as e:
                self._hf_log(f"Error: {e}")
            self.hf_progress.stop()
            self.hf_dl_btn.configure(state="normal")

        threading.Thread(target=run, daemon=True).start()

    def _build_dataset_tab(self):
        # -- Input frame --
        f = ttk.LabelFrame(self.build_tab, text="Repository or Search Criteria", padding=10)
        f.pack(fill="x", padx=10, pady=5)

        row = 0
        ttk.Label(f, text="GitHub URL or owner/repo:").grid(row=row, column=0, sticky="w")
        self.direct_repo = tk.StringVar()
        ttk.Entry(f, textvariable=self.direct_repo, width=50).grid(
            row=row, column=1, columnspan=3, sticky="ew", padx=5
        )
        row += 1
        ttk.Label(f, text="Language:").grid(row=row, column=0, sticky="w")
        self.lang = ttk.Entry(f, width=20)
        self.lang.insert(0, "Python")
        self.lang.grid(row=row, column=1, sticky="ew", padx=5)

        ttk.Label(f, text="Domain:").grid(row=row, column=2, sticky="w", padx=(10,0))
        self.domain = ttk.Entry(f, width=20)
        self.domain.grid(row=row, column=3, sticky="ew", padx=5)
        row += 1

        ttk.Label(f, text="Min Stars:").grid(row=row, column=0, sticky="w")
        self.min_stars = ttk.Entry(f, width=20)
        self.min_stars.insert(0, "1000")
        self.min_stars.grid(row=row, column=1, sticky="ew", padx=5)

        ttk.Label(f, text="Max Repos:").grid(row=row, column=2, sticky="w", padx=(10,0))
        self.max_repos = ttk.Entry(f, width=20)
        self.max_repos.insert(0, "5")
        self.max_repos.grid(row=row, column=3, sticky="ew", padx=5)
        row += 1

        ttk.Label(f, text="Output Dir:").grid(row=row, column=0, sticky="w")
        self.outdir = ttk.Entry(f, width=50)
        self.outdir.insert(0, "./dataset")
        self.outdir.grid(row=row, column=1, columnspan=3, sticky="ew", padx=5)
        row += 1

        ttk.Label(f, text="Source:").grid(row=row, column=0, sticky="w")
        self.source = ttk.Combobox(f, values=["github", "hf"], state="readonly", width=17)
        self.source.set("github")
        self.source.grid(row=row, column=1, sticky="ew", padx=5)

        # Checkboxes
        cbf = ttk.Frame(f)
        cbf.grid(row=row, column=0, columnspan=4, sticky="w", pady=5)
        self.include_tests = tk.BooleanVar(value=False)
        ttk.Checkbutton(cbf, text="Include test files", variable=self.include_tests).pack(side="left", padx=5)
        self.include_code = tk.BooleanVar(value=True)
        ttk.Checkbutton(cbf, text="Full source code", variable=self.include_code).pack(side="left", padx=5)
        self.include_prs = tk.BooleanVar(value=True)
        ttk.Checkbutton(cbf, text="Bug-fix PRs", variable=self.include_prs).pack(side="left", padx=5)
        self.include_commits = tk.BooleanVar(value=True)
        ttk.Checkbutton(cbf, text="Fix commits", variable=self.include_commits).pack(side="left", padx=5)

        # Buttons
        bf = ttk.Frame(self.build_tab)
        bf.pack(fill="x", padx=10, pady=5)
        self.search_btn = ttk.Button(bf, text="Search Repos", command=self._search)
        self.search_btn.pack(side="left", padx=2)
        self.extract_btn = ttk.Button(bf, text="Build Dataset", command=self._extract, state="disabled")
        self.extract_btn.pack(side="left", padx=2)
        ttk.Button(bf, text="View Manifest", command=self._view_manifest).pack(side="left", padx=2)
        ttk.Button(bf, text="Open Output", command=self._open_output).pack(side="left", padx=2)

        # Repo list
        ttk.Label(self.build_tab, text="Repos (click to select/deselect):").pack(anchor="w", padx=10)
        rlf = ttk.Frame(self.build_tab)
        rlf.pack(fill="both", expand=True, padx=10, pady=2)
        scroll = ttk.Scrollbar(rlf)
        scroll.pack(side="right", fill="y")
        self.repo_list = tk.Listbox(rlf, selectmode="multiple", yscrollcommand=scroll.set)
        self.repo_list.pack(side="left", fill="both", expand=True)
        scroll.config(command=self.repo_list.yview)
        self.repo_list.bind("<<ListboxSelect>>", self._update_build_button)
        self.direct_repo.trace_add("write", self._update_build_button)

        # Status / log
        ttk.Label(self.build_tab, text="Log:").pack(anchor="w", padx=10)
        self.log = scrolledtext.ScrolledText(self.build_tab, height=10, state="disabled")
        self.log.pack(fill="both", padx=10, pady=5)

        # Progress
        self.progress = ttk.Progressbar(self.build_tab, mode="indeterminate")
        self.progress.pack(fill="x", padx=10, pady=2)

    def _log(self, msg):
        self.log.configure(state="normal")
        self.log.insert("end", msg + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")
        self.update_idletasks()

    def _update_build_button(self, *_):
        has_repo = self.direct_repo.get().strip() or self.repo_list.curselection()
        self.extract_btn.configure(state="normal" if has_repo and not self.repo_busy else "disabled")

    def _run_repo_task(self, work, on_done=None):
        updates = Queue()
        self.repo_busy = True
        self.search_btn.configure(state="disabled")
        self._update_build_button()
        self.progress.start()

        def run():
            try:
                result = work(lambda msg: updates.put(("log", msg)))
            except Exception as exc:
                updates.put(("error", str(exc)))
            else:
                updates.put(("done", result))

        def poll():
            while True:
                try:
                    kind, value = updates.get_nowait()
                except Empty:
                    self.after(50, poll)
                    return
                if kind == "log":
                    self._log(value)
                    continue
                self.repo_busy = False
                self.progress.stop()
                self.search_btn.configure(state="normal")
                if kind == "error":
                    self._log(f"Error: {value}")
                elif on_done:
                    on_done(value)
                self._update_build_button()
                return

        threading.Thread(target=run, daemon=True).start()
        self.after(50, poll)

    def _search(self):
        self.repo_list.delete(0, "end")
        self.repos = []
        lang = self.lang.get().strip() or "Python"
        domain = self.domain.get().strip() or None
        src = self.source.get() or "github"
        try:
            stars = int(self.min_stars.get().strip() or "1000")
            limit = int(self.max_repos.get().strip() or "5")
        except ValueError:
            self._log("Enter whole numbers for Min Stars and Max Repos.")
            self._update_build_button()
            return

        def run(log):
            log(f"Searching {lang} repos on {src}...")
            return repo2dataset.search_repos(lang, domain, stars, limit, src, repo2dataset.github_token())

        def show_results(items):
            self.repos = items
            for repo in items:
                self.repo_list.insert("end", f"{repo['full_name']} ({repo['stars']}★)  {repo['description'] or ''}")
            if items:
                self._log(f"Found {len(items)} repos. Select the ones to export, then click Build Dataset.")
            else:
                self._log("No repos matched the search criteria.")

        self._run_repo_task(run, show_results)

    def _extract(self):
        direct_repo = self.direct_repo.get().strip()
        repos = [direct_repo] if direct_repo else [
            self.repos[i]["full_name"] for i in self.repo_list.curselection()
        ]
        if not repos:
            messagebox.showinfo("Select Repos", "Paste a GitHub URL above or select repositories from search.")
            return

        self.output_dir = Path(self.outdir.get().strip() or "./dataset")
        output_dir = self.output_dir
        options = {
            "include_tests": self.include_tests.get(),
            "include_code": self.include_code.get(),
            "include_prs": self.include_prs.get(),
            "include_commits": self.include_commits.get(),
        }

        def run(log):
            return repo2dataset.build_dataset(repos, output_dir, **options, token=repo2dataset.github_token(), log=log)

        self._run_repo_task(run)

    def _view_manifest(self):
        mf = self.output_dir / "manifest.json"
        if mf.exists():
            text = mf.read_text()
            messagebox.showinfo("manifest.json", text)
        else:
            messagebox.showinfo("No Manifest", "Build a dataset first.")

    def _open_output(self):
        import subprocess, sys
        d = str(self.output_dir.resolve())
        if sys.platform == "darwin":
            subprocess.run(["open", d])
        elif sys.platform == "win32":
            subprocess.run(["explorer", d])
        else:
            subprocess.run(["xdg-open", d], stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    App().mainloop()
