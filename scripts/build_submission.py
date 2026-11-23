"""Build a credential-checked source ZIP and a separately submitted report."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "submission"
RELEASE = "group69-submission-2026-11-23"
TEXT = {".py", ".md", ".txt", ".json", ".jsonl", ".example", ".ps1", ".yaml", ".yml", ".toml", ".js", ".vue", ".bat", ".bib"}
SECRET = re.compile(r"sk-[A-Za-z0-9_-]{20,}|(?:API_KEY|api_key)\s*[=:]\s*[\"']?[a-fA-F0-9]{28,}")


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", "-c", f"safe.directory={ROOT.as_posix()}", *args], cwd=ROOT)


def main() -> None:
    candidates = git("ls-files", "--cached", "--others", "--exclude-standard", "-z").decode().split("\0")
    files = []
    for name in sorted(set(candidates)):
        p = Path(name)
        if not name or not (ROOT / p).is_file():
            continue
        if p.is_absolute() or ".." in p.parts:
            raise ValueError("Unexpected source path")
        if any(part in {".git", ".venv", "venv", ".tools", "node_modules", "__pycache__", ".pytest_cache", ".idea", "outputs"} for part in p.parts):
            continue
        if name.startswith("frontend/dist/") or p.name == ".env" or (p.name.startswith(".env.") and p.name != ".env.example"):
            continue
        if p.suffix.lower() in TEXT:
            try:
                content = (ROOT / p).read_text(encoding="utf-8")
            except UnicodeError:
                raise ValueError(f"Cannot scan text file: {name}") from None
            if SECRET.search(content):
                raise ValueError(f"Credential-like literal in {name}; value redacted. Clean it before packaging.")
        files.append(name)
    required = {"README.md", ".env.example", "AI_USE_DECLARATION.txt", "AI_PROMPTS.txt", "examples/submission_cases.json", "data/sample.csv", "requirements.txt", "frontend/package-lock.json", "backend/api/main.py", "results/formal-v5/results.md"}
    if not required.issubset(files):
        raise ValueError(f"Missing files: {required - set(files)}")
    reports = [name for name in files if name.startswith("docs/report/") and name.endswith(".pdf")]
    if len(reports) != 1:
        raise ValueError("Expected exactly one final report PDF")
    manifest = {
        "release": RELEASE,
        "base_git_commit": git("rev-parse", "HEAD").decode().strip(),
        "working_tree_changes": git("status", "--porcelain").decode(),
        "note": "File hashes identify packaged working-tree content; base commit alone does not identify release edits.",
        "files": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files},
    }
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "Group69_Code.zip"
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(ROOT / name, f"Group69_Code/{name}")
        archive.writestr("Group69_Code/SUBMISSION_MANIFEST.json", manifest_bytes)
    shutil.copyfile(ROOT / reports[0], OUT / "Group69_Final_Report.pdf")
    (OUT / "SUBMISSION_MANIFEST.json").write_bytes(manifest_bytes)
    print(f"Packaged {len(files)} source/data/evidence files: {dest} ({dest.stat().st_size / 1024**2:.1f} MiB)")


if __name__ == "__main__":
    main()
