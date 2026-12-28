#!/usr/bin/env python
"""Run the supplied verify_data.py, unchanged, on exactly the supplied files.

In this folder it stops at its first check ("Missing or unexpected files") because the application lives beside
the data. This copies only the files named in file_manifest.json into an empty temporary folder and runs the
script there, so every hash and content check in it is executed. Files that are missing are reported, not hidden."""
import collections, json, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
declared = [row["path"] for row in json.loads((ROOT / "file_manifest.json").read_text())["files"]]
missing = [p for p in declared if not (ROOT / p).is_file()]
skip = {"node_modules", ".git", "__pycache__", ".pytest_cache"}
extra = collections.Counter(p.relative_to(ROOT).parts[0] for p in ROOT.rglob("*")
                            if p.is_file() and not skip & set(p.parts)
                            and p.relative_to(ROOT).as_posix() not in declared and p.name != "file_manifest.json")
print(f"supplied files listed: {len(declared)}, missing: {missing or 'none'}")
print("files here that are not part of the data pack, by top-level name:", dict(extra))
with tempfile.TemporaryDirectory() as temp:
    for path in declared + ["file_manifest.json"]:
        if path not in missing:
            target = Path(temp) / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / path, target)
    sys.exit(subprocess.run([sys.executable, "-X", "utf8", "-B", "verify_data.py"], cwd=temp).returncode)
