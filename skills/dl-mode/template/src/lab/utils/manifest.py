"""Checksums for data/raw (rule 2: raw data never changes).

The manifest lists every file under data/raw with its size and sha256. Each file is one
shard, so a large corpus is checked shard by shard. A quick check compares the file list
and sizes on every run. A full check rehashes everything (`make verify-data`).
"""

import hashlib
from pathlib import Path
from typing import Optional

RAW = Path("data/raw")
MANIFEST = Path("data/MANIFEST.sha256")
_IGNORED = {".gitkeep"}


def raw_files(root: Path = RAW) -> list:
    if not root.is_dir():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.name not in _IGNORED)


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def create(root: Path = RAW, manifest: Path = MANIFEST, force: bool = False) -> int:
    if manifest.exists() and not force:
        raise FileExistsError(
            f"{manifest} exists. Raw data is not supposed to change. If you added new raw files on purpose, rerun with --force."
        )
    lines = ["# sha256\tbytes\tpath (relative to data/raw)"]
    files = raw_files(root)
    for path in files:
        lines.append(f"{sha256(path)}\t{path.stat().st_size}\t{path.relative_to(root).as_posix()}")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(files)


def read(manifest: Path = MANIFEST) -> dict:
    entries = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        digest, size, rel = line.split("\t", 2)
        entries[rel] = (digest, int(size))
    return entries


def verify(root: Path = RAW, manifest: Path = MANIFEST, full: bool = False) -> list:
    """Returns a list of problems. Empty means the raw data matches the manifest."""
    expected = read(manifest)
    actual = {p.relative_to(root).as_posix(): p for p in raw_files(root)}
    problems = [f"missing: {rel}" for rel in sorted(expected.keys() - actual.keys())]
    problems += [f"not in manifest: {rel}" for rel in sorted(actual.keys() - expected.keys())]
    for rel in sorted(expected.keys() & actual.keys()):
        digest, size = expected[rel]
        path = actual[rel]
        if path.stat().st_size != size:
            problems.append(f"size changed: {rel}")
        elif full and sha256(path) != digest:
            problems.append(f"content changed: {rel}")
    return problems


def fingerprint(manifest: Path = MANIFEST) -> Optional[str]:
    if not manifest.exists():
        return None
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def check_before_run() -> Optional[str]:
    """Quick check at the start of every training or evaluation run.

    Returns the manifest fingerprint to store with the run, or None when data/raw is empty.
    """
    if not raw_files():
        return None
    if not MANIFEST.exists():
        raise RuntimeError(f"data/raw has files but {MANIFEST} is missing. Run `python tools/manifest.py create` once.")
    problems = verify(full=False)
    if problems:
        shown = "\n  ".join(problems[:20])
        raise RuntimeError(f"data/raw no longer matches {MANIFEST}:\n  {shown}")
    return fingerprint()
