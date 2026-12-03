"""Pre-commit checks, run by .githooks/pre-commit.

Blocks: files under data/ (except the manifest and .gitkeep), runs/, mlruns/, mlartifacts/; files over
LAB_MAX_FILE_MB (default 5); stale configs/_options/ when code or configs changed; duplicate bib entries.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCKED = ("data/", "runs/", "mlruns/", "mlartifacts/")
ALLOWED = ("data/MANIFEST.sha256",)


def staged() -> list:
    out = subprocess.run(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"], capture_output=True, check=True, cwd=ROOT).stdout
    return [p for p in out.decode().split("\0") if p]


def staged_size(path: str) -> int:
    out = subprocess.run(["git", "cat-file", "-s", f":{path}"], capture_output=True, text=True, check=True, cwd=ROOT).stdout
    return int(out.strip())


def main() -> int:
    limit = float(os.environ.get("LAB_MAX_FILE_MB", "5")) * 1024 * 1024
    files = staged()
    errors = []
    for path in files:
        if path.startswith(BLOCKED) and path not in ALLOWED and not path.endswith(".gitkeep"):
            errors.append(f"{path}: data and run outputs stay out of git")
        elif staged_size(path) > limit:
            errors.append(f"{path}: {staged_size(path) / 1e6:.1f} MB is over the {limit / 1e6:.0f} MB limit (LAB_MAX_FILE_MB)")
    if any(p.startswith(("src/", "configs/")) or p == "tools/gen_config_options.py" for p in files):
        if subprocess.run([sys.executable, "tools/gen_config_options.py", "--check"], cwd=ROOT).returncode:
            errors.append("configs/_options/ is stale; run `make config-options` and stage the result")
    if "references.bib" in files:
        if subprocess.run([sys.executable, "tools/bib_check.py", "references.bib"], cwd=ROOT).returncode:
            errors.append("references.bib has duplicate entries")
    for e in errors:
        print(f"pre-commit: {e}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
