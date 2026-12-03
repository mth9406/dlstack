"""Create or verify data/MANIFEST.sha256, the checksums of everything under data/raw.

    python tools/manifest.py create          # once, after the raw data is in place
    python tools/manifest.py verify          # file list and sizes (what every run checks)
    python tools/manifest.py verify --full   # rehash every file
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab.utils import manifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["create", "verify"])
    parser.add_argument("--full", action="store_true", help="verify: rehash every file")
    parser.add_argument("--force", action="store_true", help="create: overwrite an existing manifest")
    args = parser.parse_args()
    if args.command == "create":
        n = manifest.create(force=args.force)
        print(f"wrote {manifest.MANIFEST} for {n} files")
        return 0
    if not manifest.MANIFEST.exists():
        print(f"{manifest.MANIFEST} does not exist; run `python tools/manifest.py create`")
        return 1
    problems = manifest.verify(full=args.full)
    for p in problems:
        print(p)
    print(f"{'FAIL' if problems else 'OK'}: {len(problems)} problems ({'full hash' if args.full else 'list and sizes'})")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
