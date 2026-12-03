"""Entry point: python main.py <recipe> --config configs/<recipe>/<file>.yaml"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from lab.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
