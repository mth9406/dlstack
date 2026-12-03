"""Tokenize raw text into data/processed for lm_pretrain (PackedTokens). Reads data/raw; never writes there.

Each input line of a .jsonl file is one document (its --text-field), and each .txt file is one document.
Documents are split into train, val, and test by a hash of their position, then concatenated with an EOS
token between documents. Writes <out>/{train,val,test}.bin and meta.json with token and UTF-8 byte counts.

    python tools/tokenize_text.py --tokenizer <dir or hub id> --revision <commit> \
        --inputs "data/raw/corpus/*.jsonl" --out data/processed/corpus_v1 --val 0.005 --test 0.005
"""

import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab.models.base import require_pinned  # noqa: E402


def documents(paths, field):
    for path in paths:
        if path.suffix == ".jsonl":
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)[field]
        else:
            yield path.read_text(encoding="utf-8")


def split_of(index: int, val: float, test: float) -> str:
    u = int(hashlib.sha256(str(index).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if u < test else "val" if u < test + val else "train"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--inputs", required=True, help="glob of .jsonl or .txt files")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--val", type=float, default=0.005)
    parser.add_argument("--test", type=float, default=0.005)
    args = parser.parse_args()
    if not str(args.out).replace("\\", "/").startswith("data/processed/"):
        print("--out must be under data/processed/")
        return 1
    require_pinned(args.tokenizer, args.revision)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision)
    dtype = np.uint16 if len(tok) < 2**16 else np.uint32
    args.out.mkdir(parents=True, exist_ok=True)
    files = {s: (args.out / f"{s}.bin").open("wb") for s in ("train", "val", "test")}
    counts = {s: {"tokens": 0, "bytes": 0, "documents": 0} for s in files}
    paths = sorted(Path(p) for p in glob.glob(args.inputs, recursive=True))
    for i, text in enumerate(documents(paths, args.text_field)):
        split = split_of(i, args.val, args.test)
        ids = tok(text, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        np.asarray(ids, dtype=dtype).tofile(files[split])
        counts[split]["tokens"] += len(ids)
        counts[split]["bytes"] += len(text.encode("utf-8"))
        counts[split]["documents"] += 1
    for f in files.values():
        f.close()
    meta = {"tokenizer": args.tokenizer, "revision": args.revision, "dtype": np.dtype(dtype).name, "inputs": [p.as_posix() for p in paths], "splits": counts}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
