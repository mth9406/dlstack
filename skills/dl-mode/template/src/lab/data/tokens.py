"""Token data for language-model pre-training."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .base import DataSpec

_SPLIT_SEED = {"train": 0, "val": 1, "test": 2}


class _TokenWindows(Dataset):
    def __init__(self, path: Path, dtype: str, seq_len: int):
        self.path, self.dtype, self.seq_len = path, np.dtype(dtype), seq_len
        self.n = path.stat().st_size // self.dtype.itemsize // seq_len
        self._data = None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self._data is None:
            self._data = np.memmap(self.path, dtype=self.dtype, mode="r")
        chunk = self._data[i * self.seq_len : (i + 1) * self.seq_len]
        return {"input_ids": torch.from_numpy(chunk.astype(np.int64))}


class PackedTokens(DataSpec):
    """Pre-tokenized corpus written by tools/tokenize_text.py, read as consecutive fixed-length windows.

    Args:
        root: Directory under data/processed holding <split>.bin and meta.json.
        seq_len: Tokens per sequence.
    """

    def __init__(self, root: str, seq_len: int):
        self.root, self.seq_len = Path(root), seq_len

    def _meta(self) -> dict:
        return json.loads((self.root / "meta.json").read_text(encoding="utf-8"))

    def _build(self, split):
        path = self.root / f"{split}.bin"
        if not path.exists():
            return None
        return _TokenWindows(path, self._meta()["dtype"], self.seq_len)

    def bytes_per_token(self, split: str) -> float:
        """UTF-8 bytes per token in this split, for bits-per-byte."""
        counts = self._meta()["splits"][split]
        return counts["bytes"] / counts["tokens"]


class _TensorDict(Dataset):
    def __init__(self, **tensors):
        self.tensors = tensors
        self.n = len(next(iter(tensors.values())))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.tensors.items()}


class SyntheticTokens(DataSpec):
    """Random token ids. For smoke tests only.

    Args:
        vocab_size: Upper bound of the ids.
        seq_len: Tokens per sequence.
        num_samples: Sequences per split.
    """

    def __init__(self, vocab_size: int, seq_len: int, num_samples: int = 256):
        self.vocab_size, self.seq_len, self.num_samples = vocab_size, seq_len, num_samples

    def _build(self, split):
        g = torch.Generator().manual_seed(_SPLIT_SEED[split])
        return _TensorDict(input_ids=torch.randint(0, self.vocab_size, (self.num_samples, self.seq_len), generator=g))
