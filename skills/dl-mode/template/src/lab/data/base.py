"""Data specs. A spec builds the dataset for one split.

Training recipes read only `train` and `val`. The `test` split stays locked until the evaluate
recipe unlocks it for a confirmed final evaluation, so no training or tuning code can touch it.
Raw files under data/raw are read, never written. Processed outputs go to data/processed.
"""

_test_unlocked = False


def unlock_test_split() -> None:
    global _test_unlocked
    _test_unlocked = True


class DataSpec:
    """Builds datasets per split."""

    def dataset(self, split: str):
        """Returns the dataset for `split`, or None when the split is not provided (allowed for val only)."""
        if split not in ("train", "val", "test"):
            raise ValueError(f"unknown split {split!r}")
        if split == "test" and not _test_unlocked:
            raise PermissionError("The test split is reserved for the final evaluation: main.py evaluate --split test --confirm_final_test true")
        ds = self._build(split)
        if ds is None and split != "val":
            raise ValueError(f"{type(self).__name__} provides no {split} split")
        return ds

    def _build(self, split: str):
        raise NotImplementedError
