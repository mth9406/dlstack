"""Text datasets for the TRL post-training recipes, as Hugging Face `datasets.Dataset` objects.

Each recipe expects the column layout its TRL trainer reads:
  sft   text, or prompt and completion, or messages
  dpo   prompt, chosen, rejected
  grpo  prompt, plus any columns the reward functions read (such as answer)
"""

from typing import Literal, Optional

from ..models.base import require_pinned
from .base import DataSpec


class JsonlData(DataSpec):
    """Local JSON Lines files, one per split.

    Args:
        files: Map from split (train, val, test) to a .jsonl path.
    """

    def __init__(self, files: dict):
        self.files = files

    def _build(self, split):
        if split not in self.files:
            return None
        from datasets import load_dataset

        return load_dataset("json", data_files=self.files[split], split="train")


class HubData(DataSpec):
    """A Hugging Face Hub dataset pinned to a commit.

    Args:
        path: Dataset id on the Hub, or a local directory.
        revision: Commit hash. Required for Hub ids.
        name: Dataset configuration name.
        splits: Map from split (train, val, test) to the dataset's own split name.
    """

    def __init__(self, path: str, revision: Optional[str] = None, name: Optional[str] = None, splits: Optional[dict] = None):
        require_pinned(path, revision)
        self.path, self.revision, self.name = path, revision, name
        self.splits = splits or {"train": "train", "val": "validation", "test": "test"}

    def _build(self, split):
        if split not in self.splits:
            return None
        from datasets import load_dataset

        return load_dataset(self.path, self.name, revision=self.revision, split=self.splits[split])


class ToyText(DataSpec):
    """Tiny in-memory datasets for smoke tests.

    Args:
        kind: sft (text), preference (prompt, chosen, rejected), or prompt (prompt, answer).
        num_samples: Rows per split.
    """

    def __init__(self, kind: Literal["sft", "preference", "prompt"], num_samples: int = 64):
        self.kind, self.num_samples = kind, num_samples

    def _build(self, split):
        from datasets import Dataset

        offset = {"train": 0, "val": 1000, "test": 2000}[split]
        rows = []
        for i in range(offset, offset + self.num_samples):
            a, b = i % 7, i % 5
            question = f"What is {a} plus {b}?"
            if self.kind == "sft":
                rows.append({"text": f"{question} The answer is {a + b}."})
            elif self.kind == "preference":
                rows.append({"prompt": question, "chosen": f" {a + b}", "rejected": f" {a + b + 1}"})
            else:
                rows.append({"prompt": f"{question} Answer with a number.", "answer": str(a + b)})
        return Dataset.from_list(rows)
