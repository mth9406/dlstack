"""Image data for diffusion and flow models. Pixels are scaled to [-1, 1]."""

import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from .base import DataSpec
from .tokens import _SPLIT_SEED, _TensorDict

_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _transform(resolution: int, channels: int, flip: bool):
    from torchvision import transforms

    steps = [transforms.Resize(resolution), transforms.CenterCrop(resolution)]
    if flip:
        steps.append(transforms.RandomHorizontalFlip())
    steps += [transforms.ToTensor(), transforms.Normalize([0.5] * channels, [0.5] * channels)]
    return transforms.Compose(steps)


def _load(path: Path, channels: int) -> Image.Image:
    return Image.open(path).convert("RGB" if channels == 3 else "L")


class _Folder(Dataset):
    def __init__(self, files, labels, transform, channels):
        self.files, self.labels, self.transform, self.channels = files, labels, transform, channels

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        item = {"pixel_values": self.transform(_load(self.files[i], self.channels))}
        if self.labels is not None:
            item["labels"] = self.labels[i]
        return item


class ImageFolderData(DataSpec):
    """Images under <root>/<split>/. With class_conditional, each subfolder of a split is one class.

    Args:
        root: Dataset directory, under data/raw or data/processed.
        resolution: Output height and width after resize and center crop.
        channels: 3 for RGB, 1 for grayscale.
        class_conditional: Return labels from subfolder names, sorted alphabetically.
        random_flip: Horizontal flip augmentation on the train split.
    """

    def __init__(self, root: str, resolution: int, channels: int = 3, class_conditional: bool = False, random_flip: bool = True):
        self.root, self.resolution, self.channels = Path(root), resolution, channels
        self.class_conditional, self.random_flip = class_conditional, random_flip

    def _build(self, split):
        base = self.root / split
        if not base.is_dir():
            return None
        files = sorted(p for p in base.rglob("*") if p.suffix.lower() in _EXTENSIONS)
        labels = None
        if self.class_conditional:
            classes = sorted(d.name for d in base.iterdir() if d.is_dir())
            index = {name: i for i, name in enumerate(classes)}
            labels = [index[p.relative_to(base).parts[0]] for p in files]
        flip = self.random_flip and split == "train"
        return _Folder(files, labels, _transform(self.resolution, self.channels, flip), self.channels)


class SyntheticImages(DataSpec):
    """Random images in [-1, 1]. For smoke tests only.

    Args:
        num_samples: Images per split.
        resolution: Height and width.
        channels: Image channels.
        num_classes: Random labels in [0, num_classes); 0 for none.
    """

    def __init__(self, num_samples: int = 256, resolution: int = 16, channels: int = 3, num_classes: int = 0):
        self.num_samples, self.resolution, self.channels, self.num_classes = num_samples, resolution, channels, num_classes

    def _build(self, split):
        g = torch.Generator().manual_seed(_SPLIT_SEED[split])
        x = torch.rand(self.num_samples, self.channels, self.resolution, self.resolution, generator=g) * 2 - 1
        if self.num_classes:
            return _TensorDict(pixel_values=x, labels=torch.randint(0, self.num_classes, (self.num_samples,), generator=g))
        return _TensorDict(pixel_values=x)


class _Pairs(Dataset):
    def __init__(self, rows, root, transform, channels):
        self.rows, self.root, self.transform, self.channels = rows, root, transform, channels

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        item = {
            "pixel_values_w": self.transform(_load(self.root / row["chosen"], self.channels)),
            "pixel_values_l": self.transform(_load(self.root / row["rejected"], self.channels)),
        }
        if "label" in row:
            item["labels"] = int(row["label"])
        return item


class ImagePreferencePairs(DataSpec):
    """Preference pairs listed in <root>/<split>.jsonl, one {"chosen": path, "rejected": path, "label": optional int} per line.

    Args:
        root: Directory holding the jsonl files; image paths are relative to it.
        resolution: Output height and width.
        channels: 3 for RGB, 1 for grayscale.
    """

    def __init__(self, root: str, resolution: int, channels: int = 3):
        self.root, self.resolution, self.channels = Path(root), resolution, channels

    def _build(self, split):
        path = self.root / f"{split}.jsonl"
        if not path.exists():
            return None
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return _Pairs(rows, self.root, _transform(self.resolution, self.channels, flip=False), self.channels)


class SyntheticImagePairs(DataSpec):
    """Random preference pairs. For smoke tests only.

    Args:
        num_samples: Pairs per split.
        resolution: Height and width.
        channels: Image channels.
    """

    def __init__(self, num_samples: int = 128, resolution: int = 16, channels: int = 3):
        self.num_samples, self.resolution, self.channels = num_samples, resolution, channels

    def _build(self, split):
        g = torch.Generator().manual_seed(_SPLIT_SEED[split])
        shape = (self.num_samples, self.channels, self.resolution, self.resolution)
        return _TensorDict(pixel_values_w=torch.rand(shape, generator=g) * 2 - 1, pixel_values_l=torch.rand(shape, generator=g) * 2 - 1)
