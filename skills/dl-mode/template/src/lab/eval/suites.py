"""Evaluation suites. Each produces registered metrics with the registered implementation and protocol."""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..data.base import DataSpec
from ..models.base import ModelSpec, torch_dtype
from ..objectives.base import Objective, model_output
from .metrics import bits_per_byte
from .registry import REGISTRY, check_registered


@dataclass
class SuiteResult:
    metrics: dict
    nonstandard: list = field(default_factory=list)
    details: dict = field(default_factory=dict)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EvalSuite:
    """One family of evaluations. Subclasses set `supported` to the registry keys they can produce."""

    supported: tuple = ()

    def __init__(self, metrics: list):
        check_registered(metrics)
        unsupported = [m for m in metrics if m not in self.supported]
        if unsupported:
            raise ValueError(f"{type(self).__name__} cannot produce {unsupported}; it supports {list(self.supported)}")
        self.metrics = list(metrics)

    def run(self, split: str, out_dir: Path) -> SuiteResult:
        raise NotImplementedError


class LMLikelihood(EvalSuite):
    """Loss, perplexity, and bits per byte of a language model on one split.

    Args:
        model: Model to evaluate, usually HFPretrained on a run's final/ directory.
        data: Token data with the split to evaluate, usually PackedTokens.
        metrics: Any of loss, perplexity, bits_per_byte.
        batch_size: Sequences per forward pass.
        max_batches: Evaluate only this many batches. Results are then tagged nonstandard.
        dtype: Autocast dtype on GPU.
    """

    supported = ("loss", "perplexity", "bits_per_byte")

    def __init__(self, model: ModelSpec, data: DataSpec, metrics: list[str] = ["loss", "perplexity"], batch_size: int = 8, max_batches: Optional[int] = None, dtype: str = "bfloat16"):
        super().__init__(list(metrics))
        self.model, self.data, self.batch_size, self.max_batches, self.dtype = model, data, batch_size, max_batches, dtype

    @torch.no_grad()
    def run(self, split, out_dir):
        device = _device()
        net = self.model.build().to(device).eval()
        loader = DataLoader(self.data.dataset(split), batch_size=self.batch_size)
        nll, tokens = 0.0, 0
        with torch.autocast(device.type, dtype=torch_dtype(self.dtype), enabled=device.type == "cuda"):
            for i, batch in enumerate(loader):
                if self.max_batches is not None and i >= self.max_batches:
                    break
                ids = batch["input_ids"].to(device)
                logits = model_output(net(input_ids=ids))
                nll += F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="sum").item()
                tokens += ids[:, 1:].numel()
        loss = nll / tokens
        values = {"loss": loss, "perplexity": math.exp(loss)}
        if "bits_per_byte" in self.metrics:
            values["bits_per_byte"] = bits_per_byte(loss, self.data.bytes_per_token(split))
        nonstandard = list(self.metrics) if self.max_batches is not None else []
        return SuiteResult({m: values[m] for m in self.metrics}, nonstandard, {"tokens": tokens})


class LMHarness(EvalSuite):
    """Benchmarks through lm-evaluation-harness, with the task, n-shot, and metric fixed by the registry.

    Benchmarks are final-only: they run with --split test after confirmation, never during development.

    Args:
        pretrained: Hugging Face model directory (a run's final/) or a Hub id pinned with revision.
        metrics: Registry keys starting with lm_eval/.
        revision: Commit hash for a Hub id.
        batch_size: Batch size, or auto.
        dtype: Model dtype.
        limit: Examples per task. Results are then tagged nonstandard.
    """

    supported = tuple(k for k in REGISTRY if k.startswith("lm_eval/"))

    def __init__(self, pretrained: str, metrics: list[str], revision: Optional[str] = None, batch_size: str = "auto", dtype: str = "bfloat16", limit: Optional[int] = None):
        super().__init__(metrics)
        from ..models.base import require_pinned

        require_pinned(pretrained, revision)
        self.pretrained, self.revision, self.batch_size, self.dtype, self.limit = pretrained, revision, batch_size, dtype, limit

    def run(self, split, out_dir):
        if split != "test":
            raise PermissionError("Benchmarks are final-only. Run evaluate with --split test --confirm_final_test true.")
        import lm_eval

        model_args = f"pretrained={self.pretrained},dtype={self.dtype}" + (f",revision={self.revision}" if self.revision else "")
        by_shots = {}
        for key in self.metrics:
            by_shots.setdefault(REGISTRY[key].protocol["num_fewshot"], []).append(key)
        values = {}
        for shots, keys in sorted(by_shots.items()):
            tasks = [REGISTRY[k].protocol["task"] for k in keys]
            out = lm_eval.simple_evaluate(model="hf", model_args=model_args, tasks=tasks, num_fewshot=shots, batch_size=self.batch_size, limit=self.limit)
            (out_dir / f"lm_eval_{shots}shot.json").write_text(json.dumps({"results": out.get("results"), "groups": out.get("groups")}, indent=2, default=str), encoding="utf-8")
            for key in keys:
                protocol = REGISTRY[key].protocol
                table = (out.get("results") or {}).get(protocol["task"]) or (out.get("groups") or {}).get(protocol["task"])
                if not table or protocol["metric"] not in table:
                    raise KeyError(f"lm-eval output has no {protocol['metric']} for {protocol['task']}; see {out_dir}")
                values[key] = float(table[protocol["metric"]])
        nonstandard = list(self.metrics) if self.limit is not None else []
        return SuiteResult(values, nonstandard)


class GenerativeFID(EvalSuite):
    """FID (clean-fid) and Inception Score (torch-fidelity) of generated images against a reference directory.

    Both libraries download Inception weights on first use. Place them in their caches beforehand when
    external downloads are not allowed.

    Args:
        model: Generator, usually Custom with a checkpoint (final/model.pt or final/ema.pt).
        objective: The training objective; its sampler generates the images.
        reference_dir: Directory of reference images, such as the training set at the same resolution.
        image_size: Height and width of generated images.
        channels: Image channels.
        metrics: Any of fid, inception_score.
        num_samples: Images to generate. Anything other than the registered count is tagged nonstandard.
        sampling_steps: Sampler steps (NFE) per image.
        batch_size: Images per sampling batch.
        num_classes: Class count for class-conditional models; labels cycle through the classes.
        seed: Seed of the sampling noise.
    """

    supported = ("fid", "inception_score")

    def __init__(
        self,
        model: ModelSpec,
        objective: Objective,
        reference_dir: str,
        image_size: int,
        channels: int = 3,
        metrics: list[str] = ["fid"],
        num_samples: int = 50000,
        sampling_steps: int = 50,
        batch_size: int = 64,
        num_classes: int = 0,
        seed: int = 0,
    ):
        super().__init__(list(metrics))
        self.model, self.objective, self.reference_dir = model, objective, reference_dir
        self.image_size, self.channels, self.num_samples, self.sampling_steps = image_size, channels, num_samples, sampling_steps
        self.batch_size, self.num_classes, self.seed = batch_size, num_classes, seed

    @torch.no_grad()
    def _generate(self, out: Path) -> float:
        from torchvision.utils import save_image
        import time

        device = _device()
        net = self.model.build().to(device).eval()
        generator = torch.Generator(device=device).manual_seed(self.seed)
        out.mkdir(parents=True, exist_ok=True)
        start, done = time.perf_counter(), 0
        while done < self.num_samples:
            n = min(self.batch_size, self.num_samples - done)
            labels = (torch.arange(done, done + n, device=device) % self.num_classes) if self.num_classes else None
            images = self.objective.sample(net, (n, self.channels, self.image_size, self.image_size), self.sampling_steps, labels, generator, device)
            for i, image in enumerate(((images.float().clamp(-1, 1) + 1) / 2).cpu()):
                save_image(image, out / f"{done + i:06d}.png")
            done += n
        return (time.perf_counter() - start) / self.num_samples

    def run(self, split, out_dir):
        samples = out_dir / "samples"
        seconds = self._generate(samples)
        values = {}
        if "fid" in self.metrics:
            from cleanfid import fid

            values["fid"] = float(fid.compute_fid(str(samples), self.reference_dir, mode="clean", num_workers=0))
        if "inception_score" in self.metrics:
            import torch_fidelity

            scores = torch_fidelity.calculate_metrics(input1=str(samples), isc=True, cuda=torch.cuda.is_available(), verbose=False)
            values["inception_score"] = float(scores["inception_score_mean"])
        nonstandard = [m for m in self.metrics if self.num_samples != REGISTRY[m].protocol["num_samples"]]
        return SuiteResult(values, nonstandard, {"seconds_per_image": seconds, "nfe": self.sampling_steps, "num_samples": self.num_samples})
