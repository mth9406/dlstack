import time
from typing import Callable, Iterable, Optional

import torch

from ..data.base import DataSpec
from ..models.base import ModelSpec
from ..models.peft import LoraSpec
from ..objectives.base import Objective
from ..utils.efficiency import forward_flops
from ..utils.tracking import Tracker
from .common import RunConfig, SamplingConfig, TrainConfig, run_training


def _image_key(batch: dict) -> str:
    return "pixel_values" if "pixel_values" in batch else "pixel_values_w"


def _train_flops(objective):
    """Training FLOPs per unit, taking a backward pass as twice its forward.

    Plain objectives: 3 forwards per image. DiffusionDPO: per pair, 2 trained forwards (3x each) plus
    2 reference forwards without gradients, so 8 forwards of one image.
    """
    base = getattr(objective, "base", objective)
    multiplier = 8.0 if base is not objective else 3.0

    def measure(net, batch):
        x0 = batch[_image_key(batch)][:1]
        labels = batch.get("labels")
        labels = None if labels is None else labels[:1]
        t = base.sample_t(1, x0.device)
        x_t, _ = base.corrupt(x0, torch.randn_like(x0), t)
        return multiplier * forward_flops(lambda: base.predict(net, x_t, t, labels))

    return measure


def _to_pil_grid(images: torch.Tensor):
    from torchvision.transforms.functional import to_pil_image
    from torchvision.utils import make_grid

    grid = make_grid(((images.float().clamp(-1, 1) + 1) / 2).cpu(), nrow=max(1, int(len(images) ** 0.5)))
    return to_pil_image(grid)


def _previews(objective, sampling: SamplingConfig, image_shape: tuple):
    """Logs a grid of samples, the sampler's NFE, and seconds per image.

    Runs on the main process, so it is skipped under FSDP and DeepSpeed, where every process holds a shard.
    """

    def on_step(ctx):
        accelerator, step = ctx["accelerator"], ctx["step"]
        if not sampling.every or step % sampling.every or not accelerator.is_main_process:
            return
        if accelerator.distributed_type.name in ("FSDP", "DEEPSPEED"):
            return
        net = ctx["ema"].shadow if ctx["ema"] is not None else accelerator.unwrap_model(ctx["model"])
        num_classes = getattr(net, "num_classes", 0) or 0
        labels = torch.arange(sampling.num_images, device=accelerator.device) % num_classes if num_classes else None
        generator = torch.Generator(device=accelerator.device).manual_seed(0)
        was_training = net.training
        net.eval()
        start = time.perf_counter()
        with accelerator.autocast():
            images = objective.sample(net, (sampling.num_images, *image_shape), sampling.steps, labels, generator, accelerator.device)
        seconds = (time.perf_counter() - start) / sampling.num_images
        net.train(was_training)
        ctx["tracker"].log_image("samples", _to_pil_grid(images), step)
        ctx["tracker"].log_metrics({"sample/seconds_per_image": seconds, "sample/nfe": sampling.steps}, step)

    return on_step


def _image_shape(data: DataSpec) -> tuple:
    item = data.dataset("train")[0]
    return tuple(item[_image_key(item)].shape)


def diffusion_pretrain(
    model: ModelSpec,
    data: DataSpec,
    objective: Objective,
    optimizer: Callable[[Iterable], torch.optim.Optimizer],
    scheduler: Callable[[torch.optim.Optimizer], torch.optim.lr_scheduler.LRScheduler],
    tracker: Tracker,
    sampling: SamplingConfig = SamplingConfig(),
    train: TrainConfig = TrainConfig(),
    run: RunConfig = RunConfig(),
) -> None:
    """Pre-train a diffusion or flow-matching model with an Accelerate loop.

    Args:
        model: Denoising network, usually Custom(DiT) or DiffusersFromConfig.
        data: Images, usually ImageFolderData.
        objective: FlowMatching or DDPM.
        optimizer: Optimizer class and arguments; parameter groups are passed in.
        scheduler: Learning-rate schedule, stepped once per optimizer step.
        tracker: Experiment tracker.
        sampling: Preview samples logged during training.
        train: Optimization loop settings.
        run: Run identity and output directory.
    """
    _train_images(model.build, data, objective, optimizer, scheduler, tracker, sampling, train, run)


def diffusion_ft(
    model: ModelSpec,
    data: DataSpec,
    objective: Objective,
    optimizer: Callable[[Iterable], torch.optim.Optimizer],
    scheduler: Callable[[torch.optim.Optimizer], torch.optim.lr_scheduler.LRScheduler],
    tracker: Tracker,
    lora: Optional[LoraSpec] = None,
    sampling: SamplingConfig = SamplingConfig(),
    train: TrainConfig = TrainConfig(),
    run: RunConfig = RunConfig(),
) -> None:
    """Fine-tune or align a pre-trained diffusion or flow model, optionally through a LoRA adapter.

    FlowMatching or DDPM as the objective fine-tunes on new images. DiffusionDPO aligns on preference pairs
    and needs `lora`, because the frozen base weights serve as the reference model.

    Args:
        model: Pre-trained network, usually DiffusersPretrained or Custom with a checkpoint.
        data: Images (ImageFolderData) or preference pairs (ImagePreferencePairs).
        objective: FlowMatching, DDPM, or DiffusionDPO.
        optimizer: Optimizer class and arguments; parameter groups are passed in.
        scheduler: Learning-rate schedule, stepped once per optimizer step.
        tracker: Experiment tracker.
        lora: LoRA adapter settings. Empty trains all weights.
        sampling: Preview samples logged during training.
        train: Optimization loop settings.
        run: Run identity and output directory.
    """

    def build():
        net = model.build()
        if lora is None:
            return net
        from peft import get_peft_model

        return get_peft_model(net, lora.build())

    def finalize(ctx):
        accelerator = ctx["accelerator"]
        unwrapped = accelerator.unwrap_model(ctx["model"])
        if lora is None or not accelerator.is_main_process or not hasattr(unwrapped, "merge_and_unload"):
            return
        import copy

        merged = copy.deepcopy(unwrapped).merge_and_unload()
        out = ctx["run_dir"] / "final_merged"
        if hasattr(merged, "save_pretrained"):
            merged.save_pretrained(out)
        else:
            out.mkdir(parents=True, exist_ok=True)
            torch.save(merged.state_dict(), out / "model.pt")

    _train_images(build, data, objective, optimizer, scheduler, tracker, sampling, train, run, finalize)


def _train_images(build, data, objective, optimizer, scheduler, tracker, sampling, train, run, finalize=None):
    pairs = hasattr(objective, "base")
    run_training(
        build_model=build,
        data=data,
        objective=objective,
        optimizer=optimizer,
        scheduler=scheduler,
        train=train,
        run=run,
        tracker=tracker,
        unit="pairs" if pairs else "images",
        units_in_batch=lambda batch: batch[_image_key(batch)].shape[0],
        flops_per_unit=_train_flops(objective),
        on_step=_previews(objective, sampling, _image_shape(data)),
        finalize=finalize,
    )
