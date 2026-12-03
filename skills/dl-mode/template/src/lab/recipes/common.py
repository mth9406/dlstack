"""Pieces shared by the recipes: run and training settings, and the Accelerate training loop."""

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import torch
from torch.utils.data import DataLoader

from ..utils import efficiency
from ..utils.run_meta import start_run


@dataclass
class RunConfig:
    """Where a run lives and how it is identified. The directory is runs/<experiment>/<name>/seed<seed>."""

    experiment: str = field(default="default", metadata={"help": "Groups related runs; also the tracker experiment."})
    name: str = field(default="run", metadata={"help": "Run name inside the experiment. Seeds share it."})
    seed: int = field(default=0, metadata={"help": "Random seed. `make train SEEDS=\"0 1 2\"` runs one directory per seed."})
    output_root: str = field(default="runs", metadata={"help": "Root of all run directories (gitignored)."})
    resume: bool = field(default=False, metadata={"help": "Continue from the latest checkpoint in the run directory."})

    def run_dir(self) -> Path:
        return Path(self.output_root) / self.experiment / self.name / f"seed{self.seed}"


@dataclass
class TrainConfig:
    """Optimization loop settings for the Accelerate recipes."""

    max_steps: int = field(default=1000, metadata={"help": "Optimizer steps."})
    micro_batch_size: int = field(default=8, metadata={"help": "Samples per device per forward pass."})
    grad_accum_steps: int = field(default=1, metadata={"help": "Micro-batches per optimizer step. Global batch = micro_batch_size x grad_accum_steps x processes."})
    max_grad_norm: float = field(default=1.0, metadata={"help": "Gradient clipping norm. 0 disables clipping."})
    mixed_precision: str = field(default="bf16", metadata={"help": "no, fp16, or bf16."})
    no_decay_on_1d: bool = field(default=True, metadata={"help": "Exclude biases and norm weights from weight decay."})
    compile: bool = field(default=False, metadata={"help": "torch.compile through Accelerate (inductor)."})
    gradient_checkpointing: bool = field(default=False, metadata={"help": "Trade compute for activation memory."})
    num_workers: int = field(default=4, metadata={"help": "DataLoader worker processes per device."})
    log_every: int = field(default=10, metadata={"help": "Steps between logged training metrics."})
    eval_every: int = field(default=500, metadata={"help": "Steps between validation-loss checks."})
    eval_batches: int = field(default=50, metadata={"help": "Validation batches per check."})
    save_every: int = field(default=1000, metadata={"help": "Steps between checkpoints."})
    keep_last_checkpoints: int = field(default=2, metadata={"help": "Older checkpoints are deleted."})
    ema_decay: Optional[float] = field(default=None, metadata={"help": "Keep an EMA copy of the weights with this decay (diffusion). Empty disables it. Not supported with FSDP or DeepSpeed."})
    peak_tflops_per_gpu: Optional[float] = field(default=None, metadata={"help": "Peak dense TFLOPs of one GPU at the training precision, for MFU. Empty skips MFU."})


@dataclass
class SamplingConfig:
    """Preview samples logged during diffusion training."""

    every: int = field(default=1000, metadata={"help": "Steps between preview grids. 0 disables previews."})
    num_images: int = field(default=16, metadata={"help": "Images per preview grid."})
    steps: int = field(default=50, metadata={"help": "Sampler steps (NFE) per image."})


def configure_torch() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def param_groups(model: torch.nn.Module, no_decay_on_1d: bool) -> list:
    params = [p for p in model.parameters() if p.requires_grad]
    if not no_decay_on_1d:
        return [{"params": params}]
    return [{"params": [p for p in params if p.ndim >= 2]}, {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}]


def enable_gradient_checkpointing(model: torch.nn.Module) -> None:
    if not hasattr(model, "gradient_checkpointing_enable"):
        raise TypeError(f"{type(model).__name__} has no gradient_checkpointing_enable()")
    model.gradient_checkpointing_enable()


class EMA(torch.nn.Module):
    """Exponential moving average of a model's weights, kept in fp32."""

    def __init__(self, model: torch.nn.Module, decay: float):
        super().__init__()
        import copy

        self.decay = decay
        self.shadow = copy.deepcopy(model).float().eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for ema_p, p in zip(self.shadow.parameters(), model.parameters()):
            ema_p.lerp_(p.detach().float(), 1 - self.decay)


def _batches(dataloader, accelerator, consumed: int):
    n = len(dataloader)
    epoch, offset = divmod(consumed, n)
    while True:
        if hasattr(dataloader, "set_epoch"):
            dataloader.set_epoch(epoch)
        source = accelerator.skip_first_batches(dataloader, offset) if offset else dataloader
        for batch in source:
            yield batch
        epoch, offset = epoch + 1, 0


def _checkpoint_dirs(run_dir: Path) -> list:
    return sorted((run_dir / "checkpoints").glob("step_*"))


def save_checkpoint(accelerator, run_dir: Path, state: dict, keep: int) -> None:
    path = run_dir / "checkpoints" / f"step_{state['step']:08d}"
    accelerator.save_state(str(path))
    if accelerator.is_main_process:
        (path / "train_state.json").write_text(json.dumps(state))
        for old in _checkpoint_dirs(run_dir)[:-keep]:
            shutil.rmtree(old)
    accelerator.wait_for_everyone()


def load_latest_checkpoint(accelerator, run_dir: Path) -> Optional[dict]:
    done = [d for d in _checkpoint_dirs(run_dir) if (d / "train_state.json").exists()]
    if not done:
        return None
    accelerator.load_state(str(done[-1]))
    return json.loads((done[-1] / "train_state.json").read_text())


def save_final(accelerator, model, out_dir: Path) -> None:
    """Hugging Face and diffusers models are saved with save_pretrained; other modules as final/model.pt."""
    import inspect

    accelerator.wait_for_everyone()
    unwrapped = accelerator.unwrap_model(model)
    state = accelerator.get_state_dict(model)
    if hasattr(unwrapped, "save_pretrained"):
        if "state_dict" in inspect.signature(unwrapped.save_pretrained).parameters:
            unwrapped.save_pretrained(out_dir, is_main_process=accelerator.is_main_process, save_function=accelerator.save, state_dict=state)
        elif accelerator.is_main_process:
            unwrapped.save_pretrained(out_dir)
    elif accelerator.is_main_process:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(state, out_dir / "model.pt")
    accelerator.wait_for_everyone()


def run_training(
    *,
    build_model: Callable[[], torch.nn.Module],
    data,
    objective,
    optimizer: Callable,
    scheduler: Callable,
    train: TrainConfig,
    run: RunConfig,
    tracker,
    unit: str,
    units_in_batch: Callable[[dict], int],
    flops_per_unit: Callable[[torch.nn.Module, dict], Optional[float]],
    on_step: Optional[Callable] = None,
    finalize: Optional[Callable] = None,
) -> Path:
    """Accelerate training loop with gradient accumulation, resumable checkpoints, and efficiency logging.

    on_step(ctx) runs after each optimizer step; finalize(ctx) runs before the final save.
    ctx holds accelerator, model, ema, step, run_dir, tracker.
    """
    from accelerate import Accelerator
    from accelerate.utils import GradientAccumulationPlugin, set_seed

    configure_torch()
    compile_kwargs = {"dynamo_backend": "inductor"} if train.compile else {}
    accelerator = Accelerator(
        mixed_precision=train.mixed_precision,
        gradient_accumulation_plugin=GradientAccumulationPlugin(num_steps=train.grad_accum_steps, sync_with_dataloader=False),
        **compile_kwargs,
    )
    run_dir = run.run_dir()
    start_run(run_dir, experiment=run.experiment, run_name=f"{run.name}/seed{run.seed}", seed=run.seed, resume=run.resume, tracker=tracker)

    set_seed(run.seed)
    model = build_model()
    if train.gradient_checkpointing:
        enable_gradient_checkpointing(model)
    params = efficiency.count_parameters(model)
    opt = optimizer(param_groups(model, train.no_decay_on_1d))
    sched = scheduler(opt)
    loader_args = {"num_workers": train.num_workers, "pin_memory": torch.cuda.is_available(), "persistent_workers": train.num_workers > 0}
    train_dl = DataLoader(data.dataset("train"), batch_size=train.micro_batch_size, shuffle=True, drop_last=True, **loader_args)
    val_ds = data.dataset("val")
    val_dl = DataLoader(val_ds, batch_size=train.micro_batch_size, shuffle=False, **loader_args) if val_ds is not None else None

    model, opt, train_dl = accelerator.prepare(model, opt, train_dl)
    if val_dl is not None:
        val_dl = accelerator.prepare(val_dl)
    accelerator.register_for_checkpointing(sched)
    ema = None
    if train.ema_decay:
        ema = EMA(accelerator.unwrap_model(model), train.ema_decay).to(accelerator.device)
        accelerator.register_for_checkpointing(ema)

    state = {"step": 0, "micro_batches": 0}
    if run.resume:
        state = load_latest_checkpoint(accelerator, run_dir) or state
    if state["step"] == 0:
        set_seed(run.seed, device_specific=True)

    unit_flops, measured = None, False
    meter, batches = efficiency.RateMeter(), _batches(train_dl, accelerator, state["micro_batches"])
    ctx = {"accelerator": accelerator, "model": model, "ema": ema, "run_dir": run_dir, "tracker": tracker, "step": state["step"]}
    model.train()
    while state["step"] < train.max_steps:
        loss_sum, grad_norm, extra = torch.zeros((), device=accelerator.device), None, {}
        for _ in range(train.grad_accum_steps):
            batch = next(batches)
            state["micro_batches"] += 1
            if not measured:
                unit_flops, measured = flops_per_unit(accelerator.unwrap_model(model), batch), True
                meter.start()
            with accelerator.accumulate(model):
                loss, logs = objective(model, batch)
                accelerator.backward(loss)
                if accelerator.sync_gradients and train.max_grad_norm > 0:
                    grad_norm = accelerator.clip_grad_norm_(model.parameters(), train.max_grad_norm)
                opt.step()
                opt.zero_grad(set_to_none=True)
            loss_sum += loss.detach()
            extra = {k: v for k, v in logs.items() if k != "loss"}
            meter.add(units_in_batch(batch))
        sched.step()
        if ema is not None:
            ema.update(accelerator.unwrap_model(model))
        state["step"] += 1
        step = ctx["step"] = state["step"]

        if step % train.log_every == 0 or step == train.max_steps:
            rate = meter.lap()
            metrics = {"train/loss": accelerator.reduce(loss_sum / train.grad_accum_steps, "mean").item(), "train/lr": sched.get_last_lr()[0]}
            metrics.update({f"train/{k}": accelerator.reduce(v.float(), "mean").item() for k, v in extra.items()})
            if grad_norm is not None:
                metrics["train/grad_norm"] = float(grad_norm)
            if rate is not None:
                global_rate = rate * accelerator.num_processes
                metrics[f"train/{unit}_per_sec"] = global_rate
                util = efficiency.mfu(global_rate, unit_flops or 0, train.peak_tflops_per_gpu, accelerator.num_processes)
                if util is not None and unit_flops:
                    metrics["train/mfu"] = util
            tracker.log_metrics(metrics, step)
        if val_dl is not None and (step % train.eval_every == 0 or step == train.max_steps):
            tracker.log_metrics({"val/loss": validation_loss(accelerator, model, objective, val_dl, train.eval_batches)}, step)
        if on_step is not None:
            on_step(ctx)
        if step % train.save_every == 0 or step == train.max_steps:
            save_checkpoint(accelerator, run_dir, state, train.keep_last_checkpoints)

    if finalize is not None:
        finalize(ctx)
    save_final(accelerator, model, run_dir / "final")
    if ema is not None and accelerator.is_main_process:
        torch.save(ema.shadow.state_dict(), run_dir / "final" / "ema.pt")
    if accelerator.is_main_process:
        rate = meter.steady_median()
        report = {
            **params,
            "unit": unit,
            f"{unit}_per_sec_median": rate * accelerator.num_processes if rate else None,
            "train_flops_per_unit": unit_flops,
            "mfu_median": efficiency.mfu(rate * accelerator.num_processes, unit_flops, train.peak_tflops_per_gpu, accelerator.num_processes) if rate and unit_flops else None,
            "world_size": accelerator.num_processes,
            "global_batch": train.micro_batch_size * train.grad_accum_steps * accelerator.num_processes,
        }
        (run_dir / "efficiency.json").write_text(json.dumps(report, indent=2))
        tracker.log_artifact(run_dir / "efficiency.json")
    tracker.end()
    accelerator.end_training()
    return run_dir


@torch.no_grad()
def validation_loss(accelerator, model, objective, dataloader, max_batches: int) -> float:
    model.eval()
    total, count = torch.zeros((), device=accelerator.device), 0
    for i, batch in enumerate(dataloader):
        if i >= max_batches:
            break
        loss, _ = objective(model, batch)
        total += loss.detach()
        count += 1
    model.train()
    return accelerator.reduce(total / max(count, 1), "mean").item()
