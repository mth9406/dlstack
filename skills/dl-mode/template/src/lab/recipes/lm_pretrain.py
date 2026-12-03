from typing import Callable, Iterable

import torch

from ..data.base import DataSpec
from ..models.base import ModelSpec
from ..objectives.base import Objective
from ..utils.efficiency import lm_train_flops_per_token
from ..utils.tracking import Tracker
from .common import RunConfig, TrainConfig, run_training


def lm_pretrain(
    model: ModelSpec,
    data: DataSpec,
    objective: Objective,
    optimizer: Callable[[Iterable], torch.optim.Optimizer],
    scheduler: Callable[[torch.optim.Optimizer], torch.optim.lr_scheduler.LRScheduler],
    tracker: Tracker,
    train: TrainConfig = TrainConfig(),
    run: RunConfig = RunConfig(),
) -> None:
    """Pre-train a language model with an Accelerate loop.

    Args:
        model: Architecture to train, usually HFFromConfig or Custom.
        data: Token data, usually PackedTokens.
        objective: Training loss, usually NextTokenLoss.
        optimizer: Optimizer class and arguments; parameter groups are passed in.
        scheduler: Learning-rate schedule, stepped once per optimizer step.
        tracker: Experiment tracker.
        train: Optimization loop settings.
        run: Run identity and output directory.
    """
    n_params = {}

    def build():
        net = model.build()
        n_params["n"] = sum(p.numel() for p in net.parameters())
        return net

    run_training(
        build_model=build,
        data=data,
        objective=objective,
        optimizer=optimizer,
        scheduler=scheduler,
        train=train,
        run=run,
        tracker=tracker,
        unit="tokens",
        units_in_batch=lambda batch: batch["input_ids"].numel(),
        flops_per_unit=lambda net, batch: lm_train_flops_per_token(n_params["n"]),
    )
