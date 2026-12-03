"""Learning-rate schedules. Each is called with the optimizer only; set the other arguments in the config.

The scheduler steps once per optimizer step, so warmup_steps and total_steps count optimizer steps.
torch.optim.lr_scheduler classes work too, through class_path.
"""

import math

from torch.optim.lr_scheduler import LambdaLR


class WarmupCosine(LambdaLR):
    """Linear warmup, then cosine decay to min_lr_ratio times the peak.

    Args:
        warmup_steps: Steps of linear warmup from 0.
        total_steps: Step where the decay ends. Usually train.max_steps.
        min_lr_ratio: Final learning rate as a fraction of the peak.
    """

    def __init__(self, optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1):
        self.warmup_steps, self.total_steps, self.min_lr_ratio = warmup_steps, total_steps, min_lr_ratio
        super().__init__(optimizer, self._factor)

    def _factor(self, step: int) -> float:
        if step < self.warmup_steps:
            return (step + 1) / self.warmup_steps
        progress = min(1.0, (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps))
        return self.min_lr_ratio + (1 - self.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


class WarmupConstant(LambdaLR):
    """Linear warmup, then a constant learning rate.

    Args:
        warmup_steps: Steps of linear warmup from 0. 0 for none.
    """

    def __init__(self, optimizer, warmup_steps: int = 0):
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, self._factor)

    def _factor(self, step: int) -> float:
        return (step + 1) / self.warmup_steps if step < self.warmup_steps else 1.0


__all__ = ["WarmupConstant", "WarmupCosine"]
