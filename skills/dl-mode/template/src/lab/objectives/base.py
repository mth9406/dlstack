"""Training objectives. An objective turns (model, batch) into a scalar loss and logged values."""

import torch


class Objective:
    """Computes the training loss for one batch."""

    def __call__(self, model: torch.nn.Module, batch: dict) -> tuple:
        """Returns (loss, logs), where logs maps names to detached tensors."""
        raise NotImplementedError


def model_output(out):
    """Unwraps Hugging Face and diffusers output objects to the tensor the objective needs."""
    for attr in ("logits", "sample"):
        if hasattr(out, attr):
            return getattr(out, attr)
    return out
