"""Optimizers written for this project. Each takes the parameter groups as its first argument.

torch.optim classes (AdamW, SGD) need no code here; name them in the config:
  optimizer:
    class_path: torch.optim.AdamW
    init_args: {lr: 3.0e-4, betas: [0.9, 0.95], weight_decay: 0.1, fused: true}
Put a new optimizer in its own file in this package and export it here.
"""

__all__ = []
