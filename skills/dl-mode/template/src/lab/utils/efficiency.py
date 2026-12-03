"""Efficiency numbers reported next to quality metrics: parameters, FLOPs, throughput, MFU, latency."""

import statistics
import time
from typing import Callable, Optional

import torch


def count_parameters(model: torch.nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"params_total": total, "params_trainable": trainable}


def forward_flops(run_forward: Callable[[], object]) -> int:
    """FLOPs of one forward pass, counted by torch's FlopCounterMode (matmuls and convolutions)."""
    from torch.utils.flop_counter import FlopCounterMode

    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        run_forward()
    return int(counter.get_total_flops())


def lm_train_flops_per_token(n_params: int) -> float:
    """6N approximation of training FLOPs per token (Kaplan et al., 2020). Excludes attention."""
    return 6.0 * n_params


def synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class RateMeter:
    """Units per second over logging intervals. The first interval is warmup and is left out of the median."""

    def __init__(self):
        self.rates = []
        self._t = None
        self._units = 0

    def start(self) -> None:
        synchronize()
        self._t = time.perf_counter()
        self._units = 0

    def add(self, units: int) -> None:
        self._units += units

    def lap(self) -> Optional[float]:
        if self._t is None:
            self.start()
            return None
        synchronize()
        now = time.perf_counter()
        rate = self._units / max(now - self._t, 1e-9)
        self.rates.append(rate)
        self._t, self._units = now, 0
        return rate

    def steady_median(self) -> Optional[float]:
        steady = self.rates[1:] if len(self.rates) > 1 else self.rates
        return statistics.median(steady) if steady else None


def mfu(units_per_sec: float, flops_per_unit: float, peak_tflops_per_gpu: Optional[float], world_size: int) -> Optional[float]:
    """Model FLOPs utilization (Chowdhery et al., 2022). Needs the GPU's peak dense TFLOPs for the precision used."""
    if not peak_tflops_per_gpu:
        return None
    return units_per_sec * flops_per_unit / (peak_tflops_per_gpu * 1e12 * world_size)


def median_latency_ms(run: Callable[[], object], warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        run()
    times = []
    for _ in range(iters):
        synchronize()
        t = time.perf_counter()
        run()
        synchronize()
        times.append((time.perf_counter() - t) * 1000)
    return statistics.median(times)
