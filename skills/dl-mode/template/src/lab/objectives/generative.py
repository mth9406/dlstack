"""Diffusion and flow-matching objectives, each with the sampler that matches its training target.

Models are called as model(x_t, t_model, labels) and may return a tensor or an object with `.sample`.
Batches hold `pixel_values` in [-1, 1] and, for class-conditional models, `labels`.
"""

from typing import Literal, Optional

import torch
import torch.nn.functional as F

from .base import Objective, model_output


class DenoisingObjective(Objective):
    """Shared shape of diffusion and flow objectives: corrupt x0 at time t, regress a target."""

    def sample_t(self, n: int, device) -> torch.Tensor:
        raise NotImplementedError

    def corrupt(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> tuple:
        """Returns (x_t, target)."""
        raise NotImplementedError

    def model_time(self, t: torch.Tensor) -> torch.Tensor:
        return t

    def predict(self, model, x_t, t, labels=None) -> torch.Tensor:
        return model_output(model(x_t, self.model_time(t), labels))

    def per_sample_loss(self, model, x0, labels=None, noise=None, t=None) -> torch.Tensor:
        noise = torch.randn_like(x0) if noise is None else noise
        t = self.sample_t(x0.shape[0], x0.device) if t is None else t
        x_t, target = self.corrupt(x0, noise, t)
        pred = self.predict(model, x_t, t, labels)
        return (pred.float() - target.float()).pow(2).mean(dim=tuple(range(1, pred.ndim)))

    def __call__(self, model, batch):
        loss = self.per_sample_loss(model, batch["pixel_values"], batch.get("labels")).mean()
        return loss, {"loss": loss.detach()}

    @torch.no_grad()
    def sample(self, model, shape, steps: int, labels=None, generator: Optional[torch.Generator] = None, device="cpu") -> torch.Tensor:
        raise NotImplementedError


class FlowMatching(DenoisingObjective):
    """Flow matching on the linear path x_t = (1 - t) x0 + t noise with velocity target noise - x0
    (Lipman et al., 2023; Liu et al., 2023). t = 0 is data, t = 1 is noise. Sampling integrates the ODE with Euler steps.

    Args:
        t_sampling: uniform, or logit_normal as in Esser et al. (2024).
        logit_mean: Mean of the logit-normal distribution.
        logit_std: Standard deviation of the logit-normal distribution.
        time_scale: Multiplier on t before it reaches the network, so timestep embeddings see the usual 0 to 1000 range.
    """

    def __init__(self, t_sampling: Literal["uniform", "logit_normal"] = "uniform", logit_mean: float = 0.0, logit_std: float = 1.0, time_scale: float = 1000.0):
        self.t_sampling, self.logit_mean, self.logit_std, self.time_scale = t_sampling, logit_mean, logit_std, time_scale

    def sample_t(self, n, device):
        if self.t_sampling == "logit_normal":
            return torch.sigmoid(torch.randn(n, device=device) * self.logit_std + self.logit_mean)
        return torch.rand(n, device=device)

    def corrupt(self, x0, noise, t):
        tt = t.view(-1, *([1] * (x0.ndim - 1)))
        return (1 - tt) * x0 + tt * noise, noise - x0

    def model_time(self, t):
        return t * self.time_scale

    @torch.no_grad()
    def sample(self, model, shape, steps, labels=None, generator=None, device="cpu"):
        x = torch.randn(shape, generator=generator, device=device)
        times = torch.linspace(1.0, 0.0, steps + 1, device=device)
        for i in range(steps):
            t = times[i].expand(shape[0])
            x = x + (times[i + 1] - times[i]) * self.predict(model, x, t, labels).float()
        return x


class DDPM(DenoisingObjective):
    """Denoising diffusion (Ho et al., 2020) using the diffusers DDPMScheduler for the noise schedule.
    Sampling uses DDIM (Song et al., 2021) built from the same schedule.

    Args:
        num_train_timesteps: Number of discrete diffusion steps.
        beta_schedule: linear, scaled_linear, or squaredcos_cap_v2.
        prediction_type: epsilon or v_prediction (Salimans and Ho, 2022).
    """

    def __init__(self, num_train_timesteps: int = 1000, beta_schedule: str = "linear", prediction_type: Literal["epsilon", "v_prediction"] = "epsilon"):
        from diffusers import DDPMScheduler

        self.scheduler = DDPMScheduler(num_train_timesteps=num_train_timesteps, beta_schedule=beta_schedule, prediction_type=prediction_type)
        self.prediction_type = prediction_type

    def sample_t(self, n, device):
        return torch.randint(0, self.scheduler.config.num_train_timesteps, (n,), device=device)

    def corrupt(self, x0, noise, t):
        x_t = self.scheduler.add_noise(x0, noise, t)
        target = noise if self.prediction_type == "epsilon" else self.scheduler.get_velocity(x0, noise, t)
        return x_t, target

    @torch.no_grad()
    def sample(self, model, shape, steps, labels=None, generator=None, device="cpu"):
        from diffusers import DDIMScheduler

        ddim = DDIMScheduler.from_config(self.scheduler.config)
        ddim.set_timesteps(steps, device=device)
        x = torch.randn(shape, generator=generator, device=device)
        for t in ddim.timesteps:
            out = self.predict(model, x, t.expand(shape[0]).to(device), labels).float()
            x = ddim.step(out, t, x).prev_sample
        return x


class DiffusionDPO(Objective):
    """Diffusion-DPO (Wallace et al., 2024) on preference pairs, built on any DenoisingObjective.

    The reference model is the same network with its LoRA adapter disabled, so the model must be a PEFT model.
    Batches hold `pixel_values_w` (preferred), `pixel_values_l` (rejected), and optionally `labels`.

    Args:
        base: Objective that defines the noise path and regression target.
        beta: Strength of the KL regularization toward the reference model.
    """

    def __init__(self, base: DenoisingObjective, beta: float):
        self.base, self.beta = base, beta

    @staticmethod
    def _peft_model(model):
        inner = getattr(model, "module", model)
        if not hasattr(inner, "disable_adapter"):
            raise TypeError("DiffusionDPO needs a PEFT model; set `lora` in the diffusion_ft config.")
        return inner

    def __call__(self, model, batch):
        x_w, x_l, labels = batch["pixel_values_w"], batch["pixel_values_l"], batch.get("labels")
        noise = torch.randn_like(x_w)
        t = self.base.sample_t(x_w.shape[0], x_w.device)
        noise, t, x = torch.cat([noise, noise]), torch.cat([t, t]), torch.cat([x_w, x_l])
        labels = None if labels is None else torch.cat([labels, labels])
        model_w, model_l = self.base.per_sample_loss(model, x, labels, noise, t).chunk(2)
        peft_model = self._peft_model(model)
        with torch.no_grad(), peft_model.disable_adapter():
            ref_w, ref_l = self.base.per_sample_loss(peft_model, x, labels, noise, t).chunk(2)
        inside = -0.5 * self.beta * ((model_w - model_l) - (ref_w - ref_l))
        loss = -F.logsigmoid(inside).mean()
        return loss, {"loss": loss.detach(), "implicit_acc": (inside > 0).float().mean().detach()}

    def sample(self, model, shape, steps, labels=None, generator=None, device="cpu"):
        return self.base.sample(model, shape, steps, labels, generator, device)
