"""Post-training recipes built on TRL trainers: SFT, DPO, and GRPO.

`trainer_args` goes straight into the TRL config class (SFTConfig, DPOConfig, GRPOConfig), so every field
of that class is available. configs/_options/<recipe>.yaml lists them. The recipe owns output_dir, seed,
and report_to.
"""

import json
from pathlib import Path
from typing import Optional

from ..data.base import DataSpec
from ..models.base import ModelSpec
from ..models.peft import LoraSpec
from ..rewards import RewardFn
from ..utils.run_meta import start_run
from ..utils.tracking import Tracker
from .common import RunConfig, configure_torch

_RESERVED = {"output_dir", "seed", "report_to"}


def _latest_checkpoint(path: Path) -> Optional[str]:
    found = sorted(path.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    return str(found[-1]) if found else None


def _run_trl(recipe: str, trainer_name: str, config_name: str, model, data, trainer_args, peft, run, tracker, **trainer_kwargs):
    import trl
    from accelerate import PartialState
    from transformers import set_seed

    clash = _RESERVED & set(trainer_args or {})
    if clash:
        raise ValueError(f"trainer_args may not set {sorted(clash)}; the recipe sets them from `run` and `tracker`.")
    configure_torch()
    run_dir = run.run_dir()
    start_run(run_dir, experiment=run.experiment, run_name=f"{run.name}/seed{run.seed}", seed=run.seed, resume=run.resume, tracker=tracker, extra_tags={"trainer": trainer_name})
    args = getattr(trl, config_name)(output_dir=str(run_dir / "checkpoints"), seed=run.seed, report_to=tracker.hf_report_to, **(trainer_args or {}))
    if PartialState().is_main_process:
        (run_dir / "trainer_args.json").write_text(args.to_json_string(), encoding="utf-8")
        tracker.log_artifact(run_dir / "trainer_args.json")

    set_seed(run.seed)
    net = model.build()
    processor = model.processor()
    trainer = getattr(trl, trainer_name)(
        model=net,
        args=args,
        train_dataset=data.dataset("train"),
        eval_dataset=data.dataset("val"),
        processing_class=processor,
        peft_config=peft.build() if peft else None,
        **trainer_kwargs,
    )
    resume_from = _latest_checkpoint(run_dir / "checkpoints") if run.resume else None
    trainer.train(resume_from_checkpoint=resume_from)
    trainer.save_model(str(run_dir / "final"))
    if PartialState().is_main_process:
        if processor is not None:
            processor.save_pretrained(run_dir / "final")
        efficiency = {k: v for k, v in trainer.state.log_history[-1].items() if k.startswith("train_")} if trainer.state.log_history else {}
        efficiency["params_total"] = sum(p.numel() for p in trainer.model.parameters())
        efficiency["params_trainable"] = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
        efficiency["world_size"] = PartialState().num_processes
        (run_dir / "efficiency.json").write_text(json.dumps(efficiency, indent=2), encoding="utf-8")
        tracker.log_artifact(run_dir / "efficiency.json")
    tracker.end()


def sft(model: ModelSpec, data: DataSpec, tracker: Tracker, trainer_args: Optional[dict] = None, peft: Optional[LoraSpec] = None, run: RunConfig = RunConfig()) -> None:
    """Supervised fine-tuning with trl.SFTTrainer.

    Args:
        model: Model to fine-tune, usually HFPretrained.
        data: Dataset with text, prompt and completion, or messages columns.
        tracker: Experiment tracker.
        trainer_args: Fields of trl.SFTConfig.
        peft: LoRA settings. Empty trains all weights.
        run: Run identity and output directory.
    """
    _run_trl("sft", "SFTTrainer", "SFTConfig", model, data, trainer_args, peft, run, tracker)


sft.trainer_config = "SFTConfig"


def dpo(model: ModelSpec, data: DataSpec, tracker: Tracker, trainer_args: Optional[dict] = None, peft: Optional[LoraSpec] = None, run: RunConfig = RunConfig()) -> None:
    """Direct preference optimization (Rafailov et al., 2023) with trl.DPOTrainer.

    The reference model is a frozen copy of the starting model, or the base weights when `peft` is set.

    Args:
        model: Model to align, usually the SFT result loaded with HFPretrained.
        data: Dataset with prompt, chosen, and rejected columns.
        tracker: Experiment tracker.
        trainer_args: Fields of trl.DPOConfig, such as beta and loss_type.
        peft: LoRA settings. Empty trains all weights.
        run: Run identity and output directory.
    """
    _run_trl("dpo", "DPOTrainer", "DPOConfig", model, data, trainer_args, peft, run, tracker)


dpo.trainer_config = "DPOConfig"


class _RolloutLog:
    """Wraps reward functions so the main process logs prompts, completions, and rewards as a table."""

    def __init__(self, tracker: Tracker, names: list, every: int, rows: int):
        self.tracker, self.names, self.every, self.rows = tracker, names, every, rows
        self.calls, self.columns = 0, {}

    def wrap(self, index: int, fn):
        def wrapped(prompts, completions, **columns):
            scores = fn(prompts, completions, **columns)
            if index == 0:
                self.calls += 1
                self.columns = {"prompt": [str(p) for p in prompts[: self.rows]], "completion": [str(c) for c in completions[: self.rows]]}
            if self.every and self.calls % self.every == 0:
                self.columns[self.names[index]] = [float(s) if s is not None else None for s in scores[: self.rows]]
                if index == len(self.names) - 1:
                    self.tracker.log_table("rollouts", self.columns, self.calls)
            return scores

        wrapped.__name__ = self.names[index]
        return wrapped


def grpo(
    model: ModelSpec,
    data: DataSpec,
    rewards: list[RewardFn],
    tracker: Tracker,
    trainer_args: Optional[dict] = None,
    peft: Optional[LoraSpec] = None,
    log_rollouts_every: int = 10,
    log_rollouts_rows: int = 8,
    run: RunConfig = RunConfig(),
) -> None:
    """Group relative policy optimization (Shao et al., 2024) with trl.GRPOTrainer.

    Generation uses transformers by default. Set use_vllm and vllm_mode in trainer_args to roll out with vLLM;
    the exact options depend on the installed TRL version, so check configs/_options/grpo.yaml.

    Args:
        model: Policy to train, usually HFPretrained.
        data: Dataset with a prompt column plus the columns the rewards read.
        rewards: Reward functions; TRL sums them with optional reward_weights from trainer_args.
        tracker: Experiment tracker.
        trainer_args: Fields of trl.GRPOConfig, such as num_generations, beta, and max_completion_length.
        peft: LoRA settings. Empty trains all weights.
        log_rollouts_every: Reward calls between logged rollout tables. 0 disables the table.
        log_rollouts_rows: Rows per logged table.
        run: Run identity and output directory.
    """
    names = [r.__name__ for r in rewards]
    log = _RolloutLog(tracker, names, log_rollouts_every, log_rollouts_rows)
    reward_funcs = [log.wrap(i, r) for i, r in enumerate(rewards)]
    _run_trl("grpo", "GRPOTrainer", "GRPOConfig", model, data, trainer_args, peft, run, tracker, reward_funcs=reward_funcs)


grpo.trainer_config = "GRPOConfig"
