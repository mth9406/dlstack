---
name: hf-training-best-practices
description: Rules for writing and reviewing training and evaluation code on Hugging Face Transformers, diffusers, TRL, and PEFT with Accelerate and MLflow. Apply when writing a training loop, a TRL recipe, a diffusion objective, LoRA setup, checkpointing, distributed config, or speed work.
disable-model-invocation: true
---

# HF training best practices

Applies to any project on this stack. API details change between releases. When a rule names an argument, check it against the installed version (`python -c "import trl; help(trl.GRPOConfig)"`) before you write it into a config.

## Accelerate loop

- Pass `model`, `optimizer`, and every `DataLoader` through one `accelerator.prepare` call. Build the optimizer from the unwrapped model's parameter groups before `prepare`. Drop empty groups. LoRA trains only matrices, so a no-decay group of 1-D parameters can be empty, and DeepSpeed then removes it after the scheduler has counted it, which fails the first scheduler step.
- Wrap each micro-batch in `with accelerator.accumulate(model):`. Call `optimizer.step()` and `zero_grad()` on every micro-batch, because the prepared optimizer skips the step until gradients sync. Clip only when `accelerator.sync_gradients` is true.
- A scheduler passed to `prepare` advances once per process on each call unless `split_batches` is set, so a schedule sized in optimizer steps ends world-size times too early. Keep the scheduler out of `prepare`, register it for checkpointing, and step it once per optimizer step. Size `warmup_steps` and `total_steps` in optimizer steps.
- Global batch = `micro_batch_size × grad_accum_steps × num_processes`. When the GPU count changes, change `grad_accum_steps` so the global batch stays the same. Record the global batch in the experiment setting.
- Under DeepSpeed, the `gradient_accumulation_steps` and `gradient_clipping` in the DeepSpeed config must match the Accelerator's. Otherwise the two disagree on when to step.
- Never call `.item()`, `print(tensor)`, or branch on a tensor value inside the step. Each one forces a host-device sync. Accumulate on device and read values only at `log_every`.
- `accelerator.reduce` for scalar logs, and `accelerator.gather_for_metrics` for evaluation outputs, which drops the samples duplicated to pad the last batch.
- Run dataset preprocessing under `accelerator.main_process_first()`, so rank 0 builds the cache and the others read it.
- `set_seed(seed)` before building the model, so every rank starts from the same weights. Use `set_seed(seed, device_specific=True)` before the first step, so ranks drop out and sample noise differently. On resume, the restored RNG state replaces both.

## Checkpoints and resume

- `accelerator.save_state(dir)` saves model, optimizer, registered objects (scheduler, EMA), RNG state, and the gradient scaler. Save the step and micro-batch counters next to it, then use `accelerator.skip_first_batches` on resume so the data order continues instead of restarting.
- FSDP: save with `SHARDED_STATE_DICT` during training, which is fast and scales. Consolidate a full state dict only for the final weights.
- ZeRO-3: `zero3_save_16bit_model: true` lets the final save write a usable model.
- Write checkpoints to a filesystem every node can see. Keep the last K and delete older ones on the main process only.
- A resumed run must continue the loss curve. A jump at the resume step means some state was not restored.
- TRL: pass `resume_from_checkpoint` to `trainer.train`.

## Choosing DDP, ZeRO, or FSDP

Mixed-precision training with Adam needs about 16 bytes per parameter for weights, gradients, and optimizer state, plus activations. With N parameters on G GPUs:

| Strategy | Per-GPU state | Use when |
|---|---|---|
| DDP | 16N | it fits; fastest, simplest |
| ZeRO-2 | about 2N + 14N/G | weights fit but optimizer state doesn't |
| ZeRO-3 or FSDP full shard | about 16N/G | weights don't fit on one GPU |
| + activation checkpointing | activations shrink, about 30% more compute | sequence length or resolution limits batch |
| + CPU offload | lowest GPU memory, much slower | last resort |

Prefer FSDP for custom PyTorch models and wrap at the transformer block (`TRANSFORMER_BASED_WRAP`). For HF models, the model's `_no_split_modules` sets the wrapped blocks. Keep `fsdp_use_orig_params: true` when parameter groups differ, as in the weight-decay split. Start a new model on one GPU with DDP, and shard only once it doesn't fit.

## MLflow

- Log on the main process only. Never create a second run per rank.
- The tracking location comes from `MLFLOW_TRACKING_URI`. Never write a server address into code or config. MLflow 3 refuses the plain file store (`file:./mlruns`). For a local store use SQLite, such as `sqlite:///mlruns/mlflow.db`.
- Log the resolved config as flattened params (truncated values, in batches of at most 100) and as a `config.yaml` artifact. Write the MLflow run id into the run directory, and the run directory into an MLflow tag.
- Never log environment variables wholesale, tokens, or host names. Filter them by name before logging the environment.
- Images (diffusion sample grids) go through `log_image` with a step, and RL rollouts (prompt, completion, reward) through `log_table`, on a schedule, not every step.
- With TRL, start the MLflow run first and set `report_to`, so TRL's callback logs into that same run.

## TRL

- `SFTTrainer`, `DPOTrainer`, and `GRPOTrainer` take an `args` config (`SFTConfig`, `DPOConfig`, `GRPOConfig`), a dataset, a `processing_class` (tokenizer or processor), and an optional `peft_config`.
- SFT: use the conversational or prompt-completion format, so loss covers completions only. `packing` removes padding waste. Check that the chat template matches the base model.
- DPO with LoRA and no `ref_model`: the reference is the base model with the adapter disabled, so no second copy sits in memory. Without LoRA, pass the frozen copy yourself (`ref_model=copy.deepcopy(model)`). Otherwise recent TRL rebuilds the reference from the model's name without its pinned revision, and fails outright for a model built from a config.
- GRPO: each reward function receives the prompts, the completions, and the remaining dataset columns as keyword arguments, and returns one float per completion. The constraint between batch size and the number of generations per prompt changed across releases, so check it in the installed version. Generation dominates the step time. Use vLLM for rollouts (colocated on one node, a separate server across nodes) once the plain path works. `beta` (the KL weight) defaults to 0 in recent TRL, so there is no reference model. With `beta > 0` and no LoRA, GRPOTrainer rebuilds the reference from the model's name, so put the pinned revision in `model_init_kwargs`.
- A field of a dict-typed config section overridden on the command line can arrive as a string (`'0.04'`), and TRL does not convert it. Check the saved trainer args for types.
- Read generated samples during every post-training run. A rising reward with degrading samples is reward hacking.

## PEFT

- `LoraConfig(r, lora_alpha, lora_dropout, target_modules, task_type)`. Name `target_modules` explicitly and record them in the setting. The defaults differ per architecture.
- After wrapping, check the trainable parameter count. A LoRA run that trains every weight has a wrong `target_modules`.
- Gradient checkpointing on a model whose embeddings are frozen needs `model.enable_input_require_grads()` for HF models. TRL does this itself.
- `merge_and_unload()` on a copy for the final merged weights. Keep the adapter too.
- `with peft_model.disable_adapter():` gives the base model's outputs, which gives the reference outputs for Diffusion-DPO.

## diffusers

- Reuse diffusers schedulers instead of rewriting noise math. Training uses `DDPMScheduler.add_noise`, and `get_velocity` for v-prediction. Sampling swaps in another scheduler with `SomeScheduler.from_config(train_scheduler.config)`.
- Flow matching on the linear path: x_t = (1 − t)·x0 + t·ε with the velocity target ε − x0, sampled by integrating from t = 1 to 0. Keep the time convention identical in training and sampling. A flipped sign trains fine and samples noise.
- Load pipelines and models with a pinned `revision`. Disable the progress bar in evaluation loops.
- Keep an EMA of the weights for diffusion and evaluate the EMA. Under FSDP or ZeRO-3 the EMA needs a sharded design. A simple EMA that reads full parameters is DDP-only.
- FID: fixed sample count (50k for the paper number), a fixed reference statistic, and the same resolution and preprocessing for every model. Smaller counts are for monitoring and are tagged nonstandard.

## Speed checklist

Measure first. Each item needs a before-and-after number and a loss-equivalence check (see `playbooks/speed-opt.md` in dl-mode).

- bf16 autocast on Ampere or newer. TF32 matmuls (`torch.backends.cuda.matmul.allow_tf32 = True`).
- `attn_implementation="sdpa"`, or `"flash_attention_2"` when the `flash-attn` package is installed (an Approval gate).
- `torch.optim.AdamW(..., fused=True)`.
- Sequence packing instead of padding. Bucket by length when packing is impossible.
- `DataLoader(num_workers>0, pin_memory=True, persistent_workers=True)`. A GPU idle between steps means the loader is the bottleneck.
- Activation checkpointing only when memory limits the batch.
- `torch.compile` last. Count graph breaks, and exclude compile time from the measurement.
- `channels_last` for convolutional UNets.
- Evaluation: `torch.inference_mode()`, batched generation, KV cache, vLLM for large generative suites, cached reference statistics.
- MFU = achieved FLOPs/s ÷ (GPU count × peak FLOPs/s). Use the dense bf16 peak of the actual GPU. As a rule of thumb, below 30% on a large dense model usually means a bottleneck worth finding.
