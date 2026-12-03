### Pretrain

**You own the path from a smoke run to the full run, and every restart along it.** For LLM/VLM pre-training (`lm_pretrain`) and diffusion or flow-matching pre-training (`diffusion_pretrain`). Read the **hf-training-best-practices** skill first.

1. Fix the run spec: model config and parameter count, data (tokens or images), global batch (in tokens for an LM), sequence length or resolution, steps, schedule, precision, and hardware. Estimate the compute: 6·N·D FLOPs for a dense LM, three times `forward_flops` per sample otherwise, then GPU hours at a realistic MFU. The owner confirms the budget.
2. Prepare data without touching `data/raw`. Tokenize or resize into `data/processed` with a script under `tools/`, and pin the revision of any Hub dataset. A download is an Approval gate.
3. **Stage 0, tiny.** Run the recipe's tiny config on one GPU. The loss is finite and falls, a checkpoint saves, `--run.resume true` continues the same curve, and the run directory and MLflow run are complete.
4. **Stage 1, small.** First overfit one batch until the loss nears zero. A model that can't do that has a bug, and more data won't fix it. Then run a short job on the real data. Read the learning-rate curve, the grad norm, the loss scale, the throughput, and the MFU (the **explain-the-number** principle skill). If throughput is low, run `playbooks/speed-opt.md` now, before the expensive stages.
5. **Stage 2, one node.** Pick the accelerate config. Use DDP when the model, gradients, and optimizer state fit on one GPU, ZeRO-2 when only the optimizer state doesn't fit, and FSDP or ZeRO-3 when the weights don't. Recompute `grad_accum_steps` so the global batch stays fixed.
6. **Stage 3, several nodes.** Keep the same experiment config and switch to a `multi_node_*` accelerate config. Launch with `env/launch_multinode.sh` on every node or with `env/slurm/train.sbatch`. Addresses come from environment variables. Check that only one MLflow run exists and only rank 0 logs. Multi-node runs can't be tested on a single machine, so tell the owner what to check on the cluster.
7. While it runs, check it at the pace it changes. On a NaN or a loss spike, stop and diagnose per `playbooks/bug-fix.md`. Resume from the last good checkpoint and log the restart, the step, and the cause in the run notes. Never skip batches silently.
8. Evaluate on val only: loss, perplexity, or bits-per-byte for an LM, and a sample grid plus a small-sample FID tagged nonstandard for diffusion. Downstream benchmarks and the full 50k FID go through **Model eval**.

**Diffusion and flow matching.** `FlowMatching` uses the linear path and predicts velocity, with logit-normal or uniform time sampling. `DDPM` follows diffusers' scheduler with ε- or v-prediction. Set `train.ema_decay` to keep an EMA of the weights, and evaluate `final/ema.pt`. The template's EMA works under DDP only, not FSDP or DeepSpeed. The experiment setting records the path or schedule, the prediction target, the sampler, the NFE, and the CFG scale.

**Reply:** the run directory and MLflow run id for each stage, tokens or images seen, final val metrics, throughput and MFU, and every restart with its cause.
