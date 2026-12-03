### Speed opt

**You own the throughput number and the proof that training didn't change.** For making a training or evaluation run faster. A one-off slowdown with a single cause is Perf issue. Sustained climbing against a target is Hillclimb.

1. Fix the baseline: one config, one seed, one hardware setup. Measure tokens/s, images/s, or rollout tokens/s, plus MFU, peak memory, and step time. Use the median over steps after warmup, excluding compilation. Vet the setup with the **benchmark-checklist** skill.
2. Profile before you guess. Capture a few steps with `torch.profiler` and read the trace per `playbooks/trace-forensics.md`. Look for idle GPU time between steps (the data loader), host-device syncs (`.item()`, printing tensors, Python-side branching on tensor values), and communication that doesn't overlap compute.
3. Try fixes cheapest first, per the mantras in `playbooks/perf-issue.md`:
   - Don't do it: per-step syncs, per-step logging of tensors, evaluation nobody reads.
   - Do it less: `log_every`, `eval_every`, `eval_batches`, preview frequency.
   - Do it cheaper: bf16 autocast, TF32 matmuls, SDPA or FlashAttention via `attn_implementation`, fused AdamW, sequence packing instead of padding.
   - Do it concurrently: `num_workers`, pinned memory, prefetching, and FSDP or ZeRO prefetch and bucket sizes so communication overlaps compute.
   - Trade memory for batch: activation checkpointing and sharding free memory, then raise the micro batch and lower accumulation.
   - `torch.compile` last. Count graph breaks, and leave its compile time out of the measurement.
4. One change per measurement. Before each change, set the loss tolerance it must hold. Exact for a pure speedup, a stated bound for a numerics change such as bf16 or a fused kernel. Compare the first K steps' losses against the baseline with the same seed. A change that alters the math, such as precision, batch size, or packing, goes into the experiment setting and needs the owner's agreement.
5. For evaluation: batch the generation, use the KV cache, use vLLM for generation-heavy suites, cache FID reference statistics, and run under `torch.inference_mode()`.
6. Log every attempt, kept or reverted, with the **show-me-your-work** skill.

**Reply:** baseline to final throughput and MFU, each kept change with its delta, the loss-equivalence evidence, and the profiler trace paths.
