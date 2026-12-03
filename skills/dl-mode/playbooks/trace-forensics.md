### Trace forensics

**You own the diagnosis from the artifact.**

The capture already exists: a `torch.profiler` trace (Chrome trace `.json` or `.json.gz`, or TensorBoard plugin output), an Nsight Systems report, a CUDA memory snapshot (`torch.cuda.memory._dump_snapshot` pickle), an NCCL debug log, or a run's logged metrics. Read it as a fixed dataset. Don't re-run the job.

1. Identify the format and load it with the right tool. Parse large artifacts in a subagent (the **principle-guard-the-context-window** skill) and keep the reduced finding in the main thread.
2. Transform the raw artifact into a form you can query. Load trace events into sqlite or a dataframe, one row per kernel, op, or memory event, with stream, rank, start, and duration. Reach the queryable shape before you read.
3. Narrow to the cause.
   - Slow steps: split each step into compute, communication (NCCL kernels), data loading (gaps before the first kernel), and host overhead (gaps between kernels). Rank the ops by total GPU time and walk up to the module that issued them.
   - Out of memory: from the snapshot, find the peak, the allocations alive at it, and their stacks. Separate weights, gradients, optimizer state, and activations.
   - Hang or straggler: compare ranks. Find the rank that reaches a collective last, or the collective whose order differs between ranks.
   - Loss spike or NaN: find the first step where grad norm, loss scale, or a layer's activation statistics leave their range.
4. Attribute to source. Map the hot op or allocation to file, module, and line through the trace's stack or `record_function` labels. An op with no source mapping is not yet a diagnosis. Say plainly when the artifact doesn't carry stacks.
5. If you have a paired capture, diff the before and after artifacts to confirm. Otherwise, mark the finding as the strongest hypothesis the artifact supports, not a confirmed cause.
6. Hand back a cited diagnosis, no fix unless asked. Route to Bug fix, Perf issue, or Speed opt once the cause is known.

**Reply:** the artifact and format, the reduced finding, the source location, the artifact paths, and whether a paired capture confirmed it.
