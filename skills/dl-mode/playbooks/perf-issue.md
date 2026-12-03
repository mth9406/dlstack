### Perf issue

**You own the measurement story. Plan, review, verify the numbers.** Tie every fix to a measurement. Don't read source instead of measuring. For one slowdown or memory problem with a cause to find. Making a healthy run faster is Speed opt.

1. Capture a baseline from the run's own logs (`efficiency.json`, step time, throughput in MLflow) and a short `torch.profiler` capture of the slow steps. Vet the baseline, and each later number, with the **benchmark-checklist** skill.
2. Read the trace per `playbooks/trace-forensics.md` to ground hypotheses. Don't claim a ceiling without running it first.
   Try the performance mantras in order, cheapest first:
   1. Don't do it. Stop work whose result nothing uses rather than cheapening it.
   2. Do it, but don't do it again.
   3. Do it less.
   4. Do it later.
   5. Do it when they're not looking.
   6. Do it concurrently.
   7. Do it cheaper.

   When an earlier mantra meets the target, stop.
3. Plan the fix from the trace. If it crosses a function boundary, `architect` first. Delegate implementation to a subagent using your configured perf-issue model (default `claude-opus-5-5-xhigh-fast`). Review the diff. Ask to run the post-fix capture.
   Apply the **sequence-verifiable-units** principle skill, verifying each attempt before trying the next.
4. Compare the two captures and confirm the first K steps' losses match the baseline within the tolerance you set beforehand. "Inconclusive" or a different config is not a pass. Flag it.
5. Cite the measurement in the commit message.

For sustained improvement against a metric rather than a one-off fix, use the Hillclimb playbook (`playbooks/hillclimb.md`).

**Reply:** baseline number, post-fix number, delta, loss-equivalence check, artifact paths.
