### Hillclimb

**You own the metric and the experiment's integrity. Supervise and review. Delegate the attempts.** For sustained, iterative improvement of one measurable thing against a target: a val metric, throughput, memory. A one-off fix is Bug fix or Perf issue. This is the loop.

Core discipline: one change, one measurement, keep or revert. Never stack untested changes, and never claim a win from code inspection (the **prove-it-works** principle skill).

**The test split never enters the loop.** Every quality metric here is measured on val. Choosing among attempts by test numbers leaks the test set and voids the final evaluation. Model eval runs the test split once, after the climb ends.

1. Ground the workload before choosing the metric. Fix the model, data, steps, and hardware that reproduce the problem at the smallest scale that still shows it. Then fix one metric (registered, on val, or a throughput measure), the direction that counts as better, and a checkable stop predicate that pairs a target with a floor on attempts, so a lucky early win can't end the run ("val bits-per-byte at least 0.02 below baseline and at least 8 attempts"). Agree the GPU budget for the whole climb with the owner up front, so each attempt inside it doesn't need its own approval.
2. Build the measurement harness, prove its sensitivity, then freeze it (the **build-the-lever** principle skill). It is one command that runs the fixed config and prints the metric. For a quality metric, run the baseline over at least three seeds and record the seed-to-seed spread. A gain smaller than that spread is noise. For throughput, take the median over steps after warmup. Vet the harness with the **benchmark-checklist** skill before you freeze it. Record the baseline and a green run of the regression gate (the tests that must keep passing) before any change.
3. Open the decision log via the **show-me-your-work** skill. A `decision.tsv`, one row per attempt: id, hypothesis, change, before, after, delta, seeds, run directories, tests, verdict (kept or reverted), note. Read it before each attempt. Keep it out of the tree (gitignored).
4. Ground each hypothesis in a named mechanism ("warmup is too short, so the grad norm spikes at step 200"), not "try a different learning rate". For a speed metric, order hypotheses by `playbooks/speed-opt.md`.
5. Loop, one hypothesis per iteration:
   - Hand the change to a subagent using your configured hillclimb model (default `claude-opus-5-5-xhigh-fast`) with a tight scope. A new option or module follows `playbooks/implement.md`, so the change is a config switch that defaults to the baseline (rule 13), not an edit to shared code. Review the diff rather than typing it (the **guard-the-context-window** principle skill).
   - Measure with the frozen harness, on the same seeds as the baseline, and run the regression gate.
   - Accept only when the metric moves past the noise and the gate stays green. Otherwise revert the change in full. A tweak that "might help" is not kept.
   - Log the row either way, kept or reverted. Batch accepted changes into one commit request to the owner, staging only the files you changed (`git add <files>`, never `-A`).
   Each iteration ends in a check before the next begins (the **sequence-verifiable-units** principle skill). If the run is unattended, borrow only the wake mechanism from `playbooks/autonomous-run.md`, not its stop rule.
6. Push past the first plateau. On a stall, several rejects in a row, pivot category, combine near-misses, re-read the source, or try something more radical before concluding the hill is climbed. Correctness and simplicity outrank the number. Revert a win that breaks behavior, and keep a simplification that holds the number (the **laziness-protocol** principle skill).
7. Stop when the predicate is met, when the agreed budget is spent, or when the remaining ideas are marginal and not worth their cost. Don't relax the predicate to meet it. If you are stuck, surface it instead of spinning.
8. Hand the final configuration to **Model eval**.

**Reply:** the metric and target, baseline to final with the delta and the seed spread, attempts run (kept vs reverted), each accepted change on one line, the `decision.tsv` path, GPU hours used, and the best idea you would try next.
