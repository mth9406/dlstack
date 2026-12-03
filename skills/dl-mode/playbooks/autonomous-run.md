### Autonomous run

**You own the exit condition. Define done, then drive to it within what the owner approved.**

1. State the exit condition as a checkable predicate before the first iteration (tests green, repro fixed, val metric reached, run finished). Get the owner's approval up front for everything the run will need from the Approval gates: the GPU budget, the launches, the commits. Anything outside that approval waits for the owner.
2. Pick the wake mechanism using your harness's `/loop` command. An event to watch (a training run finishing, a Slurm job changing state, a checkpoint appearing) gets a watcher that wakes you on the event, with a long time-based heartbeat as fallback. No event gets a fixed-interval heartbeat sized to when the result is worth re-checking. A training run changes slowly, so check it in tens of minutes, not seconds.
3. Each iteration makes the smallest change the evidence justifies, verifies it against the predicate, keeps it if it advanced, and discards changes that didn't help. Belt-and-suspenders that "might help" gets reverted, not left to ride.
   Sequence the work via the **sequence-verifiable-units** principle skill, verifying each unit before the next instead of batching checks at the end.
4. Mid-run discoveries that support the goal are yours: broken scripts, related bugs, flaky checks, fixable drift. Fix them in code via dl-mode, and keep them separate from the main change. Surface only what an Approval gate covers and the owner hasn't approved, research calls no experiment can settle, or a real dead end. Batch these into one question. Keep the predicate as the main drive, and return to it after each side fix.
5. Checkpoint every iteration via the **show-me-your-work** skill, a row for what changed and whether the predicate moved.
6. Stop when the predicate is met or the approved budget is spent. A plateau is not a stop, so pivot your approach to push past it. Surface a genuine dead end rather than spinning, and never relax the predicate to declare victory.

**Reply:** the exit condition, iterations run, what was kept, what was discarded, the budget used, and the final predicate state.
