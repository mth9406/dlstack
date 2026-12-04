### Prototype

**You own the design decision, not the code. The prototype is a throwaway instrument. The real build follows Implement.**

The one playbook where the Laziness Protocol's "smallest change" and the verification bar invert. Speed over polish, code quality does not matter, no planning. The rigor is in picking the right design cheaply. Propose variations the owner didn't ask for, throw an approach away and try another.

1. Scope the decision the prototype exists to make: which block, which loss, which schedule, which data mix, or which implementation is faster. No decision means no prototype. Route to Implement.
2. Gather prior art when the design space is open. Summarize what published work tried and how it compared, and let the owner pick directions before building. Skip when the direction is set.
3. Build throwaway on its own branch `ablation/<name>`, in a separate `git worktree` folder, never on main (rule 13). Keep it the smallest script that answers the question: tiny width and depth, synthetic or small local data, a few hundred steps on one GPU. No tests, no abstractions.
4. When comparing alternatives, make each one a config switch over the same script, generated from one base config per rule 13, with data, steps, optimizer, and seeds held equal. This is the **exhaust-the-design-space** principle skill made cheap.
5. Ask to run all variants as one batch, with the total GPU time. Observe the thing you are deciding: loss curves, gradient norms, throughput, memory, or samples. Run at least two seeds when the gap is small, because one seed can't separate a small gap from noise.
6. Present alternatives, tradeoffs, and a recommendation. The output is the decision plus the throwaway artifact, not shippable code. Hand the chosen direction to **Implement** (or `architect` for the shape) for the real build.

**Reply:** the variants explored, the evidence (curves, numbers, run directories), tradeoffs, your recommendation, and the branch and worktree path. Ask to push the `ablation/<name>` tag before the branch is deleted. Say plainly that the prototype is throwaway and that tiny-scale results may not hold at full scale.
