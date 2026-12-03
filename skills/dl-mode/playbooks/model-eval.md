### Model eval

**You own the comparability of every number.** For evaluating checkpoints, comparing against baselines, and the final test evaluation.

1. List the metrics the claim needs. Each one must be on the project's metric list, with its reference implementation and protocol. For a missing one, bring the owner the metric, its reference implementation, its protocol, and the papers that report it, then wait at the Approval gate.
2. Fix the protocol before any numbers exist: n-shot, prompt template, decoding settings, sample count, FID reference statistics, resolution, and seeds. Use the same protocol for every model in the comparison. Either evaluate a baseline yourself under that protocol, or cite its paper's number only when the protocols match. Anything else is tagged nonstandard.
3. Develop and select on val with the project's evaluation entry point. Write the checkpoint-selection rule down before the test split opens.
4. Seeds: N training seeds, and for generative metrics repeated sampling seeds too. Report mean ± sample std with N.
5. The final test evaluation runs once per model, after selection is frozen. Ask the owner, then run it and append a row to a test log (model, checkpoint, date, command) so each test evaluation is on record. Evaluating test again after changing the model leaks the test set. If that happens, say so in the reply and in the paper notes.
6. Collect efficiency from each run's records: parameters, training FLOPs, throughput, and latency or NFE.
7. Build the table with a script that reads the run directories, never by hand. Keep nonstandard results out of it, or mark them.
8. Explain each number (the **explain-the-number** principle skill). When a baseline you ran lands far from its paper's number, the protocol differs. Find where before you report either number.

**Reply:** the table, the protocol, N, the run directories, the test-log rows, and any nonstandard flags.
