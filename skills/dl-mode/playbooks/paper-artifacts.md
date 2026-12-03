### Paper artifacts

**You own the link from every number in the paper back to a run.** For experiment settings, result tables, figures, and citations.

1. Experiment setting. Run `make -f env/Makefile setting RUN=<run dir>` for each reported configuration. It writes `paper/generated/setting_<experiment>_<name>.{md,tex}` at paper level. Edit the wording, never the values. A wrong value means the config was wrong. Fix the config and rerun, or report what actually ran.
2. Result tables. Run `make -f env/Makefile table` with one `--group` per method. It reports mean ± sample std with N, adds the efficiency columns, and refuses nonstandard results unless told to allow them.
3. Citations. Every dataset, baseline, and metric source has exactly one entry in `references.bib`. Draft a missing one with author, title, venue, year, and DOI or arXiv id, under a `% TODO: verify` line, and list it for the owner. Never remove a `% TODO: verify` line yourself. Run `make -f env/Makefile bibcheck`.
4. Figures come from a script under `tools/` that reads run directories or MLflow (the **build-the-lever** principle skill). The figure source names the script.
5. Text. Apply **technical-writing**. Bring numbers into LaTeX with `\input` from `paper/generated/`, never by retyping them.
6. Before submission, find every number in the paper that no generated file holds, and check that `runs/test_log.tsv` shows one final test evaluation per reported model.

**Reply:** the generated files, the bib entries waiting for verification, and any number that doesn't trace to a run.
