### Paper artifacts

**You own the link from every number in the paper back to a run.** For experiment settings, result tables, figures, and citations.

1. Experiment setting. Generate it from each reported run's saved config with a script, at paper level. Edit the wording, never the values. A wrong value means the config was wrong. Fix the config and rerun, or report what actually ran.
2. Result tables. Generate them from the run directories with a script. They report mean ± sample std with N and the efficiency columns, and keep nonstandard results out unless marked.
3. Citations. Every dataset, baseline, and metric source has exactly one entry in the bibliography. Draft a missing one with author, title, venue, year, and DOI or arXiv id, under a `% TODO: verify` line, and list it for the owner. Never remove a `% TODO: verify` line yourself. Check for duplicates by key, DOI, arXiv id, and title.
4. Figures come from a script that reads run directories or MLflow (the **build-the-lever** principle skill). The figure source names the script.
5. Text. Apply **technical-writing**. Bring numbers into LaTeX with `\input` from generated files, never by retyping them.
6. Before submission, find every number in the paper that no generated file holds, and check that the test log shows one final test evaluation per reported model.

**Reply:** the generated files, the bib entries waiting for verification, and any number that doesn't trace to a run.
