# Project rules

Research code for LLM/VLM and diffusion/flow-matching pre-training and post-training. Hugging Face (Transformers,
diffusers, TRL, PEFT) on Accelerate, configured with jsonargparse `class_path` YAML, tracked in MLflow.

| Rule | Enforced by |
|---|---|
| Report only registered metrics; a new metric needs the owner's agreement first | `src/lab/eval/registry.py` rejects unknown names |
| Raw data never changes; processing writes to `data/processed` | `.claude/hooks/guard.py`; `data/MANIFEST.sha256` checked at every run start |
| Hub models and datasets are pinned to a commit | `require_pinned` in `src/lab/models/base.py` |
| Datasets and baselines are cited once in `references.bib`; drafted entries carry `% TODO: verify` | `tools/bib_check.py` (pre-commit) |
| Experiment settings come from saved configs, not hand-written | `tools/make_setting.py` |
| One file per model, objective, optimizer, scheduler, dataset, reward, eval suite; configs pick them by `class_path` | package layout under `src/lab/` |
| Every run directory holds its config, launch, git, environment, and data provenance | `src/lab/utils/run_meta.py` |
| `configs/_options/` matches the code | `tools/gen_config_options.py --check` (pre-commit) |
| Tuning and model selection use val; the test split is read once, after the owner approves | `DataSpec.dataset("test")` lock, `--confirm_final_test`, guard hook prompt, `runs/test_log.tsv` |
| Results over seeds are reported as mean ± sample std with N | `tools/make_table.py` |
| Data, runs, checkpoints, and tracker stores stay out of git | `.gitignore`, `tools/check_commit.py` (pre-commit) |

Ask the owner before: adding a metric, running the final test evaluation, touching `data/raw`, installing packages,
launching training, downloading models or data, committing or pushing.

Never write a server address, host name, IP, or credential into a config, script, or log. Read them from the
environment (`MLFLOW_TRACKING_URI`, `MASTER_ADDR`, `HF_TOKEN`).

Layout and commands: see README.md. Every option: `configs/_options/<recipe>.yaml`.
