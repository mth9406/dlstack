# Research project

Training and evaluation code for LLM/VLM and diffusion/flow-matching models. Rules and what enforces them: [CLAUDE.md](CLAUDE.md).

## Start

```bash
make -f env/Makefile setup          # git hooks, folders, data/MANIFEST.sha256 for whatever is in data/raw
make -f env/Makefile build shell    # Docker image with GPUs; the project is mounted at /workspace
make -f env/Makefile config-options # writes configs/_options/<recipe>.yaml from the code
```

Outside Docker, install `env/requirements.in` (and `env/requirements-eval.in` for evaluation) on top of PyTorch.

## Layout

```
main.py                     python main.py <recipe> --config <yaml> [--section.key value]
configs/_options/           every option of each recipe, generated; copy from here
configs/<recipe>/           experiment configs (tiny.yaml is the smoke test)
src/lab/models/             model specs (how to load) and architectures (one file each)
src/lab/objectives/         training losses: next-token, flow matching, DDPM, Diffusion-DPO
src/lab/optimizers/  schedulers/   project-specific ones; torch classes work through class_path
src/lab/data/               datasets per split; test is locked until the final evaluation
src/lab/rewards/            reward functions for GRPO
src/lab/recipes/            lm_pretrain, diffusion_pretrain, sft, dpo, grpo, diffusion_ft, evaluate
src/lab/eval/               metric registry and evaluation suites
src/lab/utils/              run metadata, tracking, raw-data manifest, efficiency
tools/                      manifest, tokenize, bib check, experiment setting, result tables
env/                        Dockerfile, Makefile, requirements, accelerate configs, multi-node launchers
data/raw  data/processed    gitignored; raw is read-only
runs/<experiment>/<name>/seed<k>/   config, metadata, checkpoints, final weights, eval/<split>-<time>/
paper/generated/            tables and settings written by tools/
```

## Train

```bash
make -f env/Makefile train RECIPE=lm_pretrain CONFIG=configs/lm_pretrain/tiny.yaml            # smoke test
make -f env/Makefile train RECIPE=sft CONFIG=configs/sft/x.yaml ACCEL=single_node_fsdp SEEDS="0 1 2"
NNODES=2 NODE_RANK=0 MASTER_ADDR=... make -f env/Makefile train-multi RECIPE=... CONFIG=...   # every node
make -f env/Makefile slurm RECIPE=... CONFIG=...                                               # Slurm
```

The same code runs on one GPU, one node, or several nodes; only the accelerate config changes
(`env/accelerate/`). `--run.resume true` continues from the latest checkpoint.

## Evaluate and report

```bash
make -f env/Makefile eval CONFIG=configs/evaluate/x.yaml      # val split
make -f env/Makefile test CONFIG=configs/evaluate/x.yaml      # test split, after approval
make -f env/Makefile table ARGS='--group "Ours=runs/exp/ours" --group "Base=runs/exp/base" --split test --metrics loss perplexity --efficiency --out paper/generated/main.tex'
make -f env/Makefile setting RUN=runs/exp/ours/seed0
make -f env/Makefile bibcheck
make -f env/Makefile mlflow-ui                                 # MLFLOW_TRACKING_URI, or ./mlruns
```
