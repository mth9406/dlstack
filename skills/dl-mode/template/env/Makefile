# Run from the project root: make -f env/Makefile <target>, or from env/: make <target>.
ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
PY ?= $(shell command -v python3 >/dev/null 2>&1 && echo python3 || echo python)
IMAGE ?= lab:latest
RECIPE ?= lm_pretrain
CONFIG ?= configs/$(RECIPE)/tiny.yaml
ACCEL ?= single_node_ddp
SEEDS ?= 0
ARGS ?=
RUN ?=
SPLIT ?= val

.PHONY: help setup build shell lock train train-multi slurm eval test mlflow-ui table setting bibcheck verify-data config-options

help:
	@echo "setup           git hooks, gitignored folders, raw-data manifest"
	@echo "build / shell   docker image with GPUs and the project mounted at /workspace"
	@echo "train           RECIPE=... CONFIG=... ACCEL=$(ACCEL) SEEDS=\"0 1 2\" ARGS=\"--train.max_steps 100\""
	@echo "train-multi     run on each node: NNODES NODE_RANK MASTER_ADDR [MASTER_PORT GPUS_PER_NODE] RECIPE CONFIG"
	@echo "slurm           sbatch env/slurm/train.sbatch RECIPE CONFIG"
	@echo "eval / test     CONFIG=configs/evaluate/....yaml (test asks for confirmation)"
	@echo "table setting   paper artifacts; bibcheck verify-data config-options"

setup:
	cd $(ROOT) && (git rev-parse --git-dir >/dev/null 2>&1 || git init)
	cd $(ROOT) && git config core.hooksPath .githooks && chmod +x .githooks/pre-commit env/launch_multinode.sh
	cd $(ROOT) && mkdir -p data/raw data/processed runs paper/generated
	cd $(ROOT) && if [ ! -f data/MANIFEST.sha256 ]; then $(PY) tools/manifest.py create; fi

build:
	docker build -t $(IMAGE) -f $(ROOT)/env/Dockerfile $(ROOT)/env

shell:
	docker run --rm -it --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
		-v $(ROOT):/workspace -w /workspace \
		-e MLFLOW_TRACKING_URI -e HF_TOKEN -e HF_ENDPOINT -e HF_HUB_OFFLINE \
		$(IMAGE) bash

lock:
	cd $(ROOT) && $(PY) -m pip freeze --exclude-editable > env/requirements.lock

train:
	cd $(ROOT) && for seed in $(SEEDS); do \
		LAB_ACCEL_CONFIG=env/accelerate/$(ACCEL).yaml accelerate launch --config_file env/accelerate/$(ACCEL).yaml \
			main.py $(RECIPE) --config $(CONFIG) --run.seed $$seed $(ARGS) || exit 1; \
	done

train-multi:
	cd $(ROOT) && for seed in $(SEEDS); do \
		ACCEL=$${ACCEL_MULTI:-multi_node_fsdp} bash env/launch_multinode.sh $(RECIPE) $(CONFIG) --run.seed $$seed $(ARGS) || exit 1; \
	done

slurm:
	cd $(ROOT) && mkdir -p runs/slurm && sbatch env/slurm/train.sbatch $(RECIPE) $(CONFIG) $(ARGS)

eval:
	cd $(ROOT) && $(PY) main.py evaluate --config $(CONFIG) --split val $(ARGS)

test:
	cd $(ROOT) && $(PY) main.py evaluate --config $(CONFIG) --split test --confirm_final_test true $(ARGS)

mlflow-ui:
	cd $(ROOT) && mlflow ui --backend-store-uri $${MLFLOW_TRACKING_URI:-file:./mlruns} --host 127.0.0.1

table:
	cd $(ROOT) && $(PY) tools/make_table.py $(ARGS)

setting:
	cd $(ROOT) && $(PY) tools/make_setting.py $(RUN)

bibcheck:
	cd $(ROOT) && $(PY) tools/bib_check.py references.bib

verify-data:
	cd $(ROOT) && $(PY) tools/manifest.py verify --full

config-options:
	cd $(ROOT) && $(PY) tools/gen_config_options.py
