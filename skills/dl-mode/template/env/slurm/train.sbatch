#!/bin/bash
# Multi-node training under Slurm: sbatch env/slurm/train.sbatch <recipe> <config> [--key value ...]
# Adjust nodes, GPUs, CPUs, partition, and time for the cluster. `make slurm` creates runs/slurm first.
#SBATCH --job-name=lab
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --output=runs/slurm/%x-%j.out
set -euo pipefail
export NNODES=$SLURM_NNODES
export GPUS_PER_NODE=${GPUS_PER_NODE:-8}
export MASTER_PORT=${MASTER_PORT:-29500}
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
srun --kill-on-bad-exit=1 bash -c 'NODE_RANK=$SLURM_NODEID exec bash env/launch_multinode.sh "$@"' _ "$@"
