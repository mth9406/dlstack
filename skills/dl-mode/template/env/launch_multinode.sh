#!/usr/bin/env bash
# Start one node of a multi-node run. Run the same command on every node with its own NODE_RANK.
#   NNODES=2 NODE_RANK=0 MASTER_ADDR=<rank-0 host> env/launch_multinode.sh <recipe> <config> [--key value ...]
# Optional: MASTER_PORT (29500), GPUS_PER_NODE (8), ACCEL (multi_node_fsdp).
# Network settings for NCCL (NCCL_SOCKET_IFNAME, NCCL_IB_HCA, ...) depend on the cluster; export them here or in
# the job script. Never commit host names or addresses.
set -euo pipefail
: "${NNODES:?set NNODES}" "${NODE_RANK:?set NODE_RANK}" "${MASTER_ADDR:?set MASTER_ADDR}"
MASTER_PORT=${MASTER_PORT:-29500}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
ACCEL=${ACCEL:-multi_node_fsdp}
RECIPE=$1
CONFIG=$2
shift 2
export NNODES GPUS_PER_NODE LAB_ACCEL_CONFIG="env/accelerate/${ACCEL}.yaml"
exec accelerate launch --config_file "env/accelerate/${ACCEL}.yaml" \
  --num_machines "$NNODES" --machine_rank "$NODE_RANK" \
  --num_processes $((NNODES * GPUS_PER_NODE)) \
  --main_process_ip "$MASTER_ADDR" --main_process_port "$MASTER_PORT" \
  main.py "$RECIPE" --config "$CONFIG" "$@"
