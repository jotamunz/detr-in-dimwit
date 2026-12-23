#!/bin/bash
#SBATCH --job-name=llava-lora
#SBATCH --partition=gpu_top
#SBATCH --account=cai_cv
#SBATCH --gres=gpu:1
#SBATCH --exclude=irvine,sacramento,fresko
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=18:00:00
#SBATCH --output=/cluster/home/%u/.logs/slurm/%j/%x_%j.out
#SBATCH --error=/cluster/home/%u/.logs/slurm/%j/%x_%j.err
#
# Trains the LoRA adapters on the language model with the projectors of runs/llava-projector.sh for the
# layer types it is given first, for two epochs on the embeddings of the frozen d2g model. The run is
# named after those layer types. The arguments after them go on to train_lora.py:
#
#   sbatch runs/llava-lora.sh patches
#   sbatch runs/llava-lora.sh patches nodes
#   sbatch runs/llava-lora.sh patches nodes relationships --rank 128 --alpha 256
#
# On sanjose's H100 the patches alone took about 7 hours, with the nodes 9 and with the relationships 16;
# --time before the script overrides the limit:
#
#   sbatch --time=10:00:00 runs/llava-lora.sh patches
#
# irvine's GPUs are AMD; every other GPU in gpu_top runs this PyTorch build.
# The venv lives on the node's persistent scratch, built by the first job that lands there.

set -euo pipefail

export UV_PROJECT_ENVIRONMENT=/raid/persistent_scratch/$USER/llava-venv
export UV_CACHE_DIR=/raid/persistent_scratch/$USER/uv-cache

cd LLaVA
uv sync
ENCODER_RUN=../results/runs/furnished-d2g-walls-first-by-kind-frozen-seed0-200k
RUN_FAMILY=Qwen2.5-0.5B-Instruct
PROJECTORS=$ENCODER_RUN/llava/$RUN_FAMILY

RUN_NAME=furnished-pooled-lora
PROJECTOR_FLAGS=()
while [[ $# -gt 0 ]]; do
  case $1 in
    patches) PROJECTOR_FLAGS+=(--patch-projector $PROJECTORS/patches/furnished-patches-projector) ;;
    nodes) PROJECTOR_FLAGS+=(--node-projector $PROJECTORS/nodes/furnished-pooled-nodes-projector) ;;
    relationships) PROJECTOR_FLAGS+=(--relationship-projector $PROJECTORS/relationships/furnished-relationships-projector) ;;
    *) break ;;
  esac
  RUN_NAME=$RUN_NAME-$1
  shift
done

uv run train_lora.py \
  --embeddings $ENCODER_RUN/embeddings/llava-furnished-pooled \
  --run-family $RUN_FAMILY \
  --run-name $RUN_NAME \
  "${PROJECTOR_FLAGS[@]}" \
  --micro-batch-size 4 \
  --epochs 2 \
  "$@"
