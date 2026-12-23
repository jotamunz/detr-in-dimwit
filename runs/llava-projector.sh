#!/bin/bash
#SBATCH --job-name=llava-projector
#SBATCH --partition=gpu_top
#SBATCH --account=cai_cv
#SBATCH --gres=gpu:1
#SBATCH --exclude=irvine,sacramento,fresko
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=/cluster/home/%u/.logs/slurm/%j/%x_%j.out
#SBATCH --error=/cluster/home/%u/.logs/slurm/%j/%x_%j.err
#
# Trains the node projector for two epochs on the nodes LLaVA/pool_nodes.py pooled from the patches of
# the frozen d2g model. Arguments after the script go on to train_projector.py:
#
#   sbatch runs/llava-projector.sh
#   sbatch runs/llava-projector.sh --learning-rate 3e-4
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

uv run train_projector.py \
  --embeddings $ENCODER_RUN/embeddings/llava-furnished-pooled \
  --run-family $RUN_FAMILY \
  --run-name furnished-pooled-nodes-projector \
  --layer-type nodes \
  --micro-batch-size 16 \
  --epochs 2 \
  "$@"
