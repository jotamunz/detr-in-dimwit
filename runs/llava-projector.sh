#!/bin/bash
#SBATCH --job-name=llava-projector
#SBATCH --partition=gpu_top
#SBATCH --account=cai_cv
#SBATCH --gres=gpu:1
#SBATCH --exclude=irvine,sacramento,fresko
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=14:00:00
#SBATCH --output=/cluster/home/%u/.logs/slurm/%j/%x_%j.out
#SBATCH --error=/cluster/home/%u/.logs/slurm/%j/%x_%j.err
#
# Trains the LLaVA patch projector, then the node projector, then the relationship projector beside it,
# for two epochs each on the embeddings of the frozen d2g model. The relationship run reads the node run
# by its name. Arguments after the script go on to all three runs of train_projector.py:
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
PATCHES_RUN=furnished-patches-projector
NODES_RUN=furnished-nodes-projector
RELATIONSHIPS_RUN=furnished-relationships-projector

uv run train_projector.py \
  --embeddings $ENCODER_RUN/embeddings/llava-furnished \
  --run-family $RUN_FAMILY \
  --run-name $PATCHES_RUN \
  --layer-type patches \
  --micro-batch-size 32 \
  --epochs 2 \
  "$@"

uv run train_projector.py \
  --embeddings $ENCODER_RUN/embeddings/llava-furnished \
  --run-family $RUN_FAMILY \
  --run-name $NODES_RUN \
  --layer-type nodes \
  --micro-batch-size 16 \
  --epochs 2 \
  "$@"

uv run train_projector.py \
  --embeddings $ENCODER_RUN/embeddings/llava-furnished \
  --run-family $RUN_FAMILY \
  --run-name $RELATIONSHIPS_RUN \
  --layer-type relationships \
  --node-projector $ENCODER_RUN/llava/$RUN_FAMILY/nodes/$NODES_RUN \
  --micro-batch-size 8 \
  --epochs 2 \
  "$@"
