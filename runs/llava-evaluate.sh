#!/bin/bash
#SBATCH --job-name=llava-evaluate
#SBATCH --partition=gpu_top
#SBATCH --account=cai_cv
#SBATCH --gres=gpu:1
#SBATCH --exclude=irvine
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/cluster/home/%u/.logs/slurm/%j/%x_%j.out
#SBATCH --error=/cluster/home/%u/.logs/slurm/%j/%x_%j.err
#
# Answers the questions of the test split with the runs/llava-lora.sh run for the layer types it is
# given first, at update 1550, the last saved before the end of the first of its two epochs at 1562;
# score.py scores the answers. The arguments after them go on to evaluate.py:
#
#   sbatch runs/llava-evaluate.sh patches
#   sbatch runs/llava-evaluate.sh patches nodes relationships --batch-size 32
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

RUN_NAME=furnished-generalization-lora
while [[ $# -gt 0 ]]; do
  case $1 in
    patches|nodes|relationships) RUN_NAME=$RUN_NAME-$1 ;;
    *) break ;;
  esac
  shift
done

uv run evaluate.py $ENCODER_RUN/llava/$RUN_FAMILY/lora/$RUN_NAME \
  --update 1550 \
  --batch-size 64 \
  "$@"
