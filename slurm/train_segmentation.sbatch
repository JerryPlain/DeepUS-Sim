#!/usr/bin/env bash
#SBATCH --job-name=deepussim-seg
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Liver segmentation (frozen SAM2 + head). Submit from the repository root, e.g.
#   SEED=0 sbatch slurm/train_segmentation.sbatch                              # real only
#   SEED=0 GEN_SPLIT=gen_cut OUT=runs/seg/B_cut_s0 sbatch slurm/train_segmentation.sbatch
set -euo pipefail
mkdir -p logs
: "${SAM2_CKPT:?set SAM2_CKPT to sam2.1_hiera_small.pt}"
python scripts/train_segmentation.py --sam2-ckpt "$SAM2_CKPT" --seed "${SEED:-0}" \
    --n-pos "${NPOS:-40}" --n-neg "${NNEG:-40}" ${GEN_SPLIT:+--gen-split "$GEN_SPLIT"} \
    --out "${OUT:-runs/seg/A_s${SEED:-0}}"
