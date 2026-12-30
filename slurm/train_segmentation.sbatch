#!/usr/bin/env bash
#SBATCH --job-name=deepussim-seg
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Liver segmentation (frozen SAM2 + head): real frames only (A) and with each generated set, several seeds.
# Submit from the repository root:
#   SAM2_CKPT=.../sam2.1_hiera_small.pt ARMS="A gen_cut gen_phys gen_physref" sbatch slurm/train_segmentation.sbatch
#   SAM2_CKPT=... NO_REAL=1 ARMS="gen_cut gen_phys gen_physref" sbatch slurm/train_segmentation.sbatch   # generated frames alone
#   SAM2_CKPT=... ARMS="A gen_physref" N_REAL="4 10 20 40 80" SEEDS="0 1 2 3 4 5 6 7 8 9" OUT=runs/seg_few sbatch ...   # learning curve
set -euo pipefail
mkdir -p logs
: "${SAM2_CKPT:?set SAM2_CKPT to sam2.1_hiera_small.pt}"
python scripts/train_segmentation.py --sam2-ckpt "$SAM2_CKPT" --arms ${ARMS:-A} --seeds ${SEEDS:-0 1 2 3 4} \
    --n-real ${N_REAL:-80} --out "${OUT:-runs/seg}" ${NO_REAL:+--no-real}
