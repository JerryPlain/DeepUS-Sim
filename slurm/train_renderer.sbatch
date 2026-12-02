#!/usr/bin/env bash
#SBATCH --job-name=deepussim-cut
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
# Train a CUT renderer. Submit from the repository root, e.g.
#   sbatch slurm/train_renderer.sbatch                                   # paired CUT
#   LAMBDA_PAIR=0 OUT=runs/cut_unpaired sbatch slurm/train_renderer.sbatch
#   PAIRS=data/pairs_physics/pairs.npz OUT=runs/cut_physics_refined sbatch slurm/train_renderer.sbatch
# Set RUNNER=apptainer/run.sh to run inside the container.
set -euo pipefail
mkdir -p logs
${RUNNER:-} python scripts/train_renderer.py \
    --pairs "${PAIRS:-data/pairs/pairs.npz}" --out "${OUT:-runs/cut_paired}" \
    --epochs "${EPOCHS:-300}" --batch "${BATCH:-2}" --lambda-pair "${LAMBDA_PAIR:-0.05}" \
    --workers "${SLURM_CPUS_PER_TASK:-4}"
