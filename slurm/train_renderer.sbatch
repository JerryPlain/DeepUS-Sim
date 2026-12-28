#!/usr/bin/env bash
#SBATCH --job-name=deepussim-cut
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# Train a learned renderer (2 to 3 h on an A40). Submit from the repository root, e.g.
#   sbatch slurm/train_renderer.sbatch                                                              # CUT
#   LAMBDA_PAIR=0 OUT=runs/cut_unpaired sbatch slurm/train_renderer.sbatch                          # without the pairs
#   PAIRS=data/pairs/physics OUT=runs/physics_refined sbatch slurm/train_renderer.sbatch            # physics-refined
# Set RUNNER=apptainer/run.sh to run inside the container.
set -euo pipefail
mkdir -p logs
${RUNNER:-} python scripts/train_renderer.py \
    --pairs "${PAIRS:-data/pairs/cbct}" --out "${OUT:-runs/cut}" \
    --steps "${STEPS:-12000}" --batch "${BATCH:-2}" --lambda-pair "${LAMBDA_PAIR:-10}"
