#!/usr/bin/env bash
#SBATCH --job-name=deepussim-scaleup
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# Scale-up with Genesis physics (contact force). Runs inside the container by default.
#   RENDERER=cut CKPT=runs/cut_paired/generator.pt sbatch slurm/generate_dataset_sim.sbatch
set -euo pipefail
mkdir -p logs
${RUNNER:-apptainer/run.sh} python scripts/generate_dataset.py --sim \
    --mesh "${MESH:-data/cbct/phantom_surface.stl}" --renderer "${RENDERER:-physics}" \
    ${CKPT:+--ckpt "$CKPT"} --out "${OUT:-data/dataset/sim}"
