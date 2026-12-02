#!/usr/bin/env bash
# Run a command inside the image with the GPU and the live repository (code edits need no rebuild).
#   apptainer/run.sh python scripts/check_sim.py
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SIF="${DEEPUSSIM_SIF:-$REPO/deepussim.sif}"
[ -f "$SIF" ] || { echo "image not found: $SIF  (build: apptainer build $SIF apptainer/deepussim.def)"; exit 1; }
exec apptainer run --nv --bind "$REPO" --bind "$REPO/src:/opt/deepussim/src" --pwd "$REPO" "$SIF" "$@"
