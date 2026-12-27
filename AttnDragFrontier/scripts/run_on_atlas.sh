#!/bin/bash
# Run the VAE round-trip on Atlas. Create the attnflow env once before this.
set -euo pipefail

PROJECT=/home2/denghaobo/projects/AttnDragFrontier
CONDA_SH=/home2/denghaobo/miniconda3/etc/profile.d/conda.sh

if [[ ! -f "$CONDA_SH" ]]; then
  echo "conda.sh not found at $CONDA_SH" >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$CONDA_SH"

if ! conda env list | awk '{print $1}' | grep -qx attnflow; then
  echo "Environment attnflow does not exist. Follow README.md section 2, then run this again." >&2
  exit 1
fi

conda activate attnflow
cd "$PROJECT"
python scripts/run_vae_smoke.py "$@"
