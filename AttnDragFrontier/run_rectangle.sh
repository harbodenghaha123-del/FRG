#!/bin/bash
set -euo pipefail
PROJECT=/home2/denghaobo/projects/AttnDragFrontier
source /home2/denghaobo/miniconda3/etc/profile.d/conda.sh
conda activate attnflow
cd "$PROJECT"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python -u attnflow/tasks/rectangle.py "$@"
