#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -f "$ROOT_DIR/.env" ]]; then
    set -a
    source "$ROOT_DIR/.env"
    set +a
fi

: "${UNCOND_DATA_PATH:?Set UNCOND_DATA_PATH in .env}"

# Run a single experiment
python3 data/SQG/sqg_nature_run.py\
    --N 64\
    --hrs 3\
    --n_traj 10\
    --n_times 100\
    --data_path "$UNCOND_DATA_PATH"\