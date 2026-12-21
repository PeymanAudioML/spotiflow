#!/bin/bash
# Entry point of spotiflow-bragg.service: `run.py all`, logged to journald and to a file per start.
set -o pipefail
cd /mnt/data/spotiflow_bragg
export TMPDIR=/mnt/data/tmp PIP_CACHE_DIR=/mnt/data/pip_cache MPLCONFIGDIR=/mnt/data/tmp/mpl PYTHONUNBUFFERED=1
mkdir -p /mnt/data/spotiflow_runs/logs /mnt/data/tmp
LOG=/mnt/data/spotiflow_runs/logs/run_$(date -u +%Y%m%dT%H%M%SZ).log
/home/ubuntu/micromamba/envs/spotiflow/bin/python -u run.py all 2>&1 | tee -a "$LOG"
exit "${PIPESTATUS[0]}"
