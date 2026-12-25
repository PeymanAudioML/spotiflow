#!/bin/bash
# Entry point of the flow-loss fits (cosine and geodesic on the general start), logged to a file per start.
set -o pipefail
cd /mnt/data/spotiflow_bragg
export TMPDIR=/mnt/data/tmp PIP_CACHE_DIR=/mnt/data/pip_cache MPLCONFIGDIR=/mnt/data/tmp/mpl PYTHONUNBUFFERED=1
mkdir -p /mnt/data/spotiflow_runs/flow_loss/logs /mnt/data/tmp
LOG=/mnt/data/spotiflow_runs/flow_loss/logs/run_$(date -u +%Y%m%dT%H%M%SZ).log
/home/ubuntu/micromamba/envs/spotiflow/bin/python -u launch/flow_loss_fits.py "$@" 2>&1 | tee -a "$LOG"
exit "${PIPESTATUS[0]}"
