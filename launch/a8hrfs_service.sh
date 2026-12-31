#!/bin/bash
# Entry point of the HRFormer-S fit without rotation (and its optional U-Net control), logged to a file per start.
# Exit status 3 = the run stopped to ask (see status.json); start the unit with -p "RestartPreventExitStatus=75 3".
set -o pipefail
cd /mnt/data/spotiflow_bragg_hrfs
export TMPDIR=/mnt/data/tmp PIP_CACHE_DIR=/mnt/data/pip_cache MPLCONFIGDIR=/mnt/data/tmp/mpl PYTHONUNBUFFERED=1
mkdir -p /mnt/data/spotiflow_runs/a8hrfs2/logs /mnt/data/tmp
LOG=/mnt/data/spotiflow_runs/a8hrfs2/logs/run_$(date -u +%Y%m%dT%H%M%SZ).log
/home/ubuntu/micromamba/envs/spotiflow/bin/python -u launch/a8hrfs_fits.py "$@" 2>&1 | tee -a "$LOG"
exit "${PIPESTATUS[0]}"
