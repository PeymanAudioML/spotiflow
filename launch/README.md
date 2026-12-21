# Launching

- One command, safe to repeat: `python run.py all` (skips finished stages, resumes a running fit from its checkpoint).
- As a service that survives disconnects and reboots: see the header of `spotiflow-bragg.service`.
- Status: `python run.py status`, `/mnt/data/spotiflow_runs/STATUS.md`, `journalctl -u spotiflow-bragg -n 100`.
- Single stages: `python run.py <audit|split|labels|cache|tests|benchmark|gate|train|thresholds|test|report>`
  (`--force` reruns one stage).
- Approve the pre-training review: `touch /mnt/data/spotiflow_runs/review/APPROVED`, then
  `sudo systemctl start spotiflow-bragg`.
