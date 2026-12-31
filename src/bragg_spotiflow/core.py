"""Shared plumbing: configuration, atomic writes, stage markers, the single-instance lock and the status file.

Nothing here is specific to the science. Every output of the study is written through :func:`atomic_path` (temporary
name in the same folder, fsync, rename), and every finished stage leaves a marker written by :func:`write_marker` that
:func:`marker_valid` re-checks against the files on disk.
"""

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------------------------------------


def load_config(machine: str = "ec2") -> dict:
    """Study settings merged with one machine profile; paths become :class:`~pathlib.Path`."""
    cfg = yaml.safe_load((REPO / "configs" / "study.yaml").read_text())
    m = yaml.safe_load((REPO / "configs" / "machine" / f"{machine}.yaml").read_text())
    for key in ("data_root", "scratch", "runs", "provenance", "a7_fixtures", "a7_repo", "prior_labels",
                "catalog_table"):
        m[key] = Path(m[key])
    cfg["machine"] = m
    return cfg


def config_hash(obj) -> str:
    """SHA-256 of the canonical JSON of any JSON-like object (paths as strings)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def git_commit() -> str:
    """Current commit of the checkout, with ``+dirty`` if tracked files differ from it."""
    def run(*args):
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()
    return run("rev-parse", "HEAD") + ("+dirty" if run("status", "--porcelain", "--untracked-files=no") else "")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------------------------------------------------
# Atomic writes and hashes
# ---------------------------------------------------------------------------------------------------------------------


@contextlib.contextmanager
def atomic_path(path):
    """Yield a temporary path beside ``path``; on success fsync it and rename it over ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    try:
        yield tmp
        with open(tmp, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_json(path, obj) -> None:
    with atomic_path(path) as tmp:
        tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str))


def write_text(path, text: str) -> None:
    with atomic_path(path) as tmp:
        tmp.write_text(text)


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256_file(path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# Stage markers
# ---------------------------------------------------------------------------------------------------------------------


def marker_path(cfg: dict, stage: str) -> Path:
    return cfg["machine"]["runs"] / "stages" / f"{stage}.done.json"


def write_marker(cfg: dict, stage: str, *, inputs: dict, outputs: list, settings: dict, extra: dict | None = None,
                 hash_outputs: bool = True) -> dict:
    """Record a finished stage: inputs, code commit, settings hash, and the SHA-256 (or size) of each output file."""
    files = {}
    for out in outputs:
        out = Path(out)
        files[str(out)] = {"bytes": out.stat().st_size, "sha256": sha256_file(out) if hash_outputs else None}
    marker = {"stage": stage, "time": utc_now(), "commit": git_commit(), "inputs": inputs,
              "settings_hash": config_hash(settings), "outputs": files, **(extra or {})}
    write_json(marker_path(cfg, stage), marker)
    return marker


def marker_valid(cfg: dict, stage: str, *, inputs: dict | None = None, settings: dict | None = None,
                 verify_hashes: bool = True) -> bool:
    """True if the marker exists, its inputs and settings match, and every output is on disk unchanged."""
    path = marker_path(cfg, stage)
    if not path.exists():
        return False
    try:
        marker = read_json(path)
    except (OSError, ValueError):
        return False
    if inputs is not None and json.loads(json.dumps(inputs, default=str)) != marker.get("inputs"):
        return False
    if settings is not None and config_hash(settings) != marker.get("settings_hash"):
        return False
    for name, info in marker.get("outputs", {}).items():
        p = Path(name)
        if not p.exists() or p.stat().st_size != info["bytes"]:
            return False
        if verify_hashes and info.get("sha256") and sha256_file(p) != info["sha256"]:
            return False
    return True


# ---------------------------------------------------------------------------------------------------------------------
# Lock, status and machine health
# ---------------------------------------------------------------------------------------------------------------------


@contextlib.contextmanager
def run_lock(cfg: dict):
    """Exclusive, non-blocking flock on ``<runs>/run.lock``; raises ``SystemExit(75)`` if another run holds it."""
    path = cfg["machine"]["runs"] / "run.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        print(f"another run holds {path}; not starting a second copy", file=sys.stderr)
        raise SystemExit(75)
    try:
        handle.seek(0)
        handle.truncate()
        handle.write(f"{os.getpid()} {utc_now()}\n")
        handle.flush()
        yield
    finally:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def gpu_info() -> dict:
    """``nvidia-smi`` name, memory and temperature; ``{"ok": False, "error": ...}`` if it cannot be queried."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,temperature.gpu,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        if out.returncode != 0:
            return {"ok": False, "error": (out.stdout + out.stderr).strip()[:300]}
        name, used, total, temp, util = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
        return {"ok": True, "name": name, "memory_used_MiB": int(used), "memory_total_MiB": int(total),
                "temperature_C": int(temp), "utilization_pct": int(util)}
    except Exception as error:   # noqa: BLE001 - any failure means the GPU is not usable
        return {"ok": False, "error": repr(error)[:300]}


def disk_free_gb(cfg: dict) -> dict:
    return {mount: round(shutil.disk_usage(mount).free / 1e9, 1) for mount in cfg["machine"]["min_free_gb"]}


class Status:
    """The run's status, rewritten to ``STATUS.md`` and ``status.json`` by a background thread every minute.

    Callers update fields with :meth:`set`; :meth:`question` puts a question for Peyman at the top of the file.
    """

    def __init__(self, cfg: dict, period: float = 60.0):
        self.cfg, self.period = cfg, period
        self.dir = cfg["machine"]["runs"]
        self.lock = threading.Lock()
        self.fields = {"state": "starting", "stage": None, "question": None, "last_error": None, "started": utc_now()}
        previous = self.dir / "status.json"
        restarts = 0
        if previous.exists():
            with contextlib.suppress(Exception):
                restarts = int(read_json(previous).get("service_starts", 0))
        self.fields["service_starts"] = restarts + 1
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.write()
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self.write()

    def set(self, **fields):
        with self.lock:
            self.fields.update(fields)

    def question(self, text: str):
        self.set(question=text, state="waiting for Peyman")
        self.write()

    def _loop(self):
        while not self._stop.wait(self.period):
            with contextlib.suppress(Exception):
                self.write()

    def write(self):
        with self.lock:
            fields = dict(self.fields)
        fields |= {"updated": utc_now(), "gpu": gpu_info(), "disk_free_GB": disk_free_gb(self.cfg)}
        write_json(self.dir / "status.json", fields)
        write_text(self.dir / "STATUS.md", render_status(fields))


def render_status(f: dict) -> str:
    lines = ["# Spotiflow Bragg study: status", ""]
    if f.get("question"):
        lines += ["## QUESTION FOR PEYMAN", "", str(f["question"]), ""]
    lines += [f"- Updated: {f.get('updated')}", f"- State: **{f.get('state')}**", f"- Stage: {f.get('stage')}"]
    for key, label in (("fit", "Fit"), ("fit_index", "Fit number"), ("update", "Update"), ("epoch", "Epoch"),
                       ("s_per_update", "Seconds per update"), ("eta_fit", "ETA of this fit"),
                       ("eta_run", "ETA of the whole run"), ("last_val_irap", "Last validation IR-AP"),
                       ("best_val_irap", "Best validation IR-AP"), ("progress", "Progress"),
                       ("fits_done", "Fits finished")):
        if f.get(key) is not None:
            lines.append(f"- {label}: {f[key]}")
    gpu = f.get("gpu", {})
    if gpu.get("ok"):
        lines.append(f"- GPU: {gpu['name']}, {gpu['memory_used_MiB']} / {gpu['memory_total_MiB']} MiB, "
                     f"{gpu['temperature_C']} C, {gpu['utilization_pct']}% utilization")
    else:
        lines.append(f"- GPU: NOT AVAILABLE ({gpu.get('error')})")
    lines.append("- Disk free (GB): " + ", ".join(f"{k}: {v}" for k, v in f.get("disk_free_GB", {}).items()))
    lines.append(f"- Starts of run.py so far (manual runs and service starts together): {f.get('service_starts')}")
    lines.append(f"- Last error: {f.get('last_error')}")
    lines += ["", "Details: `AGENT_LOG.md`, `stages/*.done.json`, `logs/`, `journalctl -u spotiflow-bragg -n 100`.", ""]
    return "\n".join(lines)


class StopAndAsk(RuntimeError):
    """A condition of section 5 of the run prompt: the run must stop and wait for Peyman."""


STOP_EXIT = 3        # exit status of a launcher that stopped to ask; its service must not restart on it


def stop_exit(stop: Exception, status=None) -> int:
    """Log a :class:`StopAndAsk`, put it as the question into the status file if there is one, return STOP_EXIT.

    A launcher that lets the exception escape ends with status 1, and a service with ``Restart=on-failure`` then
    starts it again every minute (found 31 December 2026). Start such a service with
    ``-p RestartPreventExitStatus="75 3"``."""
    log(f"STOP AND ASK: {stop}")
    if status is not None:
        status.set(last_error=str(stop))
        status.question(str(stop))
    return STOP_EXIT


def log(message: str) -> None:
    print(f"[{utc_now()}] {message}", flush=True)


def elapsed(start: float) -> str:
    return f"{time.time() - start:.0f} s"
