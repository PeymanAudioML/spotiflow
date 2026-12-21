#!/usr/bin/env python
"""Single launcher of the Spotiflow Bragg-detection study.

    python run.py <mode>

Modes: ``status`` (print the status file), ``check`` (environment, GPU, data and disk health), then the stages
``audit``, ``split``, ``labels``, ``cache``, ``tests``, ``benchmark``, ``gate``, ``train``, ``thresholds``, ``test``,
``report``, and ``all`` (every stage in order). A finished stage leaves a marker in ``<runs>/stages/``; a stage whose
marker is still valid is skipped, so every mode is safe to repeat and ``all`` resumes where the last run stopped.

Exit codes: 0 done, 75 another run holds the lock, 3 stopped to ask Peyman (see the top of ``STATUS.md``).
"""

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
os.environ.setdefault("TMPDIR", "/mnt/data/tmp")
os.environ.setdefault("MPLCONFIGDIR", "/mnt/data/tmp/mpl")

from bragg_spotiflow import core  # noqa: E402

STAGES = ("audit", "split", "labels", "cache", "tests", "benchmark", "gate", "train", "thresholds", "test", "report")


def stage_function(name: str):
    """Import a stage lazily, so that light modes do not load torch."""
    import importlib
    module = {"audit": "audit", "split": "split", "labels": "labels", "cache": "cache", "tests": "checks",
              "benchmark": "benchmark", "gate": "gate", "train": "train", "thresholds": "evaluate",
              "test": "evaluate", "report": "report"}[name]
    mod = importlib.import_module(f"bragg_spotiflow.{module}")
    return getattr(mod, {"thresholds": "run_thresholds", "test": "run_test"}.get(name, "run"))


def health(cfg: dict, deep: bool = False) -> dict:
    """Health checks of section 3.4: GPU, data presence and checksums, disk space. Raises StopAndAsk on failure."""
    import random
    m = cfg["machine"]
    out = {"gpu": core.gpu_info(), "disk_free_GB": core.disk_free_gb(cfg)}
    if not out["gpu"]["ok"] or m["gpu_name"] not in out["gpu"].get("name", ""):
        raise core.StopAndAsk(f"GPU health check failed: {out['gpu']}. No CPU fallback. Fix the driver "
                              "(a reboot usually loads the new module), then `sudo systemctl start spotiflow-bragg`.")
    for mount, need in m["min_free_gb"].items():
        if out["disk_free_GB"][mount] < need:
            raise core.StopAndAsk(f"Disk low on {mount}: {out['disk_free_GB'][mount]} GB free, need {need} GB.")
    listing = m["provenance"] / "unrotated_h5_all.sha256"
    if not m["data_root"].exists() or not listing.exists():
        raise core.StopAndAsk(f"Data root {m['data_root']} or checksum list {listing} is missing. If the instance was "
                              "stopped, /opt/dlami/nvme was erased: download the archives again; nothing is substituted.")
    sha = dict(line.split()[::-1] for line in listing.read_text().splitlines())
    present = sorted(str(p.relative_to(m["data_root"])) for p in m["data_root"].glob("*/*_training.h5"))
    crystals = {p.split("/")[0] for p in present}
    if len(present) != cfg["data"]["n_files"] or len(crystals) != cfg["data"]["n_crystals"] or set(present) != set(sha):
        raise core.StopAndAsk(f"Data check failed: {len(present)} files in {len(crystals)} crystal folders, expected "
                              f"{cfg['data']['n_files']} in {cfg['data']['n_crystals']} matching the checksum list.")
    stamp = m["runs"] / "stages" / "full_checksum.json"
    last = core.read_json(stamp)["epoch"] if stamp.exists() else 0
    full = deep or time.time() - last > 86400
    sample = present if full else random.Random(int(time.time())).sample(present, 20)
    bad = [rel for rel in sample if core.sha256_file(m["data_root"] / rel) != sha[rel]]
    if bad:
        raise core.StopAndAsk(f"{len(bad)} data files differ from the checksum list, e.g. {bad[:3]}.")
    if full:
        core.write_json(stamp, {"epoch": time.time(), "time": core.utc_now(), "files": len(sample)})
    out["data"] = {"files": len(present), "crystals": len(crystals), "checksums_verified": len(sample)}
    return out


def environment() -> dict:
    import numpy, torch, spotiflow, h5py, pandas, scipy, skimage, lightning  # noqa: E401
    return {"executable": sys.executable, "python": sys.version.split()[0], "spotiflow": spotiflow.__version__,
            "spotiflow_file": spotiflow.__file__, "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "numpy": numpy.__version__, "h5py": h5py.__version__, "pandas": pandas.__version__,
            "scipy": scipy.__version__, "skimage": skimage.__version__, "lightning": lightning.__version__}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("status", "check", "all", *STAGES))
    parser.add_argument("--machine", default="ec2")
    parser.add_argument("--force", action="store_true", help="rerun the named stage even if its marker is valid")
    args = parser.parse_args()
    cfg = core.load_config(args.machine)
    runs = cfg["machine"]["runs"]
    if args.mode == "status":
        path = runs / "STATUS.md"
        print(path.read_text() if path.exists() else "no status yet")
        return 0

    with core.run_lock(cfg):
        status = core.Status(cfg).start()
        try:
            env = environment()
            if env["spotiflow"] != "0.6.5" or "site-packages" not in env["spotiflow_file"]:
                raise core.StopAndAsk(f"Pinned environment check failed: {env}")
            core.write_json(runs / "environment.json", env)
            status.set(state="running", stage="check")
            report = health(cfg, deep=args.mode == "check")
            core.log(f"health ok: {report}")
            if args.mode == "check":
                core.log(f"environment: {env}")
                status.set(state="idle", stage=None)
                return 0
            for name in (STAGES if args.mode == "all" else (args.mode,)):
                status.set(state="running", stage=name)
                start = time.time()
                core.log(f"stage {name}: start")
                stage_function(name)(cfg, status, force=args.force and args.mode != "all")
                core.log(f"stage {name}: finished in {core.elapsed(start)}")
            status.set(state="complete" if args.mode == "all" else "idle", stage=None, question=None)
            if args.mode == "all":
                # Done (run prompt, section 7): the service must not start again at the next boot.
                import subprocess
                subprocess.run(["sudo", "-n", "systemctl", "disable", "spotiflow-bragg"], capture_output=True)
                core.log("all stages complete; service disabled")
            return 0
        except core.StopAndAsk as stop:
            core.log(f"STOP AND ASK: {stop}")
            status.set(last_error=str(stop))
            status.question(str(stop))
            return 3
        except Exception:
            status.set(state="failed", last_error=traceback.format_exc()[-1500:])
            raise
        finally:
            status.stop()


if __name__ == "__main__":
    sys.exit(main())
