"""A7 labels, one shard per crystal. Standalone: runs in the py4DSTEM environment (numpy 1.26), not the training one.

    <py4dstem python> labels_worker.py --a7 <a7.py> --root <data root> --jobs <jobs.json> --out <dir> --procs 4

``jobs.json`` is a list of ``{"crystal": ..., "files": [{"relpath": ..., "alpha_mrad": ...}, ...]}``. For every frame
the unchanged ``a7.detect_a7`` is applied to the native ``dataPots`` plane with the file's nominal semiangle (the rule
of the earlier label script). A shard ``<out>/<crystal>.npz`` holds, for the crystal's files in the given order and
depths 0..24: ``count`` (files, 25), the concatenated ``row``, ``col``, ``z``, ``I_G`` (float64, detector order) and
``ignore`` (files, 25, 8192) packed bits of the 256 x 256 ignore mask. Shards are written atomically; an existing
shard is skipped, so the script can be killed and restarted at any time.
"""

import argparse
import importlib.util
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np

_A7 = None


def load_a7(path: str):
    global _A7
    if _A7 is None:
        spec = importlib.util.spec_from_file_location("a7", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["a7"] = module
        spec.loader.exec_module(module)
        _A7 = module
    return _A7


def label_file(a7, path: Path, alpha: float) -> dict:
    with h5py.File(path, "r") as h:
        pots = h["dataPots"][...]
        qx, qy = h["qx"][...].ravel(), h["qy"][...].ravel()
    count, rows, cols, zs, igs, ignore = [], [], [], [], [], []
    for t in range(pots.shape[2]):
        plane = np.ascontiguousarray(pots[:, :, t]).astype(np.float32, copy=False)
        if not plane.any():
            # An all-zero plane has no reference (the audit marks the frame ineligible); A7 is not applied to it.
            count.append(0)
            for store in (rows, cols, zs, igs):
                store.append(np.empty(0, np.float64))
            ignore.append(np.zeros(8192, np.uint8))
            continue
        result = a7.detect_a7(plane, qx=qx, qy=qy, alpha_mrad=alpha, energy_kV=a7.ENERGY_KV)
        peaks = result.peaks
        count.append(len(peaks))
        rows.append(peaks["row"].to_numpy(np.float64))
        cols.append(peaks["col"].to_numpy(np.float64))
        zs.append(peaks["z"].to_numpy(np.float64))
        igs.append(peaks["I_G"].to_numpy(np.float64))
        ignore.append(np.packbits(result.ignore_mask.ravel()))
    return {"count": np.asarray(count, np.int32), "row": np.concatenate(rows), "col": np.concatenate(cols),
            "z": np.concatenate(zs), "I_G": np.concatenate(igs), "ignore": np.stack(ignore)}


def label_crystal(args) -> str:
    a7_path, root, job, out_dir = args
    out = Path(out_dir) / f"{job['crystal']}.npz"
    if out.exists():
        return f"skip {job['crystal']}"
    a7 = load_a7(a7_path)
    parts = [label_file(a7, Path(root) / f["relpath"], float(f["alpha_mrad"])) for f in job["files"]]
    arrays = {"count": np.stack([p["count"] for p in parts]), "ignore": np.stack([p["ignore"] for p in parts]),
              "relpaths": np.asarray([f["relpath"] for f in job["files"]]),
              "alpha_mrad": np.asarray([float(f["alpha_mrad"]) for f in job["files"]])}
    for key in ("row", "col", "z", "I_G"):
        arrays[key] = np.concatenate([p[key] for p in parts])
    tmp = out.with_name(f".{out.name}.tmp{os.getpid()}")
    with open(tmp, "wb") as handle:
        np.savez(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, out)
    return f"done {job['crystal']} {int(arrays['count'].sum())} centres"


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("--a7", "--root", "--jobs", "--out"):
        parser.add_argument(name, required=True)
    parser.add_argument("--procs", type=int, default=4)
    args = parser.parse_args()
    jobs = json.loads(Path(args.jobs).read_text())
    Path(args.out).mkdir(parents=True, exist_ok=True)
    a7 = load_a7(args.a7)
    import py4DSTEM
    print(json.dumps({"py4DSTEM": py4DSTEM.__version__, "numpy": np.__version__, "python": sys.executable,
                      "maxima_options": a7.MAXIMA_OPTIONS, "z_min": a7.Z_MIN, "jobs": len(jobs)}), flush=True)
    with Pool(args.procs) as pool:
        for k, message in enumerate(pool.imap_unordered(
                label_crystal, [(args.a7, args.root, job, args.out) for job in jobs], chunksize=1)):
            if k % 10 == 0 or not message.startswith("skip"):
                print(f"[{k + 1}/{len(jobs)}] {message}", flush=True)


if __name__ == "__main__":
    main()
