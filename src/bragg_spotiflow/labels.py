"""Stage ``labels``: A7 reference centres for every frame, and the label checks of the plan (section 7).

The A7 code is read unchanged from ``origin/main`` of the earlier repository (``git show``), and applied in the
py4DSTEM environment by :mod:`labels_worker`, one atomic shard per crystal. This module then assembles the shards in
manifest order and checks them:

- against the earlier labels of 34 crystals (``labels.npz``; all three angles, the only check at 4 mrad);
- against the legacy fixtures P46204 and P37236 if their files are in ``a7_fixtures`` (otherwise "not run").

Outputs (``<runs>/labels/``): ``shards/<crystal>.npz``, ``centres.npz`` (``start`` offsets per frame; ``row``, ``col``,
``z``, ``I_G`` float32 in A7 order), ``ignore.npy`` (frames x 8192 packed bits), ``labels.json``, ``overlay.png``.
"""

import json
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from . import core
from .audit import log_window, nominal_angle

A7_PATH_IN_REPO = "src/dinoexplora_pilot/a7.py"
FIXTURES = {"9f854a25-26ba-4bae-9e00-229442d7b048": {"name": "P46204", "alpha_mrad": 1.0, "thickness_A": 100,
                                                      "accepted": 278},
            "7d8cfbb7-b2e4-43e0-9254-bf7376b25e67": {"name": "P37236", "alpha_mrad": 2.0, "thickness_A": 240,
                                                      "accepted": 579}}


def fetch_a7(cfg: dict, out_dir: Path) -> dict:
    """Write ``a7.py`` of ``origin/main`` to ``out_dir`` and return its provenance; check the last-change commit."""
    m = cfg["machine"]

    def git(*args):
        result = subprocess.run(["git", "-C", str(m["a7_repo"]), *args], capture_output=True, text=True, check=True)
        return result.stdout
    source = git("show", f"{m['a7_ref']}:{A7_PATH_IN_REPO}")
    last = git("log", "-1", "--format=%h", m["a7_ref"], "--", A7_PATH_IN_REPO).strip()
    if not last.startswith(m["a7_last_change"]):
        raise core.StopAndAsk(f"a7.py on {m['a7_ref']} was last changed in {last}, the plan records "
                              f"{m['a7_last_change']}. Confirm which revision to use.")
    path = out_dir / f"a7_{last}.py"
    core.write_text(path, source)
    return {"path": str(path), "ref": m["a7_ref"], "ref_commit": git("rev-parse", m["a7_ref"]).strip(),
            "last_change": last, "sha256": core.sha256_file(path)}


def run_worker(cfg: dict, a7_path: str, root: Path, jobs: list, out_dir: Path, tag: str) -> None:
    m = cfg["machine"]
    jobs_file = out_dir.parent / f"jobs_{tag}.json"
    core.write_json(jobs_file, jobs)
    worker = Path(__file__).with_name("labels_worker.py")
    command = [m["python_a7"], str(worker), "--a7", a7_path, "--root", str(root), "--jobs", str(jobs_file),
               "--out", str(out_dir), "--procs", str(m["cpu_procs"])]
    core.log("labels: " + " ".join(command))
    result = subprocess.run(command)
    if result.returncode != 0:
        raise RuntimeError(f"labels worker exited with {result.returncode}")


def assemble(manifest: pd.DataFrame, shard_dir: Path) -> tuple[dict, np.ndarray]:
    """Concatenate the shards in manifest order (files sorted by crystal then angle, depths 0..24)."""
    files = manifest.drop_duplicates("file_index").sort_values("file_index")
    counts, rows, cols, zs, igs, ignore = [], [], [], [], [], []
    for crystal, group in files.groupby("crystal", sort=False):
        with np.load(shard_dir / f"{crystal}.npz") as shard:
            if list(shard["relpaths"]) != group["relpath"].tolist():
                raise RuntimeError(f"shard {crystal} does not match the manifest file order")
            counts.append(shard["count"].ravel())
            ignore.append(shard["ignore"].reshape(-1, 8192))
            rows.append(shard["row"]); cols.append(shard["col"]); zs.append(shard["z"]); igs.append(shard["I_G"])
    count = np.concatenate(counts).astype(np.int64)
    centres = {"start": np.r_[0, np.cumsum(count)], "row": np.concatenate(rows).astype(np.float32),
               "col": np.concatenate(cols).astype(np.float32), "z": np.concatenate(zs).astype(np.float32),
               "I_G": np.concatenate(igs).astype(np.float32)}
    return centres, np.concatenate(ignore)


def compare_with_prior(cfg: dict, manifest: pd.DataFrame, centres: dict) -> dict:
    """Frame-by-frame comparison with the earlier labels: counts, positions, z and I_G (stored there as float32)."""
    path = cfg["machine"]["prior_labels"]
    if not path.exists():
        return {"status": "not run", "reason": f"{path} is missing"}
    with np.load(path) as archive:           # read every array once (an NpzFile decompresses on each access)
        old = {name: archive[name] for name in archive.files}
    old_files = [str(f) for f in old["files"]]
    old_start = np.r_[0, np.cumsum(np.bincount(old["peak_frame"], minlength=len(old["frame_file"])))]
    key = {(rel, int(d)): int(f) for rel, d, f in zip(manifest["relpath"], manifest["depth_index"], manifest["frame"])}
    alpha_new = dict(zip(manifest["relpath"], manifest["alpha_mrad"]))
    out = {"status": "run", "frames": int(len(old["frame_file"])), "files": len(old_files),
           "crystals": int(len(old["specimens"])), "centres_prior": int(len(old["peak_row"])), "missing_frames": 0,
           "alpha_mismatch": 0, "count_mismatch": 0, "position_mismatch": 0, "strength_mismatch": 0,
           "max_abs_position_diff_px": 0.0, "max_rel_I_G_diff": 0.0, "centres_new": 0,
           "by_angle": {}}
    for k in range(len(old["frame_file"])):
        rel, depth = old_files[int(old["frame_file"][k])], int(old["frame_depth_index"][k])
        angle = float(old["frame_alpha_mrad"][k])
        stats = out["by_angle"].setdefault(str(angle), {"frames": 0, "frames_identical": 0})
        stats["frames"] += 1
        frame = key.get((rel, depth))
        if frame is None:
            out["missing_frames"] += 1
            continue
        if alpha_new[rel] != angle:
            out["alpha_mismatch"] += 1
        a, b = centres["start"][frame], centres["start"][frame + 1]
        c, e = old_start[k], old_start[k + 1]
        out["centres_new"] += int(b - a)
        if b - a != e - c:
            out["count_mismatch"] += 1
            continue
        d_pos = max(np.abs(centres["row"][a:b] - old["peak_row"][c:e]).max(initial=0.0),
                    np.abs(centres["col"][a:b] - old["peak_col"][c:e]).max(initial=0.0))
        ig_new, ig_old = centres["I_G"][a:b].astype(np.float64), old["peak_I_G"][c:e].astype(np.float64)
        d_ig = (np.abs(ig_new - ig_old) / np.maximum(np.abs(ig_old), 1e-30)).max(initial=0.0)
        z_same = np.allclose(centres["z"][a:b], old["peak_z"][c:e], rtol=1e-5, atol=0, equal_nan=True)
        out["max_abs_position_diff_px"] = max(out["max_abs_position_diff_px"], float(d_pos))
        out["max_rel_I_G_diff"] = max(out["max_rel_I_G_diff"], float(d_ig))
        ok_pos, ok_ig = d_pos <= 1e-4, d_ig <= 1e-5 and z_same
        out["position_mismatch"] += int(not ok_pos)
        out["strength_mismatch"] += int(not ok_ig)
        stats["frames_identical"] += int(ok_pos and ok_ig)
    out["tolerance"] = {"position_px": 1e-4, "I_G_relative": 1e-5, "z_relative": 1e-5}
    out["passed"] = all(out[k] == 0 for k in ("missing_frames", "alpha_mismatch", "count_mismatch",
                                               "position_mismatch", "strength_mismatch"))
    return out


def check_fixtures(cfg: dict, a7_path: str, out_dir: Path) -> dict:
    """Reproduce the two legacy fixture counts if their crystal folders were copied; otherwise 'not run'."""
    root = cfg["machine"]["a7_fixtures"]
    found = {uuid: sorted(root.glob(f"{uuid}/*_training.h5")) for uuid in FIXTURES} if root.exists() else {}
    if not any(found.values()):
        return {"status": "not run", "reason": f"no fixture crystal folders under {root} (files are on Perlmutter)"}
    jobs, wanted = [], {}
    for uuid, paths in found.items():
        spec = FIXTURES[uuid]
        for path in paths:
            with h5py.File(path, "r") as h:
                alpha, _ = nominal_angle(h["dataProbe"][...])
                depth = int(np.flatnonzero(h["thicknesses"][...] == spec["thickness_A"])[0])
            if alpha == spec["alpha_mrad"]:
                jobs.append({"crystal": uuid, "files": [{"relpath": str(path.relative_to(root)), "alpha_mrad": alpha}]})
                wanted[uuid] = depth
    shard_dir = out_dir / "fixtures"
    for stale in shard_dir.glob("*.npz"):
        stale.unlink()
    run_worker(cfg, a7_path, root, jobs, shard_dir, "fixtures")
    out = {"status": "run", "fixtures": {}}
    for uuid, depth in wanted.items():
        spec = FIXTURES[uuid]
        got = int(np.load(shard_dir / f"{uuid}.npz")["count"][0, depth])
        out["fixtures"][spec["name"]] = {"expected": spec["accepted"], "found": got, "ok": got == spec["accepted"],
                                         "alpha_mrad": spec["alpha_mrad"], "thickness_A": spec["thickness_A"]}
    for uuid in FIXTURES:
        if uuid not in wanted:
            out["fixtures"][FIXTURES[uuid]["name"]] = {"ok": None, "note": "file not present"}
    out["passed"] = all(f["ok"] in (True, None) for f in out["fixtures"].values())
    return out


def run(cfg: dict, status=None, force: bool = False) -> None:
    m = cfg["machine"]
    out_dir = m["runs"] / "labels"
    shard_dir = out_dir / "shards"
    manifest_path = m["runs"] / "audit" / "manifest.parquet"
    a7 = fetch_a7(cfg, out_dir)
    inputs = {"manifest": core.sha256_file(manifest_path), "a7_sha256": a7["sha256"]}
    if not force and core.marker_valid(cfg, "labels", inputs=inputs, settings=cfg["labels"]):
        core.log("labels: marker valid, skipped")
        return
    manifest = pd.read_parquet(manifest_path)
    files = manifest.drop_duplicates("file_index").sort_values("file_index")
    jobs = [{"crystal": crystal, "files": group[["relpath", "alpha_mrad"]].to_dict("records")}
            for crystal, group in files.groupby("crystal", sort=False)]
    if status:
        status.set(progress=f"A7 labels: {len(list(shard_dir.glob('*.npz')))} / {len(jobs)} crystal shards")
    run_worker(cfg, a7["path"], m["data_root"], jobs, shard_dir, "all")
    missing = [j["crystal"] for j in jobs if not (shard_dir / f"{j['crystal']}.npz").exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} label shards missing after the worker, e.g. {missing[:3]}")

    centres, ignore = assemble(manifest, shard_dir)
    n_frames = len(manifest)
    count = np.diff(centres["start"])
    finite = bool(np.isfinite(centres["row"]).all() and np.isfinite(centres["col"]).all()
                  and np.isfinite(centres["I_G"]).all() and (centres["I_G"] >= 0).all())
    with core.atomic_path(out_dir / "centres.npz") as tmp:
        with open(tmp, "wb") as handle:
            np.savez(handle, **centres)
    with core.atomic_path(out_dir / "ignore.npy") as tmp:
        with open(tmp, "wb") as handle:
            np.save(handle, ignore)

    prior = compare_with_prior(cfg, manifest, centres)
    fixtures = check_fixtures(cfg, a7["path"], out_dir)
    frame = manifest.assign(count=count, ignored=np.unpackbits(ignore, axis=1).sum(axis=1))
    by_angle = frame.groupby("alpha_mrad")["count"].agg(["size", "min", "median", "max", "sum"])
    by_thickness = frame.groupby("thickness_A")["count"].median()
    per_crystal = frame.groupby("crystal").agg(median=("count", "median"), minimum=("count", "min"),
                                               maximum=("count", "max"), empty_frames=("count", lambda c: int(
                                                   (c == 0).sum())), ignored_median=("ignored", "median"))
    sparse = per_crystal[per_crystal["median"] < 50]
    summary = {
        "version": cfg["labels"]["version"], "a7": a7, "frames": int(n_frames), "centres": int(count.sum()),
        "frames_without_centres": int((count == 0).sum()), "values_finite_nonnegative": finite,
        "centres_per_frame": {"min": int(count.min()), "median": float(np.median(count)), "max": int(count.max())},
        "ignored_pixels_per_frame_median": float(frame["ignored"].median()),
        "by_angle": {str(k): {kk: float(vv) for kk, vv in v.items()} for k, v in by_angle.to_dict("index").items()},
        "median_by_thickness_A": {str(int(k)): float(v) for k, v in by_thickness.items()},
        "crystals_with_few_centres": {
            "rule": "median below 50 centres per frame", "crystals": {
                c: {k: float(v) for k, v in row.items()} for c, row in sparse.to_dict("index").items()},
            "note": "A7 was applied unchanged. Where dataPots holds very dense, weak peaks (a large unit cell), most "
                    "candidates fail z >= 7 and become ignore pixels; the frames keep background supervision."},
        "prior_labels_check": prior, "fixtures_check": fixtures,
        "alpha_rule": "nominal semiangle (closest of 1, 2, 4 mrad to the probe half-maximum radius), as in the "
                      "earlier labels.npz; the direct-beam exclusion radius is 1 + alpha 1e-3 / (lambda dq)",
        "storage": "shards hold float64; centres.npz holds float32 (A7 order within a frame)",
    }
    summary["passed"] = bool(finite and len(count) == n_frames and prior.get("passed", True) is True
                             and prior["status"] == "run" and fixtures.get("passed", True) is True)
    core.write_json(out_dir / "labels.json", summary)
    _overlay_figure(cfg, manifest, centres, out_dir / "overlay.png")
    core.log(f"labels: {summary['centres']} centres on {n_frames} frames; prior check {prior.get('passed')}; "
             f"fixtures {fixtures['status']}")
    if not summary["passed"]:
        raise core.StopAndAsk(f"A7 label checks failed (prior labels: {json.dumps(prior)[:600]}; fixtures: "
                              f"{json.dumps(fixtures)[:300]}). See {out_dir / 'labels.json'}.")
    core.write_marker(cfg, "labels", inputs=inputs, settings=cfg["labels"],
                      outputs=[out_dir / "centres.npz", out_dir / "ignore.npy", out_dir / "labels.json"],
                      extra={"summary": {k: summary[k] for k in ("frames", "centres", "passed")},
                             "shards": len(jobs)})


def load(cfg: dict) -> tuple[dict, np.ndarray]:
    """``centres`` arrays and the packed ignore masks (memory-mapped)."""
    out_dir = cfg["machine"]["runs"] / "labels"
    with np.load(out_dir / "centres.npz") as data:
        centres = {k: data[k] for k in data.files}
    return centres, np.load(out_dir / "ignore.npy", mmap_mode="r")


def frame_centres(centres: dict, frame: int) -> np.ndarray:
    """``(n, 4)`` float64 array of row, col, z, I_G of one frame, in A7 order."""
    a, b = centres["start"][frame], centres["start"][frame + 1]
    return np.column_stack([centres[k][a:b].astype(np.float64) for k in ("row", "col", "z", "I_G")])


def _overlay_figure(cfg: dict, manifest: pd.DataFrame, centres: dict, path: Path) -> None:
    """Nine deterministic frames (three per angle): windowed dataMeas with the A7 centres."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w = cfg["data"]["log_window"]
    fig, axes = plt.subplots(3, 3, figsize=(13, 13))
    for i, alpha in enumerate(cfg["data"]["angles_mrad"]):
        rows = manifest[manifest["alpha_mrad"] == alpha]
        for j, depth in enumerate((1, 9, 21)):
            sub = rows[rows["depth_index"] == depth]
            row = sub.iloc[(len(sub) // 3) * j + 5]
            with h5py.File(cfg["machine"]["data_root"] / row["relpath"], "r") as h:
                meas = h["dataMeas"][:, :, depth]
            pts = frame_centres(centres, int(row["frame"]))
            ax = axes[i, j]
            ax.imshow(log_window(meas, w["offset"], w["ceiling"]), cmap="gray", vmin=0, vmax=1)
            ax.scatter(pts[:, 1], pts[:, 0], s=14, facecolors="none", edgecolors="cyan", linewidths=0.5)
            ax.set_title(f"{row['crystal'][:8]}  {alpha:g} mrad  {int(row['thickness_A'])} A  {len(pts)} centres",
                         fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("dataMeas (log window) with A7 reference centres (cyan)")
    fig.tight_layout()
    with core.atomic_path(path) as tmp:
        fig.savefig(tmp, dpi=110, format="png")
    plt.close(fig)
