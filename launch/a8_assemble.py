#!/usr/bin/env python
"""A8 labels, stage 2: frame-level labels, unresolved sites, loss masks and the audit against A7.

    python launch/a8_assemble.py            (Spotiflow environment; CPU only; needs the site lists of launch/a8_sites.py)

For every eligible TRAINING and VALIDATION frame (the frame ids of the study's manifest; the test frames are not built):

* peaks:       sites of class 2 that are eligible for the frame's angle (radius from (128, 128) above the beam radius
               3.540 / 6.079 / 11.159 px, at least 2 px from the border) -> ``centres.npz`` (same layout as A7's file);
* unresolved:  sites of class 1 with the same eligibility -> ``unresolved.npz``;
* loss mask:   pixels whose nearest eligible site is an unresolved site within 2 px (a peak at the same distance wins)
               -> ``ignore.npy`` (bit-packed like A7's); the geometry mask is applied by the data loader as before.

Also ``audit_frames.parquet`` (one row per frame: A7 and A8 counts, kept / added / removed labels, coordinate shifts,
masked pixels) and ``labels.json`` (version, settings, hashes, counts, every excluded or empty case). Nothing of the A7
labels is changed; they are only read for the comparison.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from bragg_spotiflow import a8, cache, core, split  # noqa: E402

VERSION = "a8-v1"
IGNORE_RADIUS = 2.0
A7_MATCH = 0.75                       # px: an A7 label and an A8 peak are the same site (the label studies' radius)
cfg = core.load_config("ec2")
runs = cfg["machine"]["runs"]
A8 = runs / "labels_a8_v1"
man = split.load_manifest(cfg)
t0 = time.time()

# the manifest the site generator used must be this manifest
csv = pd.read_csv(A8 / "generator" / "manifest.csv")
for col in ("frame", "crystal", "relpath", "alpha_mrad", "depth_index", "split", "eligible", "file_sha256"):
    assert (csv[col].to_numpy() == man[col].to_numpy()).all(), f"generator manifest differs from the study manifest in {col}"
R_BEAM = {a: cache.beam_radius_px(a) for a in (1.0, 2.0, 4.0)}
assert all(abs(R_BEAM[a] - r) < 5e-4 for a, r in zip((1.0, 2.0, 4.0), (3.540, 6.079, 11.159))), R_BEAM
settings = json.loads((A8 / "generator" / "code" / "settings.json").read_text())
assert float(settings["scoring"]["ignore_radius_px"]) == IGNORE_RADIUS

dev = man[man["split"].isin(["train", "val"])]
build = dev[dev["eligible"]]
n = len(man)
with np.load(runs / "labels" / "centres.npz") as _a7:                 # read once: an open npz file reloads an array at every access
    a7 = {k: _a7[k] for k in ("start", "row", "col")}
a7_ignore = np.load(runs / "labels" / "ignore.npy", mmap_mode="r")
yy, xx = np.mgrid[:256, :256]
geometry = {a: cache.geometry_mask(a) for a in R_BEAM}
loss_mask = lambda peaks, unres: a8.ignore_mask(peaks, unres, IGNORE_RADIUS)        # noqa: E731


peak_rows = {k: [] for k in ("row", "col", "z", "I_G")}
unres_rows = {k: [] for k in ("row", "col", "z", "shoulder")}
n_peak, n_unres = np.zeros(n, np.int64), np.zeros(n, np.int64)
built = np.zeros(n, bool)
ignore = np.zeros((n, 8192), np.uint8)
audit, cases, files_used = [], [], []
generator_seconds = 0.0
crystals = sorted(dev["crystal"].unique())
for k, crystal in enumerate(crystals):
    g = dev[dev["crystal"] == crystal].sort_values("frame")
    path = A8 / "sites" / f"{crystal}.npz"
    if not path.exists():
        failed = A8 / "sites" / f"{crystal}.failed.json"
        raise SystemExit(f"A8 site list of crystal {crystal} is missing" + (f": {failed.read_text()}" if failed.exists() else ""))
    with np.load(path) as _z:
        z = {k: _z[k] for k in _z.files}
    meta = json.loads(str(z["meta"]))
    assert meta["relpaths"] == g.drop_duplicates("relpath").sort_values("alpha_mrad")["relpath"].tolist()
    files_used += meta["relpaths"]
    generator_seconds += meta["seconds"]
    depth, row, col = z["depth"], z["row"], z["col"]
    rad = np.hypot(row - 128, col - 128)
    edge = np.minimum.reduce([row, col, 255 - row, 255 - col])
    for d in meta["per_depth"]:
        if d["zero_planes"]:
            cases.append({"crystal": crystal, "thickness_A": 20 * (d["depth_index"] + 1), "case": f"dataPots plane all zero in {d['zero_planes']} of 3 files: no labels"})
        if d["score_mismatch"]:
            cases.append({"crystal": crystal, "thickness_A": 20 * (d["depth_index"] + 1), "case": f"{d['score_mismatch']} ring scores differ from A7's candidate scores"})
    for r in g.itertuples():
        f, a = int(r.frame), float(r.alpha_mrad)
        on = (depth == r.depth_index) & (rad > R_BEAM[a]) & (edge >= 2)
        pk, un = on & (z["cls"] == 2), on & (z["cls"] == 1)
        peaks, unres = np.column_stack([row[pk], col[pk]]), np.column_stack([row[un], col[un]])
        mask = loss_mask(peaks, unres)
        lo, hi = a7["start"][f], a7["start"][f + 1]
        old = np.column_stack([a7["row"][lo:hi], a7["col"][lo:hi]]).astype(np.float64)
        rec = {"frame": f, "crystal": crystal, "split": r.split, "alpha_mrad": a, "thickness_A": int(r.thickness_A), "eligible": bool(r.eligible),
               "a7_labels": int(len(old)), "a8_peaks": int(pk.sum()), "a8_unresolved": int(un.sum()), "a8_unresolved_by_prominence": int((un & (z["z"] >= 5)).sum()),
               "a8_masked_px": int((mask & geometry[a]).sum()), "a7_masked_px": int((np.unpackbits(np.asarray(a7_ignore[f])).reshape(256, 256).astype(bool) & geometry[a]).sum()),
               "geometry_px": int(geometry[a].sum())}
        if len(old) and len(peaks):
            dist, idx = cKDTree(peaks).query(old)
            kept = dist <= A7_MATCH
            rec |= {"kept": int(kept.sum()), "removed": int((~kept).sum()), "added": int(len(peaks) - len(np.unique(idx[kept]))),
                    "shift_median_px": float(np.median(dist[kept])) if kept.any() else np.nan, "shift_p95_px": float(np.percentile(dist[kept], 95)) if kept.any() else np.nan,
                    "shift_max_px": float(dist[kept].max()) if kept.any() else np.nan,
                    "removed_now_unresolved": int((cKDTree(unres).query(old[~kept])[0] <= A7_MATCH).sum()) if len(unres) and (~kept).any() else 0}
        else:
            rec |= {"kept": 0, "removed": int(len(old)), "added": int(len(peaks)), "shift_median_px": np.nan, "shift_p95_px": np.nan, "shift_max_px": np.nan,
                    "removed_now_unresolved": 0}
        if len(peaks) > 1:
            nn = cKDTree(peaks).query(peaks, k=2)[0][:, 1]
            rec |= {"a8_nn_median_px": float(np.median(nn)), "a8_peaks_under_3px": int((nn < 3).sum())}
        else:
            rec |= {"a8_nn_median_px": np.nan, "a8_peaks_under_3px": 0}
        audit.append(rec)
        if not r.eligible:                                       # excluded by the study (reported, not built)
            continue
        built[f] = True
        n_peak[f], n_unres[f] = pk.sum(), un.sum()
        for key, v in (("row", row[pk]), ("col", col[pk]), ("z", z["z"][pk]), ("I_G", z["ig"][pk])):
            peak_rows[key].append(v)
        for key, v in (("row", row[un]), ("col", col[un]), ("z", z["z"][un]), ("shoulder", z["z"][un] >= 5)):
            unres_rows[key].append(v)
        ignore[f] = np.packbits(mask)
    if (k + 1) % 40 == 0:
        print(f"[{time.time() - t0:5.0f} s] {k + 1} / {len(crystals)} crystals", flush=True)

assert built.sum() == len(build) and (built[build["frame"].to_numpy()]).all(), "not every eligible training and validation frame was built"
start_p, start_u = np.r_[0, np.cumsum(n_peak)], np.r_[0, np.cumsum(n_unres)]
np.savez(A8 / "centres.npz", start=start_p, row=np.concatenate(peak_rows["row"]).astype(np.float32), col=np.concatenate(peak_rows["col"]).astype(np.float32),
         z=np.minimum(np.concatenate(peak_rows["z"]), 3e38).astype(np.float32), I_G=np.concatenate(peak_rows["I_G"]).astype(np.float32))
np.savez(A8 / "unresolved.npz", start=start_u, row=np.concatenate(unres_rows["row"]).astype(np.float32), col=np.concatenate(unres_rows["col"]).astype(np.float32),
         z=np.concatenate(unres_rows["z"]).astype(np.float32), shoulder=np.concatenate(unres_rows["shoulder"]).astype(bool))
np.save(A8 / "ignore.npy", ignore)
np.save(A8 / "built.npy", built)
audit = pd.DataFrame(audit)
audit.to_parquet(A8 / "audit_frames.parquet")

excluded = dev[~dev["eligible"]]
b = audit[audit["eligible"]]
summary = {
    "version": VERSION, "time": core.utc_now(), "rule": "label study v2, section 8 (A8 with the prominence test)",
    "settings": {"label_cutoff": settings["label_cutoff"], "unresolved_from": settings["unresolved_from"], "prominence": {k: settings["prominence"][k] for k in ("within_px", "min_dip")},
                 "candidate_spacing_px": 1, "smoothing_px": 0.5, "border_px": 2, "beam_radius_px": {f"{a:g}": R_BEAM[a] for a in R_BEAM}, "ignore_radius_px": IGNORE_RADIUS,
                 "match_radius_px": float(settings["scoring"]["match_radius_px"]), "a7_same_site_px": A7_MATCH},
    "generator": {"reference_commit": "PeymanAudioML/datapots-label-study 411df25 (followup_v2/code)", "builder_commit": core.git_commit(),
                  "files_sha256": {p.name: core.sha256_file(p) for p in sorted((A8 / "generator" / "code").glob("*.*"))} |
                                  {"a8_sites.py": core.sha256_file(Path(__file__).with_name("a8_sites.py")), "a8_assemble.py": core.sha256_file(Path(__file__)),
                                   "a7 code": core.sha256_file(Path(settings["a7_code"]))},
                  "cpu_seconds_sites": round(generator_seconds, 1)},
    "inputs": {"data_root": str(cfg["machine"]["data_root"]), "manifest_sha256": core.sha256_file(runs / "split" / "manifest.parquet"),
               "split_sha256": core.read_json(runs / "split" / "split.json")["split_sha256"], "files_read": len(files_used),
               "files_read_sha256_of_list": hashlib.sha256("\n".join(sorted(files_used)).encode()).hexdigest(), "arrays_read": ["dataPots", "qx", "qy", "thicknesses"],
               "test_split": "not opened: no file of a test crystal was read; test frames have no A8 labels"},
    "frames": {"built": int(built.sum()), "train": int((b["split"] == "train").sum()), "val": int((b["split"] == "val").sum()),
               "train_crystals": int(b[b["split"] == "train"]["crystal"].nunique()), "val_crystals": int(b[b["split"] == "val"]["crystal"].nunique()),
               "built_frame_ids_sha256": hashlib.sha256(np.flatnonzero(built).astype(np.int64).tobytes()).hexdigest(),
               "not_built": {"test": int((man["split"] == "test").sum()), "excluded_training_or_validation": int(len(excluded))},
               "excluded": [{"crystal": c, "frames": int(len(g)), "reason": g["exclusion"].iloc[0]} for c, g in excluded.groupby("crystal")],
               "frames_without_a_peak": int((b["a8_peaks"] == 0).sum())},
    "cases": cases,
    "counts": {"peaks": int(n_peak.sum()), "unresolved": int(n_unres.sum()), "peaks_per_frame": float(b["a8_peaks"].mean()), "unresolved_per_frame": float(b["a8_unresolved"].mean()),
               "a7_labels_per_frame": float(b["a7_labels"].mean())},
    "files": {p: core.sha256_file(A8 / p) for p in ("centres.npz", "unresolved.npz", "ignore.npy", "built.npy")},
}
summary["digest"] = hashlib.sha256(json.dumps(summary["files"], sort_keys=True).encode()).hexdigest()
core.write_json(A8 / "labels.json", summary)
print(json.dumps({k: summary[k] for k in ("frames", "counts", "digest")}, indent=1)[:2500])
print(f"cases: {len(cases)}; done in {time.time() - t0:.0f} s")
