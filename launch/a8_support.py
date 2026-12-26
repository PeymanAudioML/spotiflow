#!/usr/bin/env python
"""Do the A8 peaks have measurable support in the diffraction image? VALIDATION frames only, CPU, no model.

    python launch/a8_support.py

The labels stay defined by ``dataPots`` alone; this is an analysis of the input ``dataMeas``. For every validation frame
and every A8 peak, unresolved site and control position (random valid positions at least 3 px from every peak and
unresolved site):

* ``contrast``: mean of the linear ``dataMeas`` inside a disk of the frame's calibrated radius R centred on the site,
  minus the mean in the surrounding annulus R to R + 2 px (a disk-shaped matched filter with a local reference);
* ``snr``: the same difference in counts at the study's dose (``evaluate.noise_dose`` electrons per pattern), divided by
  its Poisson standard deviation: (n_in - n_ring A_in / A_ring) / sqrt(n_in + n_ring (A_in / A_ring)^2).

A site has "support" by contrast when its contrast exceeds the 99th percentile of the control positions of its own
frame (1% of sites pass by chance), and by dose when snr >= 5. Peaks are split into those that are also A7 labels
(within 0.75 px) and those A8 added. Writes ``<runs>/a8/support_val.npz`` (per validation peak, in the order of the
evaluation) and ``support_val.json``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import map_coordinates  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from bragg_spotiflow import a8, cache, core, split  # noqa: E402
from bragg_spotiflow import film as F  # noqa: E402

main_cfg = core.load_config("ec2")
cfg = a8.config(main_cfg)
runs = cfg["machine"]["runs"]
man = split.load_manifest(cfg)
val = man[(man["split"] == "val") & man["eligible"]].sort_values("frame")
dose = float(cfg["evaluate"]["noise_dose"])
with np.load(runs / "labels" / "centres.npz") as f:
    peaks = {k: f[k] for k in ("start", "row", "col", "z", "I_G")}
with np.load(runs / "labels" / "unresolved.npz") as f:
    unres = {k: f[k] for k in ("start", "row", "col")}
with np.load(main_cfg["machine"]["runs"] / "labels" / "centres.npz") as f:
    a7 = {k: f[k] for k in ("start", "row", "col")}
yy, xx = np.mgrid[:256, :256]
RAD = np.hypot(yy - 128, xx - 128)
KERNELS = {}
for a in (1.0, 2.0, 4.0):
    R = F.disk_radius_px(a)
    disk, ring = (RAD <= R).astype(np.float64), ((RAD > R) & (RAD <= R + 2)).astype(np.float64)
    KERNELS[a] = (np.conj(np.fft.fft2(np.fft.ifftshift(disk))), np.conj(np.fft.fft2(np.fft.ifftshift(ring))), disk.sum(), ring.sum())
rng = np.random.default_rng(20261226)
out = {k: [] for k in ("contrast", "snr", "support_contrast", "in_a7", "frame_index")}
groups = {k: {"n": 0, "contrast_pass": 0, "snr_pass": 0, "snr_sum": 0.0} for k in ("a7_kept", "added", "unresolved", "control")}
by = {}
auc_num = {"a7_kept": 0.0, "added": 0.0, "unresolved": 0.0}
planes = {}
for i, r in enumerate(val.itertuples()):
    f, a = int(r.frame), float(r.alpha_mrad)
    if r.relpath not in planes:
        planes.clear()
        with h5py.File(cfg["machine"]["data_root"] / r.relpath, "r") as h:
            planes[r.relpath] = (h["dataMeas"][...], float(h["dataProbe"][...].sum()))
    meas, probe_sum = planes[r.relpath]
    img = meas[:, :, int(r.depth_index)].astype(np.float64)
    kd, kr, a_in, a_ring = KERNELS[a]
    ft = np.fft.fft2(img)
    s_in, s_ring = np.real(np.fft.ifft2(ft * kd)), np.real(np.fft.ifft2(ft * kr))
    contrast_map = s_in / a_in - s_ring / a_ring
    n_in, n_ring = dose * s_in / probe_sum, dose * s_ring / probe_sum
    k = a_in / a_ring
    snr_map = (n_in - n_ring * k) / np.sqrt(np.maximum(n_in + n_ring * k * k, 1e-12))
    P = np.column_stack([peaks["row"][peaks["start"][f]:peaks["start"][f + 1]], peaks["col"][peaks["start"][f]:peaks["start"][f + 1]]]).astype(np.float64)
    U = np.column_stack([unres["row"][unres["start"][f]:unres["start"][f + 1]], unres["col"][unres["start"][f]:unres["start"][f + 1]]]).astype(np.float64)
    A = np.column_stack([a7["row"][a7["start"][f]:a7["start"][f + 1]], a7["col"][a7["start"][f]:a7["start"][f + 1]]]).astype(np.float64)
    geo = cache.geometry_mask(a)
    cand = np.column_stack(np.nonzero(geo)).astype(np.float64)
    cand = cand[rng.choice(len(cand), 3000, replace=False)] + rng.uniform(-0.5, 0.5, (3000, 2))
    sites = np.vstack([P, U]) if len(U) else P
    C = cand[cKDTree(sites).query(cand)[0] >= 3.0][:600] if len(sites) else cand[:600]

    def sample(points):
        if len(points) == 0:
            return np.zeros(0), np.zeros(0)
        return (map_coordinates(contrast_map, points.T, order=1, mode="nearest"), map_coordinates(snr_map, points.T, order=1, mode="nearest"))
    (cp, sp), (cu, su), (cc, sc) = sample(P), sample(U), sample(C)
    cut = np.percentile(cc, 99) if len(cc) >= 100 else np.inf
    in_a7 = cKDTree(A).query(P)[0] <= 0.75 if len(A) and len(P) else np.zeros(len(P), bool)
    out["contrast"].append(cp), out["snr"].append(sp), out["support_contrast"].append(cp > cut), out["in_a7"].append(in_a7), out["frame_index"].append(np.full(len(P), i))
    band = "20 to 100 A" if r.thickness_A <= 100 else "120 to 300 A" if r.thickness_A <= 300 else "320 to 500 A"
    for name, c, s in (("a7_kept", cp[in_a7], sp[in_a7]), ("added", cp[~in_a7], sp[~in_a7]), ("unresolved", cu, su), ("control", cc, sc)):
        for key in (name, f"{name} | {a:g} mrad", f"{name} | {band}"):
            g = by.setdefault(key, {"n": 0, "contrast_pass": 0, "snr_pass": 0})
            g["n"] += len(c); g["contrast_pass"] += int((c > cut).sum()); g["snr_pass"] += int((s >= 5).sum())
        if name != "control" and len(c) and len(cc):
            auc_num[name] += float((np.searchsorted(np.sort(cc), c, side="left") / len(cc)).sum())      # share of controls below each site
    if (i + 1) % 300 == 0:
        print(f"{i + 1} / {len(val)} frames", flush=True)
arrays = {k: np.concatenate(v) for k, v in out.items()}
np.savez(cfg["machine"]["runs"] / "support_val.npz", frames=val["frame"].to_numpy(), **arrays)
summary = {"frames": int(len(val)), "dose_electrons_per_pattern": dose, "control_positions": by["control"]["n"],
           "definition": {"contrast": "mean dataMeas in the disk of radius R minus mean in the annulus R to R + 2 px", "support_by_contrast": "above the 99th percentile of the frame's control positions",
                          "support_by_dose": "Poisson signal-to-noise of that difference >= 5 at the study dose"},
           "groups": {k: {"n": v["n"], "share_with_support_by_contrast": v["contrast_pass"] / max(v["n"], 1), "share_with_support_by_dose": v["snr_pass"] / max(v["n"], 1)} for k, v in sorted(by.items())},
           "auc_against_controls": {k: v / max(by[k]["n"], 1) for k, v in auc_num.items()},
           "peaks": int(len(arrays["in_a7"])), "peaks_also_a7": int(arrays["in_a7"].sum()), "peaks_added": int((~arrays["in_a7"]).sum()),
           "time": core.utc_now(), "commit": core.git_commit()}
core.write_json(cfg["machine"]["runs"] / "support_val.json", summary)
for k in ("a7_kept", "added", "unresolved", "control"):
    print(f"{k:<11} n {by[k]['n']:>8}  support by contrast {by[k]['contrast_pass'] / by[k]['n']:.3f}  by dose (snr >= 5) {by[k]['snr_pass'] / by[k]['n']:.3f}" +
          (f"  AUC against controls {summary['auc_against_controls'][k]:.3f}" if k != "control" else ""))
for a in (1.0, 2.0, 4.0):
    print(f"{a:g} mrad: " + "  ".join(f"{k} {by[f'{k} | {a:g} mrad']['contrast_pass'] / max(by[f'{k} | {a:g} mrad']['n'], 1):.3f}/{by[f'{k} | {a:g} mrad']['snr_pass'] / max(by[f'{k} | {a:g} mrad']['n'], 1):.3f}"
                                    for k in ("a7_kept", "added", "unresolved", "control")))
