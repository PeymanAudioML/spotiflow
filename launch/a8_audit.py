#!/usr/bin/env python
"""Label audit of A8 against A7 (CPU; training and validation frames only; nothing is changed).

    python launch/a8_audit.py

Reads ``<runs>/labels_a8_v1`` (``audit_frames.parquet``, ``labels.json``, site lists) and the A7 labels, writes
``<runs>/labels_a8_v1/audit.json`` and the overlay figures ``fig_audit_<case>.png`` (sparse, dense, overlapping and
20 to 60 A frames; potential map and diffraction image side by side).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import h5py  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from bragg_spotiflow import cache, core, split  # noqa: E402
from bragg_spotiflow.audit import log_window  # noqa: E402

cfg = core.load_config("ec2")
runs = cfg["machine"]["runs"]
A8 = runs / "labels_a8_v1"
man = split.load_manifest(cfg).set_index("frame")
audit = pd.read_parquet(A8 / "audit_frames.parquet")
info = core.read_json(A8 / "labels.json")
b = audit[audit["eligible"]].copy()
b["band"] = pd.cut(b["thickness_A"], [0, 60, 100, 300, 500], labels=["20 to 60 A", "80 to 100 A", "120 to 300 A", "320 to 500 A"])
b["density"] = pd.cut(b["a8_nn_median_px"], [0, 5, 8, 1e9], labels=["dense (neighbours under 5 px)", "medium (5 to 8 px)", "sparse (over 8 px)"])


def summ(g):
    px = g["geometry_px"].sum()
    return {"frames": int(len(g)), "crystals": int(g["crystal"].nunique()), "a7_labels_per_frame": float(g["a7_labels"].mean()), "a8_peaks_per_frame": float(g["a8_peaks"].mean()),
            "change_percent": float(100 * (g["a8_peaks"].sum() / max(g["a7_labels"].sum(), 1) - 1)),
            "kept_per_frame": float(g["kept"].mean()), "added_per_frame": float(g["added"].mean()), "removed_per_frame": float(g["removed"].mean()),
            "removed_now_unresolved_per_frame": float(g["removed_now_unresolved"].mean()), "removed_share_of_a7": float(g["removed"].sum() / max(g["a7_labels"].sum(), 1)),
            "added_share_of_a8": float(g["added"].sum() / max(g["a8_peaks"].sum(), 1)),
            "shift_of_kept_labels_px": {"median_of_frame_medians": float(g["shift_median_px"].median()), "median_of_frame_p95": float(g["shift_p95_px"].median()),
                                        "largest": float(g["shift_max_px"].max())},
            "unresolved_per_frame": float(g["a8_unresolved"].mean()), "unresolved_by_prominence_per_frame": float(g["a8_unresolved_by_prominence"].mean()),
            "unresolved_per_100_peaks": float(100 * g["a8_unresolved"].sum() / max(g["a8_peaks"].sum(), 1)),
            "masked_share_a8": float(g["a8_masked_px"].sum() / px), "masked_share_a7": float(g["a7_masked_px"].sum() / px),
            "masked_px_per_frame_a8": float(g["a8_masked_px"].mean()), "masked_px_per_frame_a7": float(g["a7_masked_px"].mean()),
            "masked_share_a8_frame_p95_max": [float((g["a8_masked_px"] / g["geometry_px"]).quantile(0.95)), float((g["a8_masked_px"] / g["geometry_px"]).max())],
            "peaks_under_3px_from_a neighbour_per_frame".replace(" ", "_"): float(g["a8_peaks_under_3px"].mean()),
            "frames_without_a_peak": int((g["a8_peaks"] == 0).sum()), "frames_with_fewer_than_20_peaks": int((g["a8_peaks"] < 20).sum()),
            "nearest_neighbour_median_px": float(g["a8_nn_median_px"].median())}


out = {"labels": info["version"], "digest": info["digest"], "frames": info["frames"], "cases": info["cases"],
       "all": summ(b), "by_split": {k: summ(g) for k, g in b.groupby("split")}, "by_angle": {f"{k:g} mrad": summ(g) for k, g in b.groupby("alpha_mrad")},
       "by_thickness_band": {str(k): summ(g) for k, g in b.groupby("band", observed=True)}, "by_thickness": {int(k): summ(g) for k, g in b.groupby("thickness_A")},
       "by_density": {str(k): summ(g) for k, g in b.groupby("density", observed=True)},
       "by_angle_and_band": {f"{a:g} mrad, {t}": summ(g) for (a, t), g in b.groupby(["alpha_mrad", "band"], observed=True)}}
ex = audit[~audit["eligible"]]
out["excluded_frames_what_a8_would_give"] = {c: {"frames": int(len(g)), "a7_labels_per_frame": float(g["a7_labels"].mean()), "a8_peaks_per_frame": float(g["a8_peaks"].mean()),
                                                 "a8_unresolved_per_frame": float(g["a8_unresolved"].mean()), "a8_masked_share": float(g["a8_masked_px"].sum() / g["geometry_px"].sum())}
                                             for c, g in ex.groupby("crystal")}
per_crystal = b.groupby("crystal").agg(a7=("a7_labels", "mean"), a8=("a8_peaks", "mean"), unresolved=("a8_unresolved", "mean"), nn=("a8_nn_median_px", "median"),
                                       masked=("a8_masked_px", "mean"), split=("split", "first"))
per_crystal["ratio"] = per_crystal["a8"] / per_crystal["a7"].clip(lower=1)
out["per_crystal"] = {"ratio_a8_to_a7": {q: float(per_crystal["ratio"].quantile(float(q))) for q in ("0.05", "0.25", "0.5", "0.75", "0.95")},
                      "crystals_with_fewer_a8_peaks_than_a7_labels": int((per_crystal["ratio"] < 1).sum()),
                      "largest_gains": per_crystal.sort_values("ratio", ascending=False).head(5)[["a7", "a8", "ratio"]].round(2).reset_index().to_dict("records")}
core.write_json(A8 / "audit.json", out)
print(json.dumps({k: out[k] for k in ("all", "by_angle")}, indent=1)[:3500])

# ---------------------------------------------------------------------------------------------------------- figures
val = b[b["split"] == "val"]
mid = val[val["thickness_A"] == 200]


def pick(frame_table, column, quantile):
    t = frame_table.dropna(subset=[column]).sort_values(column)
    return int(t.iloc[int(quantile * (len(t) - 1))]["frame"])


thin_crystal = val[val["thickness_A"] == 20].sort_values("a8_peaks").iloc[len(val[val["thickness_A"] == 20]) // 2]["crystal"]
cases = {"sparse": [pick(mid[mid["alpha_mrad"] == 1.0], "a8_nn_median_px", 0.95), pick(mid[mid["alpha_mrad"] == 2.0], "a8_nn_median_px", 0.95)],
         "dense": [pick(mid[mid["alpha_mrad"] == 1.0], "a8_nn_median_px", 0.05), pick(mid[mid["alpha_mrad"] == 2.0], "a8_nn_median_px", 0.05)],
         "overlapping": [pick(mid[mid["alpha_mrad"] == 4.0], "a8_nn_median_px", 0.5), pick(val[(val["alpha_mrad"] == 4.0) & (val["thickness_A"] == 400)], "a8_nn_median_px", 0.25)],
         "thin_20_to_60A": [int(val[(val["crystal"] == thin_crystal) & (val["alpha_mrad"] == 2.0) & (val["thickness_A"] == t)]["frame"].iloc[0]) for t in (20, 40, 60)]}
with np.load(runs / "labels" / "centres.npz") as _f:
    a7 = {k: _f[k] for k in _f.files}
with np.load(A8 / "centres.npz") as _f:
    a8c = {k: _f[k] for k in _f.files}
with np.load(A8 / "unresolved.npz") as _f:
    a8u = {k: _f[k] for k in _f.files}
ignore = np.load(A8 / "ignore.npy", mmap_mode="r")
figures = {}
for case, frames in cases.items():
    fig, axes = plt.subplots(len(frames), 4, figsize=(21, 5.4 * len(frames)), squeeze=False)
    for i, f in enumerate(frames):
        r = man.loc[f]
        files = man[(man["crystal"] == r["crystal"])].drop_duplicates("relpath").sort_values("alpha_mrad")["relpath"].tolist()
        with h5py.File(cfg["machine"]["data_root"] / r["relpath"], "r") as h:
            meas = h["dataMeas"][:, :, int(r["depth_index"])]
        pots = 0.0
        for p in files:
            with h5py.File(cfg["machine"]["data_root"] / p, "r") as h:
                pots = pots + h["dataPots"][:, :, int(r["depth_index"])].astype(np.float64) / 3
        old = np.column_stack([a7["row"][a7["start"][f]:a7["start"][f + 1]], a7["col"][a7["start"][f]:a7["start"][f + 1]]])
        new = np.column_stack([a8c["row"][a8c["start"][f]:a8c["start"][f + 1]], a8c["col"][a8c["start"][f]:a8c["start"][f + 1]]])
        us = slice(a8u["start"][f], a8u["start"][f + 1])
        unres, shoulder = np.column_stack([a8u["row"][us], a8u["col"][us]]), a8u["shoulder"][us]
        in_a7 = cKDTree(old).query(new)[0] <= 0.75 if len(old) and len(new) else np.zeros(len(new), bool)
        lost = cKDTree(new).query(old)[0] > 0.75 if len(old) and len(new) else np.ones(len(old), bool)
        masked = np.unpackbits(np.asarray(ignore[f])).reshape(256, 256).astype(bool) & cache.geometry_mask(float(r["alpha_mrad"]))
        # zoom: the 72 x 72 px window off the centre with the most sites
        best, win = -1, (92, 164, 150, 222)
        for r0 in range(20, 170, 24):
            for c0 in range(20, 170, 24):
                if np.hypot(r0 + 36 - 128, c0 + 36 - 128) < 40:
                    continue
                n = int(((new[:, 0] >= r0) & (new[:, 0] < r0 + 72) & (new[:, 1] >= c0) & (new[:, 1] < c0 + 72)).sum()) + 2 * int(
                    ((unres[:, 0] >= r0) & (unres[:, 0] < r0 + 72) & (unres[:, 1] >= c0) & (unres[:, 1] < c0 + 72)).sum()) if len(new) else 0
                if n > best:
                    best, win = n, (r0, r0 + 72, c0, c0 + 72)
        images = [("mean of the three dataPots maps (log scale)", np.log10(np.maximum(pots, 1e-3)), "viridis"),
                  ("diffraction image the model sees (log window)", log_window(meas, cfg["data"]["log_window"]["offset"], cfg["data"]["log_window"]["ceiling"]), "gray")]
        for j, (title, img, cmap) in enumerate(images):
            for z, ax in enumerate((axes[i, 2 * j], axes[i, 2 * j + 1])):
                ax.imshow(img, cmap=cmap, vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.8))
                size = 9 if z == 0 else 46
                lw = 0.4 if z == 0 else 0.9
                if z == 1:
                    yy, xx = np.nonzero(masked)
                    ax.scatter(xx, yy, s=10, marker="s", color="white", alpha=0.28, linewidths=0)
                ax.scatter(new[in_a7, 1], new[in_a7, 0], s=size, facecolors="none", edgecolors="lime", linewidths=lw)
                ax.scatter(new[~in_a7, 1], new[~in_a7, 0], s=size, facecolors="none", edgecolors="orange", linewidths=lw)
                ax.scatter(unres[~shoulder, 1], unres[~shoulder, 0], s=size * 0.6, marker="x", color="silver", linewidths=lw)
                ax.scatter(unres[shoulder, 1], unres[shoulder, 0], s=size * 0.6, marker="x", color="magenta", linewidths=lw)
                ax.scatter(old[lost, 1], old[lost, 0], s=size, marker="s", facecolors="none", edgecolors="red", linewidths=lw)
                if z == 0:
                    ax.plot([win[2], win[3], win[3], win[2], win[2]], [win[0], win[0], win[1], win[1], win[0]], color="yellow", lw=0.8)
                    ax.set_title(f"{title}\nframe {f}, {r['crystal'][:8]}, {r['alpha_mrad']:g} mrad, {int(r['thickness_A'])} A: A7 {len(old)}, A8 peaks {len(new)}, unresolved {len(unres)}", fontsize=9)
                    ax.set_xlim(-0.5, 255.5), ax.set_ylim(255.5, -0.5)
                else:
                    ax.set_xlim(win[2] - 0.5, win[3] - 0.5), ax.set_ylim(win[1] - 0.5, win[0] - 0.5)
                    ax.set_title("yellow region magnified; white squares: pixels left out of the loss", fontsize=9)
                ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f"A8 against A7, {case.replace('_', ' ')}. Green circle: A8 peak that is also an A7 label. Orange circle: A8 peak added. Red square: A7 label without an A8 peak. "
                 "Grey cross: unresolved (score 3 to 5). Magenta cross: unresolved (fails the prominence test).", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=3.0)
    path = A8 / f"fig_audit_{case}.png"
    fig.savefig(path, dpi=80)
    plt.close(fig)
    figures[case] = {"file": str(path), "frames": frames}
out["figures"] = figures
core.write_json(A8 / "audit.json", out)
print("figures:", {k: v["frames"] for k, v in figures.items()})
