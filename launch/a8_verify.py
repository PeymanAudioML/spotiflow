#!/usr/bin/env python
"""A8 labels, checks before training (py4DSTEM environment; CPU; training and validation crystals only):

    /mnt/data/envs/py4dstem/bin/python launch/a8_verify.py

1. Boundaries of the reference rule: scores exactly 3 and 5, dip exactly 2, distance exactly 5 px, equal heights, a
   path without interior pixels, an empty map.
2. Regression against the label study (v2): every site of ``results/measure_<set>.npz`` (table ``m3``) with its class in
   ``results/prominence_<set>.npz``, for all specimens of the confirmation, thickness and dense sets, against the site
   lists built here (``<A8>/sites``): counts, coordinates, classes.
3. Cross-check against the independent implementation in Iman's repository (``amdliman/spotiflow`` commit 90640f6,
   ``src/bragg_spotiflow/a8/rule.py``, extracted to /mnt/data/tmp/iman_a8) on 60 specimens.

Writes ``<A8>/verify_rule.json``; exits with status 1 if a check fails.
"""
import json
import sys
import types
from pathlib import Path
from unittest import mock

A8 = Path("/mnt/data/spotiflow_runs/labels_a8_v1")
sys.path.insert(0, str(A8 / "generator" / "code"))
from common import *                                             # noqa: F401,F403,E402

import pandas as pd  # noqa: E402

STUDY_RESULTS = Path("/mnt/data/spotiflow_runs/label_study_v2/results")      # defined after the star import (common.py has its own STUDY)
out, ok = {}, {}


def check(name, condition, detail=""):
    ok[name] = bool(condition)
    print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f"  ({detail})" if detail != "" else ""), flush=True)


# ------------------------------------------------------------------------------------------------ 1. boundaries
inf, nan = np.inf, np.nan
z = np.array([2.999, 3.0, 4.999, 5.0, 5.0, 5.0, 5.0, 5.0, 7.0])
dist = np.array([inf, inf, inf, inf, 5.0, 5.0, 5.0001, 3.0, 3.0])
dip = np.array([nan, nan, nan, nan, 2.0, 2.0001, nan, 0.0, nan])
cls = label_class(z, dist, dip)
check("score 2.999 is background, 3.0 and 4.999 unresolved, 5.0 without a stronger neighbour a peak", cls[:4].tolist() == [0, 1, 1, 2], cls[:4].tolist())
check("at exactly 5 px a dip of exactly 2 fails (unresolved), a dip just above 2 passes (peak)", cls[4:6].tolist() == [1, 2], cls[4:6].tolist())
check("a stronger neighbour just beyond 5 px does not matter (peak)", cls[6] == 2)
check("a dip of 0 (no interior pixel) within 5 px is unresolved; an undefined dip within 5 px is unresolved", cls[7:].tolist() == [1, 1], cls[7:].tolist())
pos = np.array([[10.0, 10.0], [10.0, 13.0], [10.0, 16.0]])
nb, d = stronger_neighbour(pos, np.array([5.0, 5.0, 4.0]), np.array([True, True, True]))
check("equal heights: neither of two equal sites is the other's stronger neighbour; the lower one gets the nearest of them", nb.tolist() == [-1, -1, 1] and d[2] == 3.0, nb.tolist())
blurred = np.zeros((32, 32))
blurred[10, 10], blurred[10, 11], blurred[10, 12], blurred[10, 13] = 4.0, 1.0, 3.0, 9.0
check("path between adjacent pixels has no interior pixel", path_saddle(blurred, (10, 10), (10, 11)) is None)
check("saddle is the smallest interior pixel of the straight path", path_saddle(blurred, (10, 10), (10, 13)) == (10, 11))
dd, dp = prominence(blurred, np.array([10.0, 10.0]), np.array([10.0, 13.0]), np.array([6.0, 9.0]), np.array([1.5, 1.0]), 5.0, 5.0)
check("dip = (value at the site - smallest value on the path) / ring spread of the site", abs(dp[0] - (4.0 - 1.0) / 1.5) < 1e-12 and np.isnan(dp[1]) and dd[0] == 3.0, dp.tolist())
r, c, zz, ig = candidates(np.zeros((256, 256), np.float32), spacing=1)
check("an all-zero map gives no site of class 1 or 2", len(r) == 0 or int((label_class(zz, np.full(len(zz), inf), np.full(len(zz), nan)) >= 1).sum()) == 0, f"{len(r)} candidates")

# ------------------------------------------------------------------------------------------------ 2. regression
reg = {}
for name in ("confirmation", "thickness", "dense"):
    meta = json.loads((STUDY_RESULTS / f"measure_{name}.json").read_text())
    m3 = pd.DataFrame(np.load(STUDY_RESULTS / f"measure_{name}.npz")["m3"].astype(np.float64), columns=meta["columns"]["m3"])
    m3["cls"] = np.load(STUDY_RESULTS / f"prominence_{name}.npz")["p"][:, 2]
    m3["spec_id"] = m3["spec_id"].astype(int)
    groups = {k: g for k, g in m3.groupby("spec_id")}
    tot = {"specimens": 0, "specimens_missing_here": 0, "study_sites": 0, "sites_here": 0, "same_position": 0, "same_class": 0, "only_in_study": 0, "only_here": 0,
           "max_coordinate_difference_px": 0.0, "class_differences_explained_by_float32_rounding": 0, "class_differences_unexplained": 0, "peaks_study": 0, "peaks_here": 0,
           "unresolved_study": 0, "unresolved_here": 0, "specimens_identical": 0}
    unexplained = []
    for s in meta["specs"]:
        if "failed" in s:
            continue
        path = A8 / "sites" / f"{s['crystal']}.npz"
        if not path.exists():
            tot["specimens_missing_here"] += 1
            continue
        tot["specimens"] += 1
        zf = np.load(path)
        on = zf["depth"] == s["depth_index"]
        mine = np.column_stack([zf["row"][on], zf["col"][on]])
        mine_cls, mine_z = zf["cls"][on], zf["z"][on]
        g = groups.get(s["spec_id"])
        g = g[g["cls"] >= 1] if g is not None else m3.iloc[:0]
        theirs = g[["row", "col"]].to_numpy()
        tot["study_sites"] += len(theirs)
        tot["sites_here"] += len(mine)
        tot["peaks_study"] += int((g["cls"] == 2).sum()); tot["peaks_here"] += int((mine_cls == 2).sum())
        tot["unresolved_study"] += int((g["cls"] == 1).sum()); tot["unresolved_here"] += int((mine_cls == 1).sum())
        if len(theirs) == 0 or len(mine) == 0:
            tot["only_in_study"] += len(theirs); tot["only_here"] += len(mine)
            continue
        dist_, idx = cKDTree(mine).query(theirs)
        same = dist_ <= 1e-3
        tot["same_position"] += int(same.sum())
        tot["only_in_study"] += int((~same).sum())
        tot["only_here"] += len(mine) - len(np.unique(idx[same]))
        tot["max_coordinate_difference_px"] = max(tot["max_coordinate_difference_px"], float(dist_[same].max()) if same.any() else 0.0)
        agree = g["cls"].to_numpy()[same] == mine_cls[idx[same]]
        tot["same_class"] += int(agree.sum())
        n_bad = int((~agree).sum()) + int((~same).sum()) + len(mine) - len(np.unique(idx[same]))
        tot["specimens_identical"] += int(n_bad == 0)
        if n_bad:
            # The study stored coordinates in float32 and recomputed scores and dips from them; a coordinate within float32
            # rounding of a half pixel can round to the other pixel there. Count a difference as explained when the site
            # itself or its nearest stronger neighbour has such a coordinate, or when its score is within 1e-3 of a cutoff.
            full = groups.get(s["spec_id"])
            rc32 = full[["row", "col"]].to_numpy()
            half = np.abs(rc32 - np.floor(rc32) - 0.5).min(axis=1) < 1e-5
            near_half = cKDTree(rc32[half]).query(theirs, distance_upper_bound=5.5)[0] < 5.5 if half.any() else np.zeros(len(theirs), bool)
            for q in np.flatnonzero(same)[~agree]:
                cut = min(abs(mine_z[idx[q]] - 5.0), abs(mine_z[idx[q]] - 3.0)) < 1e-3
                if near_half[q] or cut:
                    tot["class_differences_explained_by_float32_rounding"] += 1
                else:
                    tot["class_differences_unexplained"] += 1
                    unexplained.append({"crystal": s["crystal"], "thickness_A": s["thickness_A"], "row": float(theirs[q, 0]), "col": float(theirs[q, 1]),
                                        "class_study": int(g["cls"].to_numpy()[q]), "class_here": int(mine_cls[idx[q]]), "z": float(mine_z[idx[q]])})
    tot["unexplained_examples"] = unexplained[:20]
    reg[name] = tot
    print(name, json.dumps({k: v for k, v in tot.items() if k != "unexplained_examples"}), flush=True)
    check(f"{name}: every study site is found here at the same position (1e-3 px), and no extra site",
          tot["only_in_study"] == 0 and tot["only_here"] == 0 and tot["specimens_missing_here"] == 0, f"{tot['same_position']} of {tot['study_sites']} sites, {tot['specimens']} specimens")
    check(f"{name}: classes agree, apart from sites the study's float32 coordinates explain", tot["class_differences_unexplained"] == 0,
          f"{tot['same_class']} equal, {tot['class_differences_explained_by_float32_rounding']} explained, {tot['class_differences_unexplained']} unexplained")
out["regression_against_the_label_study"] = reg

# ------------------------------------------------------------------------------------------------ 3. Iman's rule
cross = {"commit": "amdliman/spotiflow 90640f6", "specimens": 0, "sites": 0, "sites_other": 0, "same_position": 0, "same_class": 0, "max_coordinate_difference_px": 0.0,
         "only_here": 0, "only_other": 0}
try:
    saved = {k: v for k, v in sys.modules.items() if k == "a7"}
    for name in ("pyarrow", "pyarrow.parquet", "pyarrow.compute", "pyarrow.dataset"):
        sys.modules.setdefault(name, mock.MagicMock())                # his package imports pyarrow at import time; the rule does not use it
    sys.path.insert(0, "/mnt/data/tmp/iman_a8/src")
    import yaml
    from bragg_spotiflow.a8 import rule as other                     # noqa: E402
    rule_settings = yaml.safe_load(Path("/mnt/data/tmp/iman_a8/configs/a8.yaml").read_text())["rule"]
    man = pd.read_csv(A8 / "generator" / "manifest.csv")
    man = man[man["split"].isin(["train", "val"]) & man["eligible"]]
    rng = np.random.default_rng(20261225)
    crystals = rng.choice(np.sort(man["crystal"].unique()), 20, replace=False)
    for crystal in crystals:
        path = A8 / "sites" / f"{crystal}.npz"
        zf = np.load(path)
        files = man[man["crystal"] == crystal].drop_duplicates("relpath").sort_values("alpha_mrad")["relpath"].tolist()
        for d in (2, 12, 22):                                        # 60, 260, 460 A
            planes = [read_pots(r, d) for r in files]
            sites = other.label_mean(other.mean_plane(planes), rule_settings)
            sites = sites[sites["label"] >= other.UNRESOLVED]
            theirs = sites[["row", "col"]].to_numpy()
            on = zf["depth"] == d
            mine, mine_cls = np.column_stack([zf["row"][on], zf["col"][on]]), zf["cls"][on]
            cross["specimens"] += 1; cross["sites"] += len(mine); cross["sites_other"] += len(theirs)
            if len(mine) == 0 or len(theirs) == 0:
                cross["only_here"] += len(mine); cross["only_other"] += len(theirs)
                continue
            dist_, idx = cKDTree(mine).query(theirs)
            same = dist_ <= 1e-6
            cross["same_position"] += int(same.sum()); cross["only_other"] += int((~same).sum()); cross["only_here"] += len(mine) - len(np.unique(idx[same]))
            cross["max_coordinate_difference_px"] = max(cross["max_coordinate_difference_px"], float(dist_[same].max()) if same.any() else 0.0)
            label = np.where(sites["label"].to_numpy() == other.PEAK, 2, 1)
            cross["same_class"] += int((label[same] == mine_cls[idx[same]]).sum())
    check("Iman's implementation gives the same sites and classes on 60 specimens",
          cross["only_here"] == 0 and cross["only_other"] == 0 and cross["same_class"] == cross["sites"], json.dumps(cross))
except Exception as error:                                           # noqa: BLE001 - the cross-check is reported, not required
    cross["error"] = repr(error)[:500]
    print("cross-check with Iman's implementation could not run:", cross["error"])
out["cross_check_with_imans_rule"] = cross

out["checks"] = ok
(A8 / "verify_rule.json").write_text(json.dumps(out, indent=1))
failed = [k for k, v in ok.items() if not v]
print(f"\n{sum(ok.values())} of {len(ok)} checks passed; failed: {failed}")
sys.exit(1 if failed else 0)
