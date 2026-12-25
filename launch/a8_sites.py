#!/usr/bin/env python
"""A8 labels, stage 1: one shared site list per crystal and thickness (label study v2, section 8, steps 1 to 6).

Run with the py4DSTEM environment (A7's candidate finder needs py4DSTEM):

    /mnt/data/envs/py4dstem/bin/python launch/a8_sites.py [workers]

Reads ``dataPots``, ``qx``, ``qy`` and ``thicknesses`` of the TRAINING and VALIDATION crystals only; the test crystals
are not opened. The rule is computed with the label study's own functions (``common.py`` of commit 411df25, copied
unchanged to ``<A8>/generator/code``): candidates on the float64 mean of the three planes with 1 px spacing, discovery
region, ring score, prominence toward the nearest stronger candidate scoring 5 or more, three classes.

Output: ``<A8>/sites/<crystal>.npz`` (sites of class peak = 2 and unresolved = 1 with row, col, z, I_G, ring spread,
distance to the stronger candidate, dip, depth index) or ``<crystal>.failed.json``. CPU only. Existing files are kept.
"""
import json
import sys
import time
from pathlib import Path

A8 = Path("/mnt/data/spotiflow_runs/labels_a8_v1")
sys.path.insert(0, str(A8 / "generator" / "code"))
from common import *                                             # noqa: F401,F403,E402  (sets one thread per process)

import multiprocessing as mp  # noqa: E402

import pandas as pd  # noqa: E402

MAN = pd.read_csv(A8 / "generator" / "manifest.csv")
MAN = MAN[MAN["split"].isin(["train", "val"])]                   # test crystals are never opened
EXPECTED_T = list(range(20, 501, 20))
CUT, WITHIN = float(SETTINGS["label_cutoff"]), float(SETTINGS["prominence"]["within_px"])
assert (CUT, float(SETTINGS["unresolved_from"]), WITHIN, float(SETTINGS["prominence"]["min_dip"])) == (5.0, 3.0, 5.0, 2.0)


def one(crystal):
    out = A8 / "sites" / f"{crystal}.npz"
    if out.exists():
        return crystal, "present"
    t0 = time.time()
    g = MAN[MAN["crystal"] == crystal]
    files = g.drop_duplicates("relpath").sort_values("alpha_mrad")
    problems = []
    if files["alpha_mrad"].tolist() != [1.0, 2.0, 4.0]:
        problems.append(f"files per angle: {files['alpha_mrad'].tolist()}")
    else:
        axes = [read_axes(r) for r in files["relpath"]]
        for k, name in enumerate(("qx", "qy")):
            if not all(np.array_equal(axes[0][k], a[k]) for a in axes[1:]):
                problems.append(f"{name} differs between the three files")
            if not np.allclose(axes[0][k], a7.EXPECTED_Q, rtol=0, atol=1e-9):
                problems.append(f"{name} is not the expected reciprocal grid")
        if not all(a[2] == axes[0][2] for a in axes[1:]):
            problems.append("thickness lists differ between the three files")
        if axes[0][2] != EXPECTED_T:
            problems.append(f"thickness list is not 20..500: {axes[0][2][:3]}...")
        if sorted(g["depth_index"].unique().tolist()) != list(range(25)) or len(g) != 75:
            problems.append(f"{len(g)} manifest frames instead of 75")
    if problems:
        (A8 / "sites" / f"{crystal}.failed.json").write_text(json.dumps({"crystal": crystal, "problems": problems}))
        return crystal, "failed: " + "; ".join(problems)
    pots = []
    for r in files["relpath"]:
        with h5py.File(DATA_ROOT + r, "r") as h:
            pots.append(np.asarray(h["dataPots"][...], dtype=np.float32))
    cols = {k: [] for k in ("depth", "row", "col", "z", "ig", "spread", "dist", "dip", "cls")}
    per_depth = []
    for d in range(25):
        M = [p[:, :, d] for p in pots]
        zero = [bool(m.max() == 0) for m in M]
        info = {"depth_index": d, "zero_planes": int(sum(zero))}
        if any(zero):                                            # no reference for this thickness: no labels (frame excluded)
            info |= {"candidates": 0, "in_region": 0, "peaks": 0, "unresolved": 0, "unresolved_by_prominence": 0, "score_mismatch": 0}
            per_depth.append(info)
            continue
        m3 = (M[0].astype(np.float64) + M[1] + M[2]) / 3
        r, c, z, ig = candidates(m3, spacing=1)
        n_all = len(r)
        ok = in_discovery_region(r, c)
        r, c, z, ig = r[ok], c[ok], z[ok], ig[ok]
        b3 = blur(m3.astype(np.float32))
        z_ring, _, _, spread = ring_scores(b3, r, c)
        dist, dip = prominence(b3.astype(np.float64), r, c, z, spread, CUT, WITHIN)
        cls = label_class(z, dist, dip)
        keep = cls >= 1
        info |= {"candidates": n_all, "in_region": int(ok.sum()), "peaks": int((cls == 2).sum()), "unresolved": int((cls == 1).sum()),
                 "unresolved_by_prominence": int(((cls == 1) & (z >= CUT)).sum()),
                 "score_mismatch": int((~np.isclose(np.minimum(z, 1e5), np.minimum(z_ring, 1e5), rtol=1e-6, atol=1e-6)).sum())}
        per_depth.append(info)
        for k, v in (("depth", np.full(int(keep.sum()), d)), ("row", r[keep]), ("col", c[keep]), ("z", z[keep]), ("ig", ig[keep]), ("spread", spread[keep]),
                     ("dist", dist[keep]), ("dip", dip[keep]), ("cls", cls[keep])):
            cols[k].append(v)
    arrays = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}
    meta = {"crystal": crystal, "relpaths": files["relpath"].tolist(), "file_sha256": files["file_sha256"].tolist(), "alphas": [1.0, 2.0, 4.0],
            "per_depth": per_depth, "seconds": round(time.time() - t0, 2)}
    tmp = out.with_name(f".{out.name}.tmp")
    with open(tmp, "wb") as handle:
        np.savez(handle, depth=arrays["depth"].astype(np.int16), row=arrays["row"].astype(np.float64), col=arrays["col"].astype(np.float64),
                 z=arrays["z"].astype(np.float64), ig=arrays["ig"].astype(np.float64), spread=arrays["spread"].astype(np.float64),
                 dist=arrays["dist"].astype(np.float64), dip=arrays["dip"].astype(np.float64), cls=arrays["cls"].astype(np.int8), meta=json.dumps(meta))
    tmp.replace(out)
    return crystal, f"done {meta['seconds']} s"


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    crystals = sorted(MAN["crystal"].unique())
    t0, n = time.time(), 0
    print(f"{len(crystals)} crystals (training and validation), {workers} workers", flush=True)
    with mp.Pool(workers) as pool:
        for crystal, state in pool.imap_unordered(one, crystals, chunksize=1):
            n += 1
            if state.startswith("failed") or n % 20 == 0 or n == len(crystals):
                print(f"[{time.time() - t0:6.0f} s] {n} / {len(crystals)}  {crystal[:8]} {state}", flush=True)
