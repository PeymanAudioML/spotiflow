#!/usr/bin/env python
"""Evaluation on the A8 labels, VALIDATION frames only (the test split is not read).

    python launch/a8_evaluate.py                 # GPU; takes the run lock

Every model is run once over the 1,500 validation frames; the same outputs are decoded twice, with 2 px (primary) and
3 px (historical) suppression, and scored with the three-class A8 rule (match and ignore radius 2 px, inclusive).
Rows: the A8 baseline at epochs 5, 10 and 15, and, as descriptive rows that were NOT trained with a matched recipe, the
archived A7 models (baseline at epoch 25, FiLM at epochs 10 and 15) scored on A8.

Reported per model and suppression radius: IR-AP and AP (the project's ``metrics.point_scores``), precision, recall, F1,
false positives and misses per frame at the best-F1 threshold (one rule for every row), duplicates, ignored detections
and the same scores with ignored detections counted as false; localization before and after the flow refinement, on the
same matched peaks; rejected flow offsets; pairs of overlapping peaks at a common number of false positives per frame;
results by angle, thickness, density and crystal; cost. Writes ``<runs>/a8/evaluation.json``, ``results_table.csv``
and ``results_per_crystal.csv``.
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("TMPDIR", "/mnt/data/tmp")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from bragg_spotiflow import a8, core, data, decode, metrics, train  # noqa: E402
from bragg_spotiflow import film as film_mod  # noqa: E402
from bragg_spotiflow import model as model_mod  # noqa: E402

main_cfg = core.load_config("ec2")
cfg = a8.config(main_cfg)
runs, main_runs = cfg["machine"]["runs"], main_cfg["machine"]["runs"]
FIT = runs / "fits" / "A1_s0"
MODELS = [(f"A8 baseline, epoch {e}", FIT / f"epoch_{e:02d}.pt", "A1", "A8", e, True) for e in (5, 10, 15)] + [
    *[(f"A7 baseline, epoch {e} (matched rerun)", main_runs / "a7_matched" / "fits" / "A1_s0" / f"epoch_{e:02d}.pt", "A1", "A7", e, True) for e in (5, 10, 15)],
    ("A7 baseline, epoch 25 (archived)", main_runs / "fits" / "A1_s0" / "best.pt", "A1", "A7", 25, False),
    ("A7 FiLM, epoch 10 (archived)", main_runs / "film" / "fits" / "A1f_s0" / "best.pt", "A1f", "A7", 10, False),
    ("A7 FiLM, epoch 15 (archived)", main_runs / "film" / "fits" / "A1f_s0" / "resume_0025245.pt", "A1f", "A7", 15, False)]
MODELS = [m for m in MODELS if m[1].exists()]
PRIMARY = "A8 baseline, epoch 15"
RADII = (2.0, 3.0)
MATCH = float(cfg["decode"]["match_radius_px"])
THICK = [(20, 100, "20 to 100 A"), (120, 300, "120 to 300 A"), (320, 500, "320 to 500 A")]
DENSITY = [(0, 5, "dense (neighbours under 5 px)"), (5, 8, "medium (5 to 8 px)"), (8, 1e9, "sparse (over 8 px)")]
ANGLES = (1.0, 2.0, 4.0)
DRYRUN = bool(os.environ.get("A8_EVAL_DRYRUN"))               # CPU, 60 frames, no lock, separate output: a test of this script
device = torch.device("cpu" if DRYRUN else "cuda")
context = train.make_context(cfg)
dataset, centres, unresolved = context["dataset"], context["centres"], context["unresolved"]
assert unresolved is not None
val = np.asarray(context["val_frames"])
if DRYRUN:
    val = val[::25]
    cfg["machine"]["workers"] = 0
man = context["manifest"].set_index("frame").loc[val]
alpha, thickness, crystal = man["alpha_mrad"].to_numpy(float), man["thickness_A"].to_numpy(float), man["crystal"].to_numpy()
group = context["group_index"][val]
loss_kwargs = {"pos_weight": float(cfg["loss"]["pos_weight"]), "positive_threshold": float(cfg["loss"]["positive_threshold"])}

# true geometry of the validation frames: peaks, nearest neighbours, overlapping pairs (fixed for every model)
ref_start = np.r_[0, np.cumsum([centres["start"][f + 1] - centres["start"][f] for f in val])]
ref_rc = np.column_stack([np.concatenate([centres["row"][centres["start"][f]:centres["start"][f + 1]] for f in val]),
                          np.concatenate([centres["col"][centres["start"][f]:centres["start"][f + 1]] for f in val])]).astype(np.float64)
ref_frame = np.repeat(np.arange(len(val)), np.diff(ref_start))
nn_median = np.full(len(val), np.nan)
isolated = np.zeros(len(ref_rc), bool)
pairs = []                                                   # (i, j, separation / (R_i + R_j), separation), global peak indices, i < j
for k in range(len(val)):
    rc = ref_rc[ref_start[k]:ref_start[k + 1]]
    R = film_mod.disk_radius_px(alpha[k])
    if len(rc) > 1:
        tree = cKDTree(rc)
        nn = tree.query(rc, k=2)[0][:, 1]
        nn_median[k] = np.median(nn)
        isolated[ref_start[k]:ref_start[k + 1]] = nn >= 2 * R
        p = tree.query_pairs(max(2 * R, 3.0), output_type="ndarray")
        if len(p):
            d = np.hypot(*(rc[p[:, 0]] - rc[p[:, 1]]).T)
            pairs.append(np.column_stack([p + ref_start[k], d / (2 * R), d]))
    elif len(rc) == 1:
        isolated[ref_start[k]] = True
pairs = np.concatenate(pairs)
pi, pj, rho, sep = pairs[:, 0].astype(int), pairs[:, 1].astype(int), pairs[:, 2], pairs[:, 3]
PAIR_GROUPS = {"overlap below 0.5 (separation / sum of radii)": rho < 0.5, "overlap 0.5 to below 1": (rho >= 0.5) & (rho < 1.0), "pairs under 3 px apart": sep < 3.0}


def localization(d):
    d = np.asarray(d, np.float64)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return {"n": 0}
    return {"n": int(len(d)), "median": float(np.median(d)), "rmse": float(np.sqrt((d ** 2).mean())), "p95": float(np.percentile(d, 95))}


def ranked(s):
    order = np.argsort(-s.pred["score"].astype(np.float64), kind="stable")
    return order, s.pred["score"][order], (s.pred_ref >= 0)[order]


def best_threshold(s):
    """One rule for every row: the score threshold with the highest F1 over all validation frames."""
    order, sc, hit = ranked(s)
    last = np.r_[sc[1:] != sc[:-1], True]
    tp = np.cumsum(hit)[last].astype(np.float64)
    seen = np.flatnonzero(last) + 1.0
    return float(sc[last][int(np.argmax(2 * tp / (seen + len(s.ref_frame))))])


def threshold_for_fp(s, fp_total):
    """The lowest threshold whose number of false positives does not exceed ``fp_total``."""
    order, sc, hit = ranked(s)
    fp = np.cumsum(~hit)
    k = int(np.searchsorted(fp, fp_total, side="right"))
    return float(sc[min(k, len(sc)) - 1]) if k > 0 else float("inf")


def threshold_for_recall(s, n_tp):
    order, sc, hit = ranked(s)
    k = int(np.searchsorted(np.cumsum(hit), n_tp))
    return float(sc[min(k, len(sc) - 1)])


def found_distance(s, t):
    """Per reference peak: distance of its matched detection with a score of ``t`` or more (NaN if not found)."""
    tp = (s.pred["score"] >= t) & (s.pred_ref >= 0)
    d = np.full(len(s.ref_frame), np.nan)
    d[s.pred_ref[tp]] = s.pred_distance[tp]
    return d


def counts(s, t, frames_on):
    on = (s.pred["score"] >= t) & frames_on[s.pred_frame]
    tp = on & (s.pred_ref >= 0)
    n_tp, n_ref, n_frames = int(tp.sum()), int(frames_on[s.ref_frame].sum()), int(frames_on.sum())
    fp = int(on.sum()) - n_tp
    dup = int((on & s.duplicate).sum())
    if isinstance(s.ignored, np.ndarray) and s.ignored.dtype.names:              # absorbed candidates were removed from the ranked list
        ig = int(((s.ignored["score"] >= t) & frames_on[frame_position[s.ignored["frame"]]]).sum())
    else:
        ig = 0
    p, r = n_tp / max(n_tp + fp, 1), n_tp / max(n_ref, 1)
    return {"frames": n_frames, "peaks_per_frame": n_ref / max(n_frames, 1), "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-300),
            "tp_per_frame": n_tp / max(n_frames, 1), "fp_per_frame": fp / max(n_frames, 1), "fn_per_frame": (n_ref - n_tp) / max(n_frames, 1),
            "duplicate_fp_per_frame": dup / max(n_frames, 1), "ignored_per_frame": ig / max(n_frames, 1), "ignored_share_of_detections": ig / max(n_tp + fp + ig, 1),
            "precision_if_ignored_counted_as_false": n_tp / max(n_tp + fp + ig, 1), "localization_px": localization(s.pred_distance[tp])}


def subset_scores(pred, frames_on, radius_unused=None):
    """IR-AP and AP of a subset of frames (scored on its own)."""
    idx = np.flatnonzero(frames_on)
    sub = pred[np.isin(pred["frame"], val[idx])]
    s = metrics.score(sub, val[idx], group[idx], context["n_groups"], centres, radius=MATCH, unresolved=unresolved)
    point = metrics.point_scores(s)
    return {"irap": float(point["irap"]), "ap": float(point["ap"])}


frame_position = np.full(int(val.max()) + 1, -1)
frame_position[val] = np.arange(len(val))


@torch.no_grad()
def run_model(net):
    """Candidates at both suppression radii from one pass, validation losses on the A8 targets, time and memory."""
    net.eval()
    found = {r: [] for r in RADII}
    sums, n = {}, 0
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    forward_s = decode_s = 0.0
    for raw in data.loader(dataset, [val[i:i + 32] for i in range(0, len(val), 32)], cfg["machine"]["workers"]):
        b = data.unpack(raw, device)
        ids = [int(f) for f in b["frame"]]
        sync(); t = time.time()
        out = film_mod.forward(net, b["img"], dataset, ids)
        sync(); forward_s += time.time() - t
        geometry = data.geometry_tensor(cfg, dataset.alpha[ids], device)
        for r in RADII:
            t = time.time()
            found[r].append(decode.decode_batch(out["heatmaps"][0][:, 0], out["flow"], geometry, ids, radius=r, sigma=float(cfg["targets"]["sigma"])))
            sync(); decode_s += (time.time() - t) / len(RADII)
        terms = model_mod.spotiflow_loss(out, b, **loss_kwargs)
        for key, value in terms.items():
            sums[key] = sums.get(key, 0.0) + float(value) * len(ids)
        n += len(ids)
    losses = {k: v / n for k, v in sums.items()}
    return {r: np.concatenate(v) for r, v in found.items()}, losses, {"forward_ms_per_frame": 1e3 * forward_s / n, "decode_ms_per_frame": 1e3 * decode_s / n,
                                                                    "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None, "batch": 32}


results, table, per_crystal, scored = {}, [], [], {}
import contextlib  # noqa: E402
with (contextlib.nullcontext() if DRYRUN else core.run_lock(main_cfg)):
    for label, path, config_id, trained_on, epoch, matched in MODELS:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = model_mod.build_model(config_id, 0)
        net.load_state_dict(ck["model"])
        update = ck["update"] if "update" in ck else ck["state"]["update"]
        assert update == epoch * 1683, (label, update)
        net = net.to(device)
        preds, losses, cost = run_model(net)
        cost["parameters"] = sum(p.numel() for p in net.parameters())
        results[label] = {"file": str(path), "trained_on": trained_on, "epoch": epoch, "matched_recipe": matched, "cost": cost,
                          "validation_loss_on_a8_targets": {k: float(v) for k, v in losses.items()}, "by_suppression": {}}
        for r in RADII:
            pred = preds[r]
            s = metrics.score(pred, val, group, context["n_groups"], centres, radius=MATCH, unresolved=unresolved)
            sa = metrics.score(pred, val, group, context["n_groups"], centres, radius=MATCH, unresolved=unresolved, use_anchor=True)
            sf = metrics.score(pred, val, group, context["n_groups"], centres, radius=MATCH, unresolved=unresolved, count_ignored_as_false=True)
            scored[(label, r)] = s
            point, point_a, point_f = metrics.point_scores(s), metrics.point_scores(sa), metrics.point_scores(sf)
            t = best_threshold(s)
            every = np.ones(len(val), bool)
            c = counts(s, t, every)
            order, sc, hit = ranked(s)
            grid = np.unique(np.linspace(0, len(sc) - 1, 60).astype(int))
            tp_cum = np.cumsum(hit)
            d_ref, d_anchor = found_distance(s, t), found_distance(sa, t)
            both = np.isfinite(d_ref) & np.isfinite(d_anchor)
            on = pred["score"] >= t
            rr = {"irap": float(point["irap"]), "ap": float(point["ap"]), "candidates_per_frame": float(point["candidates_per_frame"]),
                  "ignored_candidates_per_frame_any_score": float(s.ignored_per_frame.mean()), "unresolved_sites_per_frame": float(s.unresolved_per_frame.mean()),
                  "threshold_logit": t, "at_best_f1": c,
                  "if_ignored_counted_as_false": {"irap": float(point_f["irap"]), "ap": float(point_f["ap"])},
                  "heatmap_only": {"irap": float(point_a["irap"]), "ap": float(point_a["ap"]), "at_the_same_threshold": counts(sa, t, every)},
                  "localization_same_matched_peaks": {"n": int(both.sum()), "heatmap_only": localization(d_anchor[both]), "after_refinement": localization(d_ref[both])},
                  "rejected_flow_offsets_share": float(1.0 - pred["refined"][on].mean()),
                  "precision_recall_curve": [{"threshold": float(sc[k]), "precision": float(tp_cum[k] / (k + 1)), "recall": float(tp_cum[k] / len(s.ref_frame))} for k in grid],
                  "by_angle": {}, "by_thickness": {}, "by_density": {}, "isolated_peaks": {}, "by_crystal": {}}
            for a in ANGLES:
                f = alpha == a
                rr["by_angle"][f"{a:g} mrad"] = counts(s, t, f) | subset_scores(pred, f)
            for lo, hi, name in THICK:
                f = (thickness >= lo) & (thickness <= hi)
                rr["by_thickness"][name] = counts(s, t, f) | subset_scores(pred, f)
            for lo, hi, name in DENSITY:
                f = (nn_median >= lo) & (nn_median < hi)
                rr["by_density"][name] = counts(s, t, f)
            found = np.isfinite(d_ref)
            rr["isolated_peaks"] = {"peaks": int(isolated.sum()), "recall": float(found[isolated].mean()), "localization_px": localization(d_ref[isolated]),
                                    "by_angle": {f"{a:g} mrad": {"peaks": int((isolated & (alpha[ref_frame] == a)).sum()),
                                                                 "recall": float(found[isolated & (alpha[ref_frame] == a)].mean()) if (isolated & (alpha[ref_frame] == a)).any() else None}
                                                 for a in ANGLES}}
            for cname in np.unique(crystal):
                f = crystal == cname
                cc = counts(s, t, f) | subset_scores(pred, f)
                rr["by_crystal"][cname] = cc
                per_crystal.append({"model": label, "trained_on": trained_on, "seed": 0, "epoch": epoch, "suppression_px": r, "crystal": cname,
                                    **{k: cc[k] for k in ("irap", "ap", "precision", "recall", "f1", "tp_per_frame", "fp_per_frame", "fn_per_frame", "duplicate_fp_per_frame",
                                                          "ignored_per_frame")}, "localization_median_px": cc["localization_px"].get("median"),
                                    "localization_rmse_px": cc["localization_px"].get("rmse")})
            results[label]["by_suppression"][f"{r:g} px"] = rr
            table.append({"model": label, "trained_on": trained_on, "matched_recipe": matched, "seed": 0, "epoch": epoch, "suppression_px": r, "evaluation": "A8 labels, validation, correct metadata",
                          "irap": rr["irap"], "ap": rr["ap"], "irap_ignored_as_false": rr["if_ignored_counted_as_false"]["irap"], "threshold_logit": t,
                          **{k: c[k] for k in ("precision", "recall", "f1", "tp_per_frame", "fp_per_frame", "fn_per_frame", "duplicate_fp_per_frame", "ignored_per_frame",
                                               "ignored_share_of_detections", "precision_if_ignored_counted_as_false")},
                          "localization_median_px": c["localization_px"]["median"], "localization_rmse_px": c["localization_px"]["rmse"], "localization_p95_px": c["localization_px"]["p95"],
                          "heatmap_only_median_px": rr["localization_same_matched_peaks"]["heatmap_only"]["median"], "heatmap_only_rmse_px": rr["localization_same_matched_peaks"]["heatmap_only"]["rmse"],
                          "refined_median_px_same_peaks": rr["localization_same_matched_peaks"]["after_refinement"]["median"],
                          "refined_rmse_px_same_peaks": rr["localization_same_matched_peaks"]["after_refinement"]["rmse"],
                          "rejected_flow_offsets_share": rr["rejected_flow_offsets_share"], "validation_loss_a8": float(losses["loss"]),
                          "forward_ms_per_frame": cost["forward_ms_per_frame"], "decode_ms_per_frame": cost["decode_ms_per_frame"], "parameters": cost["parameters"]})
            core.log(f"{label}, {r:g} px: IR-AP {rr['irap']:.4f} AP {rr['ap']:.4f} F1 {c['f1']:.4f} P {c['precision']:.4f} R {c['recall']:.4f} FP {c['fp_per_frame']:.1f} dup {c['duplicate_fp_per_frame']:.2f}")
        del net

    # comparisons at a common operating point: the false positives per frame of the primary row at its best-F1 threshold
    reference = PRIMARY if (PRIMARY, 2.0) in scored else MODELS[0][0]
    s0 = scored[(reference, 2.0)]
    fp_common = int(((s0.pred["score"] >= best_threshold(s0)) & (s0.pred_ref < 0)).sum())
    tp_common = int(0.9 * min(int(((s.pred["score"] >= best_threshold(s)) & (s.pred_ref >= 0)).sum()) for s in scored.values()))
    for (label, r), s in scored.items():
        t = threshold_for_fp(s, fp_common)
        found = np.isfinite(found_distance(s, t))
        block = {"false_positives_per_frame": fp_common / len(val), "threshold_logit": t, "recall": float(found.mean()), "pairs": {}}
        for name, sel in PAIR_GROUPS.items():
            entry = {"pairs": int(sel.sum())}
            for a in (None,) + ANGLES:
                m = sel if a is None else sel & (alpha[ref_frame[pi]] == a)
                two, one = found[pi[m]] & found[pj[m]], found[pi[m]] ^ found[pj[m]]
                entry["all" if a is None else f"{a:g} mrad"] = {"pairs": int(m.sum()), "two_distinct_detections": float(two.mean()) if m.any() else None,
                                                               "one_detection": float(one.mean()) if m.any() else None,
                                                               "neither": float((~two & ~one).mean()) if m.any() else None}
            block["pairs"][name] = entry
        block["isolated_peaks_recall"] = float(found[isolated].mean())
        t2 = threshold_for_recall(s, tp_common)
        block_recall = {"recall": tp_common / len(s.ref_frame), "threshold_logit": t2, "precision": counts(s, t2, np.ones(len(val), bool))["precision"],
                        "localization_px": localization(found_distance(s, t2))}
        results[label]["by_suppression"][f"{r:g} px"]["at_common_false_positives_per_frame"] = block
        results[label]["by_suppression"][f"{r:g} px"]["at_common_recall"] = block_recall

out = {"split": "validation (20 crystals, 1,500 frames); the test split was not read", "labels": a8.labels_info(cfg)["version"], "labels_digest": a8.labels_info(cfg)["digest"],
       "peaks": int(len(ref_rc)), "unresolved_sites": int(sum(unresolved["start"][f + 1] - unresolved["start"][f] for f in val)),
       "match_radius_px": MATCH, "ignore_radius_px": 2.0, "suppression_radii_px": list(RADII),
       "threshold_rule": "best F1 over all validation frames, per model and suppression radius",
       "metric": "metrics.point_scores (IR-AP frame-balanced linear, AP by count) on the ranked list without ignored detections",
       "pairs": {"definition": "unordered pairs of eligible A8 peaks of one frame; overlap = separation / (sum of the two disk radii)",
                 "counts": {k: int(v.sum()) for k, v in PAIR_GROUPS.items()}, "isolated_peaks": int(isolated.sum()),
                 "common_operating_point": f"false positives per frame of '{reference}' with 2 px suppression at its best-F1 threshold"},
       "density_groups": {name: int(((nn_median >= lo) & (nn_median < hi)).sum()) for lo, hi, name in DENSITY},
       "commit": core.git_commit(), "time": core.utc_now(), "models": results}
suffix = "_dryrun" if DRYRUN else ""
core.write_json(runs / f"evaluation{suffix}.json", out)
pd.DataFrame(table).to_csv(runs / f"results_table{suffix}.csv", index=False)
pd.DataFrame(per_crystal).to_csv(runs / f"results_per_crystal{suffix}.csv", index=False)
print(pd.DataFrame(table)[["model", "suppression_px", "irap", "ap", "f1", "precision", "recall", "fp_per_frame", "duplicate_fp_per_frame", "ignored_per_frame",
                           "localization_median_px", "localization_rmse_px"]].round(4).to_string(index=False))
for (label, r) in scored:
    b = results[label]["by_suppression"][f"{r:g} px"]["at_common_false_positives_per_frame"]
    print(f"{label}, {r:g} px, at {b['false_positives_per_frame']:.1f} FP per frame: recall {b['recall']:.4f}; pairs with two detections: " +
          "; ".join(f"{k.split(' (')[0]} {v['all']['two_distinct_detections']:.3f} of {v['pairs']}" for k, v in b["pairs"].items()))
