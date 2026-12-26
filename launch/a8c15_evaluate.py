#!/usr/bin/env python
"""Evaluation of the primary A8 conditioning study (run folder ``<runs>/a8c15``), VALIDATION frames only.

    python launch/a8c15_evaluate.py                     # GPU; takes the run lock
    A8C15_DRYRUN=1 python launch/a8c15_evaluate.py      # CPU, 60 frames, stand-in checkpoints: a test of this script

Models: the four fits (A1 baseline, A1f FiLM, A1p FiLM with permuted training radii, A1k FiLM with a constant input) at
epochs 5, 10 and 15; epoch 15 is the primary comparison. Scoring: A8 labels, three-class rule (match and ignore radius
2 px), 2 px suppression (3 px for the headline numbers as well); one threshold rule for every row (best F1 on validation).

Beyond the first report's protocol (``launch/a8_evaluate.py``):
* peaks that are also A7 labels against peaks A8 added, and peaks with against without support in the diffraction image
  (``<runs>/a8/support_val.npz`` from ``launch/a8_support.py``);
* four average precisions that differ only in the recall weights (count or strength I_G; pooled or balanced over frames
  and crystals), to see why IR-AP and AP respond differently;
* pairs of peaks closer than 2 px and 2 to 3 px apart, beside the overlap groups;
* for FiLM models: the supplied radius scaled by 0.5, 0.8, 0.9, 0.95, 1.05, 1.1, 1.2 and 2 (no snapping to a nominal
  angle), and inference with the mean coefficients over the three angles, with the angle-dependent remainder only, and
  with FiLM switched off; scores at the clean-data threshold and with the threshold chosen again;
* paired differences to the baseline over the 20 validation crystals with intervals from resampling crystals;
* the learning curves of every epoch from the fit histories.
Writes ``evaluation.json``, ``results_table.csv``, ``results_per_crystal.csv``, ``curves.csv`` in the run folder.
"""
import contextlib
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

DRYRUN = bool(os.environ.get("A8C15_DRYRUN"))
RUN = "a8c15"
NAMES = {"A1": "A8_general_s0", "A1f": "A8_film_all_s0", "A1p": "A8_film_shuffle_s0", "A1k": "A8_film_constant_s0"}
main_cfg = core.load_config("ec2")
cfg = a8.config(main_cfg, run=RUN)
runs, main_runs = cfg["machine"]["runs"], main_cfg["machine"]["runs"]
if DRYRUN:
    MODELS = [("A1", 15, main_runs / "a8" / "fits" / "A1_s0" / "epoch_15.pt"), ("A1f", 15, main_runs / "film" / "fits" / "A1f_s0" / "resume_0025245.pt")]
else:
    MODELS = [(c, e, runs / "fits" / f"{c}_s0" / f"epoch_{e:02d}.pt") for c in NAMES for e in (15, 10, 5)]
    MODELS = [m for m in MODELS if m[2].exists()]
MATCH, ANGLES = float(cfg["decode"]["match_radius_px"]), (1.0, 2.0, 4.0)
SCALES = (0.5, 0.8, 0.9, 0.95, 1.05, 1.1, 1.2, 2.0)
THICK = [(20, 100, "20 to 100 A"), (120, 300, "120 to 300 A"), (320, 500, "320 to 500 A")]
DENSITY = [(0, 5, "dense (neighbours under 5 px)"), (5, 8, "medium (5 to 8 px)"), (8, 1e9, "sparse (over 8 px)")]
device = torch.device("cpu" if DRYRUN else "cuda")
context = train.make_context(cfg)
dataset, centres, unresolved = context["dataset"], context["centres"], context["unresolved"]
val = np.asarray(context["val_frames"])
support = np.load(main_runs / "a8" / "support_val.npz")
assert np.array_equal(support["frames"], val)
keep = np.ones(len(val), bool)
if DRYRUN:
    keep[:] = False
    keep[::25] = True
    cfg["machine"]["workers"] = 0
frame_keep_per_peak = keep[support["frame_index"]]
val = val[keep]
man = context["manifest"].set_index("frame").loc[val]
alpha, thickness, crystal = man["alpha_mrad"].to_numpy(float), man["thickness_A"].to_numpy(float), man["crystal"].to_numpy()
group = context["group_index"][val]
loss_kwargs = {"pos_weight": float(cfg["loss"]["pos_weight"]), "positive_threshold": float(cfg["loss"]["positive_threshold"])}
every = np.ones(len(val), bool)

# ---- fixed geometry and properties of the validation peaks
counts_ref = np.array([centres["start"][f + 1] - centres["start"][f] for f in val])
ref_start = np.r_[0, np.cumsum(counts_ref)]
ref_rc = np.column_stack([np.concatenate([centres[k][centres["start"][f]:centres["start"][f + 1]] for f in val]) for k in ("row", "col")]).astype(np.float64)
ref_strength = np.concatenate([centres["I_G"][centres["start"][f]:centres["start"][f + 1]] for f in val]).astype(np.float64)
ref_frame = np.repeat(np.arange(len(val)), counts_ref)
in_a7, has_support, snr = support["in_a7"][frame_keep_per_peak], support["support_contrast"][frame_keep_per_peak], support["snr"][frame_keep_per_peak]
assert len(in_a7) == len(ref_rc)
quart = np.quantile(ref_strength, [0.25, 0.5, 0.75])
strength_q = np.searchsorted(quart, ref_strength, side="right")              # 0 = weakest quarter
nn_median, isolated, pairs = np.full(len(val), np.nan), np.zeros(len(ref_rc), bool), []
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
pairs = np.concatenate(pairs)
pi, pj, rho, sep = pairs[:, 0].astype(int), pairs[:, 1].astype(int), pairs[:, 2], pairs[:, 3]
PAIR_GROUPS = {"separation below 2 px": sep < 2.0, "separation 2 to below 3 px": (sep >= 2.0) & (sep < 3.0), "overlap below 0.5 (separation / sum of radii)": rho < 0.5,
               "overlap 0.5 to below 1": (rho >= 0.5) & (rho < 1.0)}
PEAK_GROUPS = {"also an A7 label": in_a7, "added by A8": ~in_a7, "added, with support in the image": ~in_a7 & has_support, "added, without support": ~in_a7 & ~has_support,
               "A7 label, with support": in_a7 & has_support, "A7 label, without support": in_a7 & ~has_support,
               **{f"strength quarter {q + 1} (1 = weakest)": strength_q == q for q in range(4)}, "isolated (no neighbour within a disk diameter)": isolated}

# ---- recall weights of the four average precisions (reference side only)
frame_total = np.bincount(ref_frame, weights=ref_strength, minlength=len(val))
n_in_group = np.bincount(group, minlength=context["n_groups"]).astype(float)
n_groups_present = float((n_in_group > 0).sum())
WEIGHTS = {"count, pooled (AP)": np.full(len(ref_rc), 1.0 / len(ref_rc)),
           "count, balanced over frames and crystals": 1.0 / (counts_ref[ref_frame] * n_in_group[group[ref_frame]] * n_groups_present),
           "strength, pooled": ref_strength / ref_strength.sum(),
           "strength, balanced over frames and crystals (IR-AP)": ref_strength / (frame_total[ref_frame] * n_in_group[group[ref_frame]] * n_groups_present)}


def weighted_ap(s, weight):
    order = np.argsort(-s.pred["score"].astype(np.float64), kind="stable")
    sc, ref = s.pred["score"][order], s.pred_ref[order]
    gain = np.where(ref >= 0, weight[np.maximum(ref, 0)], 0.0)
    last = np.r_[sc[1:] != sc[:-1], True]
    precision = np.cumsum(ref >= 0)[last] / (np.flatnonzero(last) + 1.0)
    recall = np.cumsum(gain)[last]
    return float(np.sum(precision * np.diff(np.r_[0.0, recall])))


def localization(d):
    d = np.asarray(d, np.float64)
    d = d[np.isfinite(d)]
    return {"n": int(len(d)), "median": float(np.median(d)), "rmse": float(np.sqrt((d ** 2).mean())), "p95": float(np.percentile(d, 95))} if len(d) else {"n": 0}


def ranked(s):
    order = np.argsort(-s.pred["score"].astype(np.float64), kind="stable")
    return s.pred["score"][order], (s.pred_ref >= 0)[order]


def best_threshold(s):
    sc, hit = ranked(s)
    last = np.r_[sc[1:] != sc[:-1], True]
    return float(sc[last][int(np.argmax(2 * np.cumsum(hit)[last] / (np.flatnonzero(last) + 1.0 + len(s.ref_frame))))])


def threshold_for_fp(s, fp_total):
    sc, hit = ranked(s)
    k = int(np.searchsorted(np.cumsum(~hit), fp_total, side="right"))
    return float(sc[min(k, len(sc)) - 1]) if k > 0 else float("inf")


def found_distance(s, t):
    tp = (s.pred["score"] >= t) & (s.pred_ref >= 0)
    d = np.full(len(s.ref_frame), np.nan)
    d[s.pred_ref[tp]] = s.pred_distance[tp]
    return d


frame_position = np.full(int(context["manifest"]["frame"].max()) + 1, -1)
frame_position[val] = np.arange(len(val))


def counts(s, t, frames_on):
    on = (s.pred["score"] >= t) & frames_on[s.pred_frame]
    tp = on & (s.pred_ref >= 0)
    n_tp, n_ref, n_frames = int(tp.sum()), int(frames_on[s.ref_frame].sum()), int(frames_on.sum())
    fp = int(on.sum()) - n_tp
    ig = int(((s.ignored["score"] >= t) & frames_on[frame_position[s.ignored["frame"]]]).sum())
    p, r = n_tp / max(n_tp + fp, 1), n_tp / max(n_ref, 1)
    return {"frames": n_frames, "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-300), "tp_per_frame": n_tp / max(n_frames, 1), "fp_per_frame": fp / max(n_frames, 1),
            "fn_per_frame": (n_ref - n_tp) / max(n_frames, 1), "duplicate_fp_per_frame": int((on & s.duplicate).sum()) / max(n_frames, 1), "ignored_per_frame": ig / max(n_frames, 1),
            "ignored_share_of_detections": ig / max(n_tp + fp + ig, 1), "localization_px": localization(s.pred_distance[tp])}


def score(pred, **kwargs):
    return metrics.score(pred, val, group, context["n_groups"], centres, radius=MATCH, unresolved=unresolved, **kwargs)


def subset(pred, frames_on):
    idx = np.flatnonzero(frames_on)
    s = metrics.score(pred[np.isin(pred["frame"], val[idx])], val[idx], group[idx], context["n_groups"], centres, radius=MATCH, unresolved=unresolved)
    point = metrics.point_scores(s)
    return {"irap": float(point["irap"]), "ap": float(point["ap"])}


@torch.no_grad()
def run_model(net, variant=("correct",), radii=(2.0,)):
    """Candidates per suppression radius from one pass; ``variant`` selects the metadata or coefficients of a FiLM model."""
    net.eval()
    found, sums, n, seconds = {r: [] for r in radii}, {}, 0, 0.0
    is_film = isinstance(net, film_mod.FiLMSpotiflow)
    if is_film and variant[0] in ("mean", "remainder"):
        by_angle = net.coefficients(list(ANGLES))
        mean = [(g.mean(0, keepdim=True), b.mean(0, keepdim=True)) for g, b in by_angle]          # equal training frequencies of the three angles
    for raw in data.loader(dataset, [val[i:i + 32] for i in range(0, len(val), 32)], cfg["machine"]["workers"]):
        b = data.unpack(raw, device)
        ids = [int(f) for f in b["frame"]]
        start = time.time()
        if not is_film or variant[0] == "correct":
            out = film_mod.forward(net, b["img"], dataset, ids)
        else:
            given = film_mod.alpha_for(net, dataset, ids)
            if variant[0] == "scale":
                net.set_alpha([a * variant[1] for a in given])
            else:
                own = net.coefficients(given)
                if variant[0] == "identity":
                    net.set_coefficients([(torch.zeros_like(g), torch.zeros_like(bb)) for g, bb in own])
                elif variant[0] == "mean":
                    net.set_coefficients([(m[0].expand_as(g), m[1].expand_as(bb)) for m, (g, bb) in zip(mean, own)])
                else:                                                                   # the angle-dependent remainder only
                    net.set_coefficients([(g - m[0], bb - m[1]) for m, (g, bb) in zip(mean, own)])
            out = net(b["img"])
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds += time.time() - start
        geometry = data.geometry_tensor(cfg, dataset.alpha[ids], device)
        for r in radii:
            found[r].append(decode.decode_batch(out["heatmaps"][0][:, 0], out["flow"], geometry, ids, radius=r, sigma=float(cfg["targets"]["sigma"])))
        for key, value in model_mod.spotiflow_loss(out, b, **loss_kwargs).items():
            sums[key] = sums.get(key, 0.0) + float(value) * len(ids)
        n += len(ids)
    return {r: np.concatenate(v) for r, v in found.items()}, {k: v / n for k, v in sums.items()}, 1e3 * seconds / n


def headline(s, t):
    point = metrics.point_scores(s)
    return {"irap": float(point["irap"]), "ap": float(point["ap"]), "threshold_logit": t, **{k: v for k, v in counts(s, t, every).items() if k != "localization_px"},
            "localization_px": counts(s, t, every)["localization_px"]}


results, table, per_crystal, scored = {}, [], [], {}
with (contextlib.nullcontext() if DRYRUN else core.run_lock(main_cfg)):
    for config_id, epoch, path in MODELS:
        label = f"{NAMES[config_id]}, epoch {epoch}"
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = model_mod.build_model(config_id, 0)
        net.load_state_dict(ck["model"])
        net = net.to(device)
        primary = epoch == 15
        preds, losses, ms = run_model(net, radii=(2.0, 3.0) if primary else (2.0,))
        res = {"file": str(path), "fit": config_id, "epoch": epoch, "parameters": sum(p.numel() for p in net.parameters()), "forward_ms_per_frame": ms,
               "validation_loss": {k: float(v) for k, v in losses.items()}, "by_suppression": {}}
        for r, pred in preds.items():
            s = score(pred)
            t = best_threshold(s)
            block = headline(s, t)
            if r == 2.0:
                scored[label] = (s, t, pred)
                sa, sf = score(pred, use_anchor=True), score(pred, count_ignored_as_false=True)
                d_ref, d_anchor = found_distance(s, t), found_distance(sa, t)
                both, found = np.isfinite(d_ref) & np.isfinite(d_anchor), np.isfinite(d_ref)
                block |= {"if_ignored_counted_as_false": {k: float(v) for k, v in metrics.point_scores(sf).items() if k in ("irap", "ap")},
                          "heatmap_only_irap": float(metrics.point_scores(sa)["irap"]),
                          "localization_same_matched_peaks": {"heatmap_only": localization(d_anchor[both]), "after_refinement": localization(d_ref[both])},
                          "rejected_flow_offsets_share": float(1.0 - pred["refined"][pred["score"] >= t].mean()),
                          "average_precision_by_recall_weight": {k: weighted_ap(s, w) for k, w in WEIGHTS.items()},
                          "peak_groups": {k: {"peaks": int(m.sum()), "recall": float(found[m].mean()) if m.any() else None, "localization_px": localization(d_ref[m])} for k, m in PEAK_GROUPS.items()},
                          "peak_groups_by_angle": {k: {f"{a:g} mrad": float(found[m & (alpha[ref_frame] == a)].mean()) if (m & (alpha[ref_frame] == a)).any() else None for a in ANGLES}
                                                   for k, m in PEAK_GROUPS.items()},
                          "by_angle": {f"{a:g} mrad": counts(s, t, alpha == a) | subset(pred, alpha == a) for a in ANGLES},
                          "by_thickness": {name: counts(s, t, (thickness >= lo) & (thickness <= hi)) | subset(pred, (thickness >= lo) & (thickness <= hi)) for lo, hi, name in THICK},
                          "by_density": {name: counts(s, t, (nn_median >= lo) & (nn_median < hi)) for lo, hi, name in DENSITY}}
                if primary:
                    for cname in np.unique(crystal):
                        f = crystal == cname
                        cc = counts(s, t, f) | subset(pred, f)
                        per_crystal.append({"model": NAMES[config_id], "epoch": epoch, "crystal": cname, **{k: cc[k] for k in ("irap", "ap", "precision", "recall", "f1", "fp_per_frame")},
                                            "recall_added": float(found[~in_a7 & f[ref_frame]].mean()), "recall_a7": float(found[in_a7 & f[ref_frame]].mean()),
                                            "localization_median_px": cc["localization_px"].get("median")})
            res["by_suppression"][f"{r:g} px"] = block
            table.append({"model": NAMES[config_id], "fit": config_id, "seed": 0, "epoch": epoch, "suppression_px": r, "evaluation": "correct metadata", "schedule": "cosine, 15 epochs, 1e-4 to 1e-6",
                          **{k: block[k] for k in ("irap", "ap", "threshold_logit", "precision", "recall", "f1", "tp_per_frame", "fp_per_frame", "fn_per_frame", "duplicate_fp_per_frame",
                                                   "ignored_per_frame")}, "localization_median_px": block["localization_px"].get("median"), "localization_rmse_px": block["localization_px"].get("rmse"),
                          "validation_loss": float(losses["loss"]), "parameters": res["parameters"], "forward_ms_per_frame": ms})
            core.log(f"{label}, {r:g} px: IR-AP {block['irap']:.4f} AP {block['ap']:.4f} F1 {block['f1']:.4f} P {block['precision']:.4f} R {block['recall']:.4f} FP {block['fp_per_frame']:.1f}")
        # FiLM diagnostics at epoch 15: wrong radii and modified coefficients, at the clean threshold and with the threshold chosen again
        if primary and isinstance(net, film_mod.FiLMSpotiflow):
            clean_t = scored[label][1]
            variants = {f"radius x {f:g}": ("scale", f) for f in SCALES} | {"mean coefficients of the three angles": ("mean",), "angle-dependent remainder only": ("remainder",),
                                                                           "FiLM off (gamma = beta = 0)": ("identity",)}
            res["metadata_and_coefficient_variants"] = {}
            for name, variant in variants.items():
                vp, vl, _ = run_model(net, variant=variant)
                vs = score(vp[2.0])
                point = metrics.point_scores(vs)
                at_clean, retuned = counts(vs, clean_t, every), counts(vs, best_threshold(vs), every)
                res["metadata_and_coefficient_variants"][name] = {"irap": float(point["irap"]), "ap": float(point["ap"]), "f1_at_clean_threshold": at_clean["f1"],
                                                                 "precision_at_clean_threshold": at_clean["precision"], "recall_at_clean_threshold": at_clean["recall"],
                                                                 "f1_threshold_chosen_again": retuned["f1"], "localization_median_px": at_clean["localization_px"].get("median"),
                                                                 "localization_rmse_px": at_clean["localization_px"].get("rmse"), "validation_loss": float(vl["loss"])}
                table.append({"model": NAMES[config_id], "fit": config_id, "seed": 0, "epoch": epoch, "suppression_px": 2.0, "evaluation": name, "schedule": "cosine, 15 epochs, 1e-4 to 1e-6",
                              "irap": float(point["irap"]), "ap": float(point["ap"]), "threshold_logit": clean_t, "precision": at_clean["precision"], "recall": at_clean["recall"], "f1": at_clean["f1"],
                              "fp_per_frame": at_clean["fp_per_frame"], "localization_median_px": at_clean["localization_px"].get("median"), "validation_loss": float(vl["loss"])})
                core.log(f"{label}, {name}: IR-AP {point['irap']:.4f} AP {point['ap']:.4f} F1 at the clean threshold {at_clean['f1']:.4f}, chosen again {retuned['f1']:.4f}")
        results[label] = res
        del net

    # ---- common operating point: the false positives per frame of the baseline at epoch 15 (2 px, best F1)
    reference = f"{NAMES['A1']}, epoch 15"
    s0, t0, _ = scored[reference]
    fp_common = int(((s0.pred["score"] >= t0) & (s0.pred_ref < 0)).sum())
    for label, (s, t, pred) in scored.items():
        tc = threshold_for_fp(s, fp_common)
        found = np.isfinite(found_distance(s, tc))
        block = {"false_positives_per_frame": fp_common / len(val), "recall": float(found.mean()), "recall_by_peak_group": {k: float(found[m].mean()) if m.any() else None for k, m in PEAK_GROUPS.items()},
                 "pairs": {}}
        for name, sel in PAIR_GROUPS.items():
            entry = {}
            for a in (None,) + ANGLES:
                m = sel if a is None else sel & (alpha[ref_frame[pi]] == a)
                two, one = found[pi[m]] & found[pj[m]], found[pi[m]] ^ found[pj[m]]
                entry["all" if a is None else f"{a:g} mrad"] = {"pairs": int(m.sum()), "two_distinct_detections": float(two.mean()) if m.any() else None,
                                                               "one_detection": float(one.mean()) if m.any() else None, "neither": float((~two & ~one).mean()) if m.any() else None}
            block["pairs"][name] = entry
        results[label]["by_suppression"]["2 px"]["at_common_false_positives_per_frame"] = block

# ---- paired differences to the baseline over crystals (epoch 15, 2 px)
pc = pd.DataFrame(per_crystal)
paired = {}
if len(pc) and (pc["model"] == NAMES["A1"]).any():
    base = pc[pc["model"] == NAMES["A1"]].set_index("crystal")
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(base), (5000, len(base)))
    for name in pc["model"].unique():
        if name == NAMES["A1"]:
            continue
        other = pc[pc["model"] == name].set_index("crystal").loc[base.index]
        paired[name] = {}
        for col in ("irap", "ap", "f1", "recall", "precision", "recall_added", "recall_a7", "localization_median_px"):
            d = (other[col] - base[col]).to_numpy()
            boot = d[draws].mean(axis=1)
            paired[name][col] = {"mean_difference": float(d.mean()), "interval_95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "better_in": int((d > 0).sum()), "crystals": int(len(d))}

# ---- learning curves of every epoch
curves = []
for config_id in NAMES:
    path = runs / "fits" / f"{config_id}_s0" / "history.json"
    if not path.exists():
        continue
    h = core.read_json(path)
    for v in h["val"]:
        rows = [r for r in h["train"] if (v["epoch"] - 1) * 1683 < r["update"] <= v["epoch"] * 1683]
        curves.append({"model": NAMES[config_id], "epoch": v["epoch"], "irap": v["irap"], "ap": v["ap"], "validation_loss": v["loss_loss"], "validation_heatmap_lv0": v["loss_heatmap_lv0"],
                       "validation_flow": v["loss_flow"], "training_loss_epoch_mean": float(np.mean([r["loss"] for r in rows])) if rows else None,
                       "learning_rate_end_of_epoch": rows[-1]["lr"] if rows else None, "candidates_per_frame": v["candidates_per_frame"],
                       "seconds_per_update": float(np.mean([r["s_per_update"] for r in rows])) if rows else None})

suffix = "_dryrun" if DRYRUN else ""
out = {"run": RUN, "schedule": "complete cosine, 1e-4 to 1e-6 over 15 epochs; not comparable as a controlled comparison with the truncated-schedule runs in <runs>/a8",
       "split": "validation (20 crystals); the test split was not read", "frames": int(len(val)), "peaks": int(len(ref_rc)), "labels_digest": a8.labels_info(cfg)["digest"],
       "peak_groups": {k: int(m.sum()) for k, m in PEAK_GROUPS.items()}, "pair_groups": {k: int(m.sum()) for k, m in PAIR_GROUPS.items()},
       "threshold_rule": "best F1 over all validation frames, per model", "common_operating_point": f"false positives per frame of '{reference}' at its best-F1 threshold",
       "average_precision_variants": "precision by detection counts in all four; they differ only in the recall weight of a matched peak",
       "models": results, "paired_differences_to_the_baseline_epoch_15": paired, "commit": core.git_commit(), "time": core.utc_now()}
core.write_json(runs / f"evaluation{suffix}.json", out)
pd.DataFrame(table).to_csv(runs / f"results_table{suffix}.csv", index=False)
pc.to_csv(runs / f"results_per_crystal{suffix}.csv", index=False)
pd.DataFrame(curves).to_csv(runs / f"curves{suffix}.csv", index=False)
t = pd.DataFrame(table)
print(t[t["evaluation"] == "correct metadata"][["model", "epoch", "suppression_px", "irap", "ap", "f1", "precision", "recall", "fp_per_frame", "localization_median_px"]].round(4).to_string(index=False))
for label, (s, tt, pred) in scored.items():
    b = results[label]["by_suppression"]["2 px"]
    if "epoch 15" in label:
        print(f"{label}: AP variants {dict((k[:28], round(v, 4)) for k, v in b['average_precision_by_recall_weight'].items())} | recall A7 {b['peak_groups']['also an A7 label']['recall']:.4f} "
              f"added {b['peak_groups']['added by A8']['recall']:.4f} | pairs two detections: " + "; ".join(
                  f"{k[:22]} {v['all']['two_distinct_detections']:.3f}" for k, v in b["at_common_false_positives_per_frame"]["pairs"].items()))
for name, d in paired.items():
    print(f"{name} minus baseline: " + "; ".join(f"{k} {v['mean_difference']:+.4f} [{v['interval_95'][0]:+.4f}, {v['interval_95'][1]:+.4f}]" for k, v in d.items() if k in ("irap", "ap", "f1", "recall_added")))
