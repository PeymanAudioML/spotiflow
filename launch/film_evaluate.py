#!/usr/bin/env python
"""FiLM against the baseline on the VALIDATION frames, with one protocol. The test split is not read.

    python launch/film_evaluate.py

Models: the baseline A1_s0 at epoch 25 (its best checkpoint) and the FiLM fit A1f_s0 at epoch 25 and at its best epoch.
For each: IR-AP, AP; precision, recall, F1 and counts at the best-F1 threshold; localization of matched detections at a
common recall; the same by convergence angle and by thickness band; recall by normalized separation of neighbouring
labels, rho = d / (2 R), with the share of pairs whose two members are both found. For the FiLM model also: the scores
when a wrong angle is supplied (counterfactual), the size of the learned coefficients per angle, parameter count and
inference time. Writes ``<runs>/film/evaluation.json``.

Added for the verification of 25 December 2026: detection from the heatmap alone (integer maxima, before the flow
refinement) next to detection after the refinement; the decoded displacement error in pixels near centres; the
localization on the labels that the baseline and the FiLM model both find; the loss terms split into the pixels inside
a label's Gaussian and the rest, with the smallest value the heatmap term can take (entropy of the soft targets); and
the same losses in eval mode on 1,500 training frames (every 18th), for the gap between training and validation.

    FILM_EVAL_DRYRUN=<FiLM checkpoint> python launch/film_evaluate.py     # CPU, 45 frames, no lock: a test of this script
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("TMPDIR", "/mnt/data/tmp")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as TF  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from bragg_spotiflow import core, data, metrics, train  # noqa: E402
from bragg_spotiflow import film as film_mod  # noqa: E402
from bragg_spotiflow import model as model_mod  # noqa: E402

cfg = core.load_config("ec2")
runs = cfg["machine"]["runs"]
FILM_DIR = runs / "film" / "fits" / "A1f_s0"
DRYRUN = os.environ.get("FILM_EVAL_DRYRUN")
# FILM_EVAL_CHECKPOINT=<file> FILM_EVAL_TAG=<name>: evaluate another FiLM checkpoint as the main FiLM model (the fit was
# stopped at epoch 15 on 25 December 2026), output evaluation_<name>.json.
OTHER = os.environ.get("FILM_EVAL_CHECKPOINT")
TAG = os.environ.get("FILM_EVAL_TAG", "")
FILM_LABEL = "FiLM, evaluated checkpoint" if (OTHER or DRYRUN) else "FiLM, epoch 25"
MODELS = [("baseline, epoch 25", runs / "fits" / "A1_s0" / "best.pt", "A1", 25),
          (FILM_LABEL, Path(OTHER or DRYRUN) if (OTHER or DRYRUN) else FILM_DIR / "resume_0042075.pt", "A1f", None if (OTHER or DRYRUN) else 25),
          ("FiLM, best epoch", FILM_DIR / "best.pt", "A1f", None)]
RHO = [(1.0, 1e9, "over 1 (no overlap)"), (0.75, 1.0, "0.75 to 1 (mild)"), (0.5, 0.75, "0.5 to 0.75 (moderate)"), (0.0, 0.5, "under 0.5 (severe)")]
THICK = [(20, 100, "20 to 100 A"), (120, 300, "120 to 300 A"), (320, 500, "320 to 500 A")]
ANGLES = (1.0, 2.0, 4.0)


def localization(d):
    d = np.asarray(d, np.float64)
    if len(d) == 0:
        return {"n": 0}
    return {"n": int(len(d)), "mean": float(d.mean()), "median": float(np.median(d)), "rmse": float(np.sqrt((d ** 2).mean())), "p95": float(np.percentile(d, 95))}


def best_threshold(s):
    order = np.argsort(-s.pred["score"].astype(np.float64), kind="stable")
    sc, hit = s.pred["score"][order], (s.pred_ref >= 0)[order]
    last = np.r_[sc[1:] != sc[:-1], True]
    cum = np.cumsum(hit)[last].astype(np.float64)
    seen = np.flatnonzero(last) + 1.0
    return float(sc[last][int(np.argmax(2 * cum / (seen + len(s.ref_frame))))])


def threshold_for_tp(s, n_tp):
    order = np.argsort(-s.pred["score"].astype(np.float64), kind="stable")
    k = int(np.searchsorted(np.cumsum((s.pred_ref >= 0)[order]), n_tp))
    return float(s.pred["score"][order][min(k, len(order) - 1)])


def summary(s, t, frames_on, ref_on):
    """Scores at threshold t restricted to the frames (Boolean per frame) and references (Boolean per reference) given."""
    on = (s.pred["score"] >= t) & frames_on[s.pred_frame]
    tp = on & (s.pred_ref >= 0)
    n_tp, n_ref, n_frames = int(tp.sum()), int(ref_on.sum()), int(frames_on.sum())
    fp = int(on.sum()) - n_tp
    p, r = n_tp / max(n_tp + fp, 1), n_tp / max(n_ref, 1)
    return {"frames": n_frames, "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-300), "tp_per_frame": n_tp / max(n_frames, 1),
            "fp_per_frame": fp / max(n_frames, 1), "fn_per_frame": (n_ref - n_tp) / max(n_frames, 1), "localization_px": localization(s.pred_distance[tp])}


def evaluate(net, label, anchors=False):
    start = time.time()
    pred, losses = train.predict(cfg, net, val, context["dataset"], device, with_loss=loss_kwargs)
    seconds = time.time() - start
    s = metrics.score(pred, val, context["group_index"][val], context["n_groups"], context["centres"], radius=float(cfg["decode"]["match_radius_px"]))
    point = metrics.point_scores(s)
    r = {"irap": point["irap"], "ap": point["ap"], "candidates_per_frame": point["candidates_per_frame"],
         "validation_losses": {k: float(v) for k, v in losses.items()}, "heatmap_loss_all_levels": float(sum(losses[f"heatmap_lv{i}"] for i in range(4))),
         "seconds_per_frame_with_decoding": seconds / len(val)}
    if anchors:                 # the same candidates scored at their integer heatmap maxima, that is without the flow refinement
        sa = metrics.score(pred, val, context["group_index"][val], context["n_groups"], context["centres"], radius=float(cfg["decode"]["match_radius_px"]),
                           use_anchor=True)
        pa = metrics.point_scores(sa)
        every_f, every_r = np.ones(len(val), bool), np.ones(len(sa.ref_frame), bool)
        t_own, t_ref = best_threshold(sa), best_threshold(s)
        both = (s.pred_ref >= 0) & (sa.pred_ref >= 0) & (s.pred["score"] >= t_ref)
        r["heatmap_only"] = {"irap": pa["irap"], "ap": pa["ap"], "best_f1": summary(sa, t_own, every_f, every_r) | {"threshold_logit": t_own},
                             "at_the_refined_threshold": summary(sa, t_ref, every_f, every_r),
                             "by_angle_at_the_refined_threshold": {f"{a:g} mrad": summary(sa, t_ref, alpha == a, (alpha == a)[sa.ref_frame]) for a in ANGLES},
                             "candidates_matched_both_ways": {"n": int(both.sum()), "localization_px_heatmap_only": localization(sa.pred_distance[both]),
                                                              "localization_px_refined": localization(s.pred_distance[both])},
                             "share_of_detections_refined": float(pred["refined"][pred["score"] >= t_ref].mean())}
    return s, r


@torch.no_grad()
def region_losses(net, frames, batch=32):
    """Loss terms of ``frames`` in eval mode, with the level-0 heatmap term and the flow term split into the pixels
    inside a label's Gaussian (target >= positive_threshold) and the rest, the smallest value the heatmap terms can take
    for these targets (prediction = target: the entropy of the soft targets, with the loss weights), and the unweighted
    flow error in each region. Sums over frames of numerators and denominators (one masked mean over all frames)."""
    net.eval()
    pw, thr = loss_kwargs["pos_weight"], loss_kwargs["positive_threshold"]
    acc = {}

    def add(key, value):
        acc[key] = acc.get(key, 0.0) + float(value)

    dataset = context["dataset"]
    for raw in data.loader(dataset, [frames[i:i + batch] for i in range(0, len(frames), batch)], cfg["machine"]["workers"]):
        b = data.unpack(raw, device)
        out = film_mod.forward(net, b["img"], dataset, [int(f) for f in b["frame"]])
        targets = [y.float() for y in b["heatmaps"]]
        logits = [z.float() for z in out["heatmaps"][:len(targets)]]
        masks = model_mod.level_masks(b["valid"], len(logits))
        weight = 1.0 + pw * torch.max(targets[0] >= thr, logits[0] >= thr).float()
        inside, outside = masks[0] & (targets[0] >= thr), masks[0] & ~(targets[0] >= thr)
        for lv, (z, y, v) in enumerate(zip(logits, targets, masks)):
            bce = TF.binary_cross_entropy_with_logits(z, y, reduction="none") / 4**lv
            yc = y.clamp(0.0, 1.0)
            entropy = -(torch.xlogy(yc, yc) + torch.xlogy(1.0 - yc, 1.0 - yc)) / 4**lv
            add(f"hm{lv}", ((bce * weight if lv == 0 else bce) * v).sum())
            add(f"floor{lv}", ((entropy * (1.0 + pw * (yc >= thr).float()) if lv == 0 else entropy) * v).sum())
            add(f"n{lv}", v.sum())
            if lv == 0:
                add("hm0_inside", (bce * weight * inside).sum()), add("hm0_outside", (bce * weight * outside).sum())
        err = (out["flow"].float() - b["flow"].float()).abs()
        add("flow_inside", (err * weight * inside).sum()), add("flow_outside", (err * weight * outside).sum())
        add("err_inside", (err * inside).sum()), add("err_outside", (err * outside).sum())
        add("px_inside", inside.sum()), add("px_outside", outside.sum())
    r = {f"heatmap_lv{lv}": acc[f"hm{lv}"] / acc[f"n{lv}"] for lv in range(4)}
    r["heatmap_all_levels"] = sum(r.values())
    r["heatmap_floor_lv0"] = acc["floor0"] / acc["n0"]
    r["heatmap_floor_all_levels"] = sum(acc[f"floor{lv}"] / acc[f"n{lv}"] for lv in range(4))
    r["heatmap_lv0_inside_gaussians"], r["heatmap_lv0_outside_gaussians"] = acc["hm0_inside"] / acc["n0"], acc["hm0_outside"] / acc["n0"]
    r["flow"] = (acc["flow_inside"] + acc["flow_outside"]) / (3.0 * acc["n0"])
    r["flow_inside_gaussians"], r["flow_outside_gaussians"] = acc["flow_inside"] / (3.0 * acc["n0"]), acc["flow_outside"] / (3.0 * acc["n0"])
    r["flow_mean_abs_error_inside"], r["flow_mean_abs_error_outside"] = acc["err_inside"] / (3.0 * acc["px_inside"]), acc["err_outside"] / (3.0 * acc["px_outside"])
    r["share_of_valid_pixels_inside_gaussians"] = acc["px_inside"] / acc["n0"]
    r["total"] = r["heatmap_all_levels"] + r["flow"]
    r["frames"] = int(len(frames))
    return r


def breakdown(s, t):
    every_f, every_r = np.ones(len(val), bool), np.ones(len(s.ref_frame), bool)
    out = {"threshold_logit": t, "all": summary(s, t, every_f, every_r), "by_angle": {}, "by_thickness": {}, "by_separation": []}
    for a in ANGLES:
        f = alpha == a
        out["by_angle"][f"{a:g} mrad"] = summary(s, t, f, f[s.ref_frame])
    for lo, hi, name in THICK:
        f = (thickness >= lo) & (thickness <= hi)
        out["by_thickness"][name] = summary(s, t, f, f[s.ref_frame])
    found = np.zeros(len(s.ref_frame), bool)
    tp = (s.pred["score"] >= t) & (s.pred_ref >= 0)
    found[s.pred_ref[tp]] = True
    dist = np.full(len(s.ref_frame), np.nan)
    dist[s.pred_ref[tp]] = s.pred_distance[tp]
    # weak and strong reflections: quartiles of the label strength I_G (dataPots) over all validation labels
    out["by_strength"] = []
    for q in range(4):
        ms = (s.ref_strength >= strength_edges[q]) & (s.ref_strength < strength_edges[q + 1])
        out["by_strength"].append({"quartile": q + 1, "I_G_from": float(strength_edges[q]), "I_G_to": float(strength_edges[q + 1]), "labels": int(ms.sum()),
                                   "recall": float(found[ms].mean()) if ms.any() else None, "localization_px": localization(dist[ms & found]),
                                   "recall_by_angle": {f"{a:g} mrad": float(found[ms & (alpha[s.ref_frame] == a)].mean()) for a in ANGLES}})
    out["by_angle_and_thickness"] = {}
    for a in ANGLES:
        for lo, hi, name in THICK:
            f = (alpha == a) & (thickness >= lo) & (thickness <= hi)
            r = summary(s, t, f, f[s.ref_frame])
            out["by_angle_and_thickness"][f"{a:g} mrad, {name}"] = {k: r[k] for k in ("frames", "precision", "recall", "f1")} | {"localization_rmse_px": r["localization_px"].get("rmse")}
    for lo, hi, name in RHO:
        m = (rho >= lo) & (rho < hi)
        both = found[m] & found[partner[m]]
        one = found[m] ^ found[partner[m]]
        row = {"rho": name, "labels": int(m.sum()), "recall": float(found[m].mean()) if m.any() else None,
               "both_members_of_the_pair_found": float(both.mean()) if m.any() else None, "exactly_one_found": float(one.mean()) if m.any() else None,
               "localization_px": localization(dist[m & found]), "by_angle": {}}
        for a in ANGLES:
            ma = m & (alpha[s.ref_frame] == a)
            row["by_angle"][f"{a:g} mrad"] = {"labels": int(ma.sum()), "recall": float(found[ma].mean()) if ma.any() else None,
                                              "both_members_of_the_pair_found": float((found[ma] & found[partner[ma]]).mean()) if ma.any() else None}
        out["by_separation"].append(row)
    return out


context = train.make_context(cfg)
val = np.asarray(context["val_frames"])
train_sample = np.asarray(context["train_frames"])[::18]          # 1,496 training frames, for the eval-mode training loss
if DRYRUN:
    val, train_sample = val[::34], train_sample[::50]
    cfg["machine"]["workers"] = 0
manifest = context["manifest"].set_index("frame").loc[val]
alpha, thickness = manifest["alpha_mrad"].to_numpy(float), manifest["thickness_A"].to_numpy(float)
device = torch.device("cpu" if DRYRUN else "cuda")
loss_kwargs = {"pos_weight": float(cfg["loss"]["pos_weight"]), "positive_threshold": float(cfg["loss"]["positive_threshold"])}
loss_kwargs_px = loss_kwargs | {"flow_metrics": True, "sigma": float(cfg["targets"]["sigma"])}
results, scored, nets = {}, {}, {}
import contextlib  # noqa: E402
with (contextlib.nullcontext() if DRYRUN else core.run_lock(cfg)):
    for label, path, config_id, epoch in MODELS:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        update = ck["update"] if "update" in ck else ck["state"]["update"]
        assert epoch is None or update == epoch * 1683, (label, update)
        net = model_mod.build_model(config_id, 0)
        net.load_state_dict(ck["model"])
        net = net.to(device).eval()
        s, r = evaluate(net, label, anchors=True)
        r |= {"file": str(path), "epoch": update // 1683, "update": update, "parameters": sum(p.numel() for p in net.parameters())}
        _, px = train.predict(cfg, net, val, context["dataset"], device, with_loss=loss_kwargs_px)
        r["decoded_displacement_near_centres_px"] = {"mean": float(px["flow_px"]), "rmse": float(np.sqrt(px["flow_px_sq"])), "rejected_share": float(px["flow_px_rejected"])}
        r["decoded_displacement_by_angle_px"] = {}
        for a in ANGLES:
            _, pxa = train.predict(cfg, net, val[alpha == a], context["dataset"], device, with_loss=loss_kwargs_px)
            r["decoded_displacement_by_angle_px"][f"{a:g} mrad"] = {"mean": float(pxa["flow_px"]), "rmse": float(np.sqrt(pxa["flow_px_sq"])),
                                                                    "rejected_share": float(pxa["flow_px_rejected"]), "flow_loss": float(pxa["flow"]),
                                                                    "heatmap_lv0": float(pxa["heatmap_lv0"]), "total": float(pxa["loss"])}
        r["loss_terms_validation"] = region_losses(net, val)
        r["loss_terms_training_sample_eval_mode"] = region_losses(net, train_sample)
        results[label], scored[label], nets[label] = r, s, net
        core.log(f"{label} (epoch {update // 1683}): IR-AP {r['irap']:.4f} AP {r['ap']:.4f}")

    # separation of every label from its nearest neighbour, in units of the disk diameter of its frame
    s0 = scored["baseline, epoch 25"]
    starts = np.searchsorted(s0.ref_frame, np.arange(len(val) + 1))
    rho = np.full(len(s0.ref_frame), np.inf)
    partner = np.arange(len(s0.ref_frame))
    for i in range(len(val)):
        rc = s0.ref_rc[starts[i]:starts[i + 1]]
        if len(rc) > 1:
            d, j = cKDTree(rc).query(rc, k=2)
            rho[starts[i]:starts[i + 1]] = d[:, 1] / (2.0 * film_mod.disk_radius_px(alpha[i]))
            partner[starts[i]:starts[i + 1]] = starts[i] + j[:, 1]
    strength_edges = np.quantile(s0.ref_strength, [0.0, 0.25, 0.5, 0.75, 1.0])
    strength_edges[-1] = np.inf
    common_tp = int(0.9 * min(int(((s.pred["score"] >= best_threshold(s)) & (s.pred_ref >= 0)).sum()) for k, s in scored.items() if k in ("baseline, epoch 25", FILM_LABEL)))
    for label, s in scored.items():
        results[label]["best_f1"] = breakdown(s, best_threshold(s))
        results[label]["common_recall"] = breakdown(s, threshold_for_tp(s, common_tp))

    # localization on the labels that the baseline and the FiLM model (epoch 25) both find, each at its best-F1 threshold
    sa, sb = scored["baseline, epoch 25"], scored[FILM_LABEL]

    def found_distance(s):
        tp = (s.pred["score"] >= best_threshold(s)) & (s.pred_ref >= 0)
        d = np.full(len(s.ref_frame), np.nan)
        d[s.pred_ref[tp]] = s.pred_distance[tp]
        return d
    da, db = found_distance(sa), found_distance(sb)
    common = np.isfinite(da) & np.isfinite(db)
    common_refs = {"labels": int(len(da)), "found_by_both": int(common.sum()), "found_by_baseline_only": int((np.isfinite(da) & ~np.isfinite(db)).sum()),
                   "found_by_film_only": int((~np.isfinite(da) & np.isfinite(db)).sum()), "found_by_neither": int((~np.isfinite(da) & ~np.isfinite(db)).sum()),
                   "baseline": localization(da[common]), "film": localization(db[common]),
                   "share_where_film_is_closer": float((db[common] < da[common]).mean()) if common.any() else None, "by_angle": {}}
    for a in ANGLES:
        ma = common & (alpha[sa.ref_frame] == a)
        common_refs["by_angle"][f"{a:g} mrad"] = {"baseline": localization(da[ma]), "film": localization(db[ma])}
    results[FILM_LABEL]["labels_found_by_baseline_and_film"] = common_refs

    # counterfactual metadata for the FiLM model at epoch 25: the same images with another angle supplied
    net = nets[FILM_LABEL]
    true_alpha_for = film_mod.alpha_for
    counter = {}
    cases = {f"every frame told {a:g} mrad": (lambda n, d, frames, a=a: [a] * len(frames)) for a in ANGLES}
    cases["angles shuffled between frames"] = lambda n, d, frames: film_mod.shuffled_alpha([int(f) for f in frames])
    cases["FiLM forced to the identity (gamma = beta = 0)"] = None
    for name, fn in cases.items():
        if fn is None:          # true angles, coefficients replaced by zeros: the trained backbone without its modulation
            true_coefficients = net.coefficients
            net.coefficients = lambda a: [(torch.zeros_like(g), torch.zeros_like(b)) for g, b in true_coefficients(a)]
        else:
            film_mod.alpha_for = fn
        try:
            s, r = evaluate(net, name)
        finally:
            film_mod.alpha_for = true_alpha_for
            if fn is None:
                del net.coefficients
        t = best_threshold(s)
        every_f, every_r = np.ones(len(val), bool), np.ones(len(s.ref_frame), bool)
        counter[name] = {"irap": r["irap"], "ap": r["ap"], "best_f1": summary(s, t, every_f, every_r)["f1"],
                         "heatmap_lv0": r["validation_losses"]["heatmap_lv0"], "flow": r["validation_losses"]["flow"], "total": r["validation_losses"]["loss"],
                         "f1_by_true_angle": {f"{a:g} mrad": summary(s, t, alpha == a, (alpha == a)[s.ref_frame])["f1"] for a in ANGLES}}
        core.log(f"counterfactual, {name}: IR-AP {r['irap']:.4f}")
    results[FILM_LABEL]["counterfactual_metadata"] = counter

    # learned coefficients per angle
    with torch.no_grad():
        coeff = net.coefficients(list(ANGLES))
    names = ["encoder"] * 12 + ["bottleneck"] * 3 + ["decoder"] * 12
    layers = []
    for k, ((g, b), part) in enumerate(zip(coeff, names)):
        layers.append({"layer": k, "part": part, "channels": int(g.shape[1]),
                       "mean_abs_gamma": [float(g[i].abs().mean()) for i in range(3)], "mean_abs_beta": [float(b[i].abs().mean()) for i in range(3)],
                       "gamma_change_1_to_4_mrad": float((g[2] - g[0]).abs().mean()), "beta_change_1_to_4_mrad": float((b[2] - b[0]).abs().mean())})
    results[FILM_LABEL]["film"] = {"angles_mrad": list(ANGLES), "film_parameters": net.n_film_parameters, "layers": layers,
                                         "normalization": {"log_radius_mean": float(net.meta_mean), "log_radius_std": float(net.meta_std)}}

out = {"frames": int(len(val)), "split": "validation (20 crystals); the test split was not read", "labels": int(len(s0.ref_frame)), "common_true_positives": common_tp,
       "match_radius_px": float(cfg["decode"]["match_radius_px"]), "disk_radius_px": {f"{a:g} mrad": float(film_mod.disk_radius_px(a)) for a in ANGLES},
       "commit": core.git_commit(), "time": core.utc_now(), "models": results}
core.write_json(runs / "film" / ("evaluation_dryrun.json" if DRYRUN else f"evaluation_{TAG}.json" if TAG else "evaluation.json"), out)
for label, r in results.items():
    b, c = r["best_f1"]["all"], r["common_recall"]["all"]
    print(f"\n== {label} (epoch {r['epoch']}): IR-AP {r['irap']:.4f} AP {r['ap']:.4f} | heatmap {r['heatmap_loss_all_levels']:.4f} flow {r['validation_losses']['flow']:.4f} | "
          f"F1 {b['f1']:.4f} P {b['precision']:.4f} R {b['recall']:.4f} TP {b['tp_per_frame']:.1f} FP {b['fp_per_frame']:.1f} | "
          f"loc at common recall: median {c['localization_px']['median']:.4f} rmse {c['localization_px']['rmse']:.4f} p95 {c['localization_px']['p95']:.4f} | {1e3 * r['seconds_per_frame_with_decoding']:.1f} ms/frame")
    print("   by angle (F1, recall, loc rmse):", {k: (round(v["f1"], 4), round(v["recall"], 4), round(v["localization_px"]["rmse"], 4)) for k, v in r["best_f1"]["by_angle"].items()})
    print("   by thickness (F1, recall):", {k: (round(v["f1"], 4), round(v["recall"], 4)) for k, v in r["best_f1"]["by_thickness"].items()})
    print("   by label strength quartile, weakest first (recall):", [round(x["recall"], 4) for x in r["best_f1"]["by_strength"]])
    print("   by separation (labels, recall, both found):", [(x["rho"], x["labels"], round(x["recall"], 4), round(x["both_members_of_the_pair_found"], 4)) for x in r["best_f1"]["by_separation"]])
    h, px, lv, lt = r["heatmap_only"], r["decoded_displacement_near_centres_px"], r["loss_terms_validation"], r["loss_terms_training_sample_eval_mode"]
    print(f"   heatmap only: IR-AP {h['irap']:.4f} AP {h['ap']:.4f} F1 {h['best_f1']['f1']:.4f} | same candidates, loc rmse heatmap only {h['candidates_matched_both_ways']['localization_px_heatmap_only']['rmse']:.4f} "
          f"refined {h['candidates_matched_both_ways']['localization_px_refined']['rmse']:.4f} | decoded displacement near centres: mean {px['mean']:.4f} rmse {px['rmse']:.4f} rejected {px['rejected_share']:.3f}")
    print(f"   validation: heatmap lv0 {lv['heatmap_lv0']:.4f} (floor {lv['heatmap_floor_lv0']:.4f}; inside {lv['heatmap_lv0_inside_gaussians']:.4f}, outside {lv['heatmap_lv0_outside_gaussians']:.4f}) "
          f"flow {lv['flow']:.4f} (inside {lv['flow_inside_gaussians']:.4f}, outside {lv['flow_outside_gaussians']:.4f}) | training sample, eval mode: total {lt['total']:.4f} "
          f"heatmap lv0 {lt['heatmap_lv0']:.4f} flow {lt['flow']:.4f} (validation total {lv['total']:.4f})")
    if "labels_found_by_baseline_and_film" in r:
        c = r["labels_found_by_baseline_and_film"]
        print(f"   labels found by both models: {c['found_by_both']} of {c['labels']} (baseline only {c['found_by_baseline_only']}, FiLM only {c['found_by_film_only']}); "
              f"loc median baseline {c['baseline']['median']:.4f} FiLM {c['film']['median']:.4f}; rmse {c['baseline']['rmse']:.4f} / {c['film']['rmse']:.4f}")
    if "counterfactual_metadata" in r:
        print("   counterfactual:", {k: (round(v["irap"], 4), round(v["best_f1"], 4)) for k, v in r["counterfactual_metadata"].items()})
        f = r["film"]["layers"]
        print("   coefficients: mean |gamma| by part", {p: round(float(np.mean([np.mean(x["mean_abs_gamma"]) for x in f if x["part"] == p])), 4) for p in ("encoder", "bottleneck", "decoder")},
              "| change 1 -> 4 mrad", {p: round(float(np.mean([x["gamma_change_1_to_4_mrad"] for x in f if x["part"] == p])), 4) for p in ("encoder", "bottleneck", "decoder")})
