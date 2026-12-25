#!/usr/bin/env python
"""FiLM against the baseline on the VALIDATION frames, with one protocol. The test split is not read.

    python launch/film_evaluate.py

Models: the baseline A1_s0 at epoch 25 (its best checkpoint) and the FiLM fit A1f_s0 at epoch 25 and at its best epoch.
For each: IR-AP, AP; precision, recall, F1 and counts at the best-F1 threshold; localization of matched detections at a
common recall; the same by convergence angle and by thickness band; recall by normalized separation of neighbouring
labels, rho = d / (2 R), with the share of pairs whose two members are both found. For the FiLM model also: the scores
when a wrong angle is supplied (counterfactual), the size of the learned coefficients per angle, parameter count and
inference time. Writes ``<runs>/film/evaluation.json``.
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("TMPDIR", "/mnt/data/tmp")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from bragg_spotiflow import core, metrics, train  # noqa: E402
from bragg_spotiflow import film as film_mod  # noqa: E402
from bragg_spotiflow import model as model_mod  # noqa: E402

cfg = core.load_config("ec2")
runs = cfg["machine"]["runs"]
FILM_DIR = runs / "film" / "fits" / "A1f_s0"
MODELS = [("baseline, epoch 25", runs / "fits" / "A1_s0" / "best.pt", "A1", 25),
          ("FiLM, epoch 25", FILM_DIR / "resume_0042075.pt", "A1f", 25),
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


def evaluate(net, label):
    start = time.time()
    pred, losses = train.predict(cfg, net, val, context["dataset"], device, with_loss=loss_kwargs)
    seconds = time.time() - start
    s = metrics.score(pred, val, context["group_index"][val], context["n_groups"], context["centres"], radius=float(cfg["decode"]["match_radius_px"]))
    point = metrics.point_scores(s)
    return s, {"irap": point["irap"], "ap": point["ap"], "candidates_per_frame": point["candidates_per_frame"],
               "validation_losses": {k: float(v) for k, v in losses.items()}, "heatmap_loss_all_levels": float(sum(losses[f"heatmap_lv{i}"] for i in range(4))),
               "seconds_per_frame_with_decoding": seconds / len(val)}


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
manifest = context["manifest"].set_index("frame").loc[val]
alpha, thickness = manifest["alpha_mrad"].to_numpy(float), manifest["thickness_A"].to_numpy(float)
device = torch.device("cuda")
loss_kwargs = {"pos_weight": float(cfg["loss"]["pos_weight"]), "positive_threshold": float(cfg["loss"]["positive_threshold"])}
results, scored, nets = {}, {}, {}
with core.run_lock(cfg):
    for label, path, config_id, epoch in MODELS:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        update = ck["update"] if "update" in ck else ck["state"]["update"]
        assert epoch is None or update == epoch * 1683, (label, update)
        net = model_mod.build_model(config_id, 0)
        net.load_state_dict(ck["model"])
        net = net.to(device).eval()
        s, r = evaluate(net, label)
        r |= {"file": str(path), "epoch": update // 1683, "parameters": sum(p.numel() for p in net.parameters())}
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
    common_tp = int(0.9 * min(int(((s.pred["score"] >= best_threshold(s)) & (s.pred_ref >= 0)).sum()) for k, s in scored.items() if "epoch 25" in k))
    for label, s in scored.items():
        results[label]["best_f1"] = breakdown(s, best_threshold(s))
        results[label]["common_recall"] = breakdown(s, threshold_for_tp(s, common_tp))

    # counterfactual metadata for the FiLM model at epoch 25: the same images with another angle supplied
    net = nets["FiLM, epoch 25"]
    true_alpha_for = film_mod.alpha_for
    counter = {}
    cases = {f"every frame told {a:g} mrad": (lambda n, d, frames, a=a: [a] * len(frames)) for a in ANGLES}
    cases["angles shuffled between frames"] = lambda n, d, frames: film_mod.shuffled_alpha([int(f) for f in frames])
    for name, fn in cases.items():
        film_mod.alpha_for = fn
        try:
            s, r = evaluate(net, name)
        finally:
            film_mod.alpha_for = true_alpha_for
        t = best_threshold(s)
        every_f, every_r = np.ones(len(val), bool), np.ones(len(s.ref_frame), bool)
        counter[name] = {"irap": r["irap"], "ap": r["ap"], "best_f1": summary(s, t, every_f, every_r)["f1"],
                         "f1_by_true_angle": {f"{a:g} mrad": summary(s, t, alpha == a, (alpha == a)[s.ref_frame])["f1"] for a in ANGLES}}
        core.log(f"counterfactual, {name}: IR-AP {r['irap']:.4f}")
    results["FiLM, epoch 25"]["counterfactual_metadata"] = counter

    # learned coefficients per angle
    with torch.no_grad():
        coeff = net.coefficients(list(ANGLES))
    names = ["encoder"] * 12 + ["bottleneck"] * 3 + ["decoder"] * 12
    layers = []
    for k, ((g, b), part) in enumerate(zip(coeff, names)):
        layers.append({"layer": k, "part": part, "channels": int(g.shape[1]),
                       "mean_abs_gamma": [float(g[i].abs().mean()) for i in range(3)], "mean_abs_beta": [float(b[i].abs().mean()) for i in range(3)],
                       "gamma_change_1_to_4_mrad": float((g[2] - g[0]).abs().mean()), "beta_change_1_to_4_mrad": float((b[2] - b[0]).abs().mean())})
    results["FiLM, epoch 25"]["film"] = {"angles_mrad": list(ANGLES), "film_parameters": net.n_film_parameters, "layers": layers,
                                         "normalization": {"log_radius_mean": float(net.meta_mean), "log_radius_std": float(net.meta_std)}}

out = {"frames": int(len(val)), "split": "validation (20 crystals); the test split was not read", "labels": int(len(s0.ref_frame)), "common_true_positives": common_tp,
       "match_radius_px": float(cfg["decode"]["match_radius_px"]), "disk_radius_px": {f"{a:g} mrad": float(film_mod.disk_radius_px(a)) for a in ANGLES},
       "commit": core.git_commit(), "time": core.utc_now(), "models": results}
core.write_json(runs / "film" / "evaluation.json", out)
for label, r in results.items():
    b, c = r["best_f1"]["all"], r["common_recall"]["all"]
    print(f"\n== {label} (epoch {r['epoch']}): IR-AP {r['irap']:.4f} AP {r['ap']:.4f} | heatmap {r['heatmap_loss_all_levels']:.4f} flow {r['validation_losses']['flow']:.4f} | "
          f"F1 {b['f1']:.4f} P {b['precision']:.4f} R {b['recall']:.4f} TP {b['tp_per_frame']:.1f} FP {b['fp_per_frame']:.1f} | "
          f"loc at common recall: median {c['localization_px']['median']:.4f} rmse {c['localization_px']['rmse']:.4f} p95 {c['localization_px']['p95']:.4f} | {1e3 * r['seconds_per_frame_with_decoding']:.1f} ms/frame")
    print("   by angle (F1, recall, loc rmse):", {k: (round(v["f1"], 4), round(v["recall"], 4), round(v["localization_px"]["rmse"], 4)) for k, v in r["best_f1"]["by_angle"].items()})
    print("   by thickness (F1, recall):", {k: (round(v["f1"], 4), round(v["recall"], 4)) for k, v in r["best_f1"]["by_thickness"].items()})
    print("   by separation (labels, recall, both found):", [(x["rho"], x["labels"], round(x["recall"], 4), round(x["both_members_of_the_pair_found"], 4)) for x in r["best_f1"]["by_separation"]])
    if "counterfactual_metadata" in r:
        print("   counterfactual:", {k: (round(v["irap"], 4), round(v["best_f1"], 4)) for k, v in r["counterfactual_metadata"].items()})
        f = r["film"]["layers"]
        print("   coefficients: mean |gamma| by part", {p: round(float(np.mean([np.mean(x["mean_abs_gamma"]) for x in f if x["part"] == p])), 4) for p in ("encoder", "bottleneck", "decoder")},
              "| change 1 -> 4 mrad", {p: round(float(np.mean([x["gamma_change_1_to_4_mrad"] for x in f if x["part"] == p])), 4) for p in ("encoder", "bottleneck", "decoder")})
