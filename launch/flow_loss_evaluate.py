#!/usr/bin/env python
"""Flow-loss comparison: evaluate saved models on the VALIDATION frames with one protocol. The test split is not read.

    python launch/flow_loss_evaluate.py

For each model: the validation loss terms, the three flow errors measured the same way whatever the training loss
(weighted like the loss), the decoded pixel error near centres, IR-AP and AP, and at the threshold of the best F1:
precision, recall, F1, counts per frame and the localization error of the matched detections (study's decoder and
matcher, unchanged). Localization is also given at a common recall and by the distance from a label to its nearest
neighbour. Writes ``<runs>/flow_loss/evaluation.json``.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("TMPDIR", "/mnt/data/tmp")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from bragg_spotiflow import core, metrics, train  # noqa: E402
from bragg_spotiflow import model as model_mod  # noqa: E402

cfg = core.load_config("ec2")
runs = cfg["machine"]["runs"]
MODELS = [  # label, training flow loss, epoch, file, key of the weights
    ("L1, epoch 25", "l1", 25, runs / "fits" / "A1_s0" / "best.pt", "A1"),
    ("geodesic, epoch 25", "geodesic", 25, runs / "flow_loss" / "fits" / "A1g_s0" / "resume_0042075.pt", "A1g"),
    ("geodesic, epoch 20 (its best)", "geodesic", 20, runs / "flow_loss" / "fits" / "A1g_s0" / "best.pt", "A1g"),
    ("cosine, epoch 15 (stopped there)", "cosine", 15, runs / "flow_loss" / "fits" / "A1c_s0" / "resume_0025245.pt", "A1c"),
]
BINS = [(0, 3, "under 3"), (3, 4, "3 to 4"), (4, 6, "4 to 6"), (6, 10, "6 to 10"), (10, 1e9, "10 or more")]


def localization(d):
    d = np.asarray(d, np.float64)
    if len(d) == 0:
        return {"n": 0}
    return {"n": int(len(d)), "mean": float(d.mean()), "median": float(np.median(d)), "rmse": float(np.sqrt((d ** 2).mean())),
            "p95": float(np.percentile(d, 95)), "within_0.5px": float((d <= 0.5).mean())}


def best_threshold(s):
    score, tp = s.pred["score"], s.pred_ref >= 0
    order = np.argsort(-score.astype(np.float64), kind="stable")
    sc, hit = score[order], tp[order]
    last = np.r_[sc[1:] != sc[:-1], True]
    cum = np.cumsum(hit)[last].astype(np.float64)
    seen = np.flatnonzero(last) + 1.0
    return float(sc[last][int(np.argmax(2 * cum / (seen + len(s.ref_frame))))])


def threshold_for_tp(s, n_tp):
    """Lowest threshold whose detections contain ``n_tp`` true positives (a common recall for every model)."""
    order = np.argsort(-s.pred["score"].astype(np.float64), kind="stable")
    cum = np.cumsum((s.pred_ref >= 0)[order])
    k = int(np.searchsorted(cum, n_tp))
    return float(s.pred["score"][order][min(k, len(order) - 1)])


def at_threshold(s, t, n_frames, neighbour):
    on = s.pred["score"] >= t
    tp = on & (s.pred_ref >= 0)
    n_tp, n_ref = int(tp.sum()), len(s.ref_frame)
    fp = int(on.sum()) - n_tp
    p, r = n_tp / max(n_tp + fp, 1), n_tp / max(n_ref, 1)
    out = {"threshold_logit": t, "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-300), "tp_per_frame": n_tp / n_frames,
           "fp_per_frame": fp / n_frames, "fn_per_frame": (n_ref - n_tp) / n_frames, "localization_px": localization(s.pred_distance[tp]),
           "refined_share_of_tp": float(s.pred["refined"][tp].mean()) if n_tp else None, "by_neighbour_distance": []}
    found = np.zeros(n_ref, bool)
    found[s.pred_ref[tp]] = True
    dist = np.full(n_ref, np.nan)
    dist[s.pred_ref[tp]] = s.pred_distance[tp]
    for lo, hi, name in BINS:
        m = (neighbour >= lo) & (neighbour < hi)
        out["by_neighbour_distance"].append({"label_to_nearest_label_px": name, "labels": int(m.sum()), "recall": float(found[m].mean()) if m.any() else None,
                                             "localization_px": localization(dist[m & found])})
    return out


context = train.make_context(cfg)
val = np.asarray(context["val_frames"])
device = torch.device("cuda")
loss_kwargs = {"pos_weight": float(cfg["loss"]["pos_weight"]), "positive_threshold": float(cfg["loss"]["positive_threshold"]),
               "flow_metrics": True, "sigma": float(cfg["targets"]["sigma"])}
results, scored = {}, {}
with core.run_lock(cfg):
    for label, kind, epoch, path, config_id in MODELS:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        update = ck["update"] if "update" in ck else ck["state"]["update"]
        assert update == epoch * 1683, (label, update)
        net = model_mod.build_model(config_id, 0)
        net.load_state_dict(ck["model"])
        net = net.to(device).eval()
        # The loss terms are computed with the model's own training loss, so that "flow" is its native loss; the
        # common errors flow_l1 / flow_cosine / flow_geodesic do not depend on that choice.
        pred, losses = train.predict(cfg, net, val, context["dataset"], device, with_loss={**loss_kwargs, "flow_loss": kind})
        s = metrics.score(pred, val, context["group_index"][val], context["n_groups"], context["centres"], radius=float(cfg["decode"]["match_radius_px"]))
        point = metrics.point_scores(s)
        results[label] = {"training_flow_loss": kind, "epoch": epoch, "file": str(path), "update": int(update), "irap": point["irap"], "ap": point["ap"],
                          "candidates_per_frame": point["candidates_per_frame"], "labels_per_frame": len(s.ref_frame) / len(val),
                          "validation_losses": {k: float(v) for k, v in losses.items()},
                          "heatmap_loss_all_levels": float(sum(losses[f"heatmap_lv{i}"] for i in range(4))),
                          "flow_px_rmse_near_centres": float(np.sqrt(losses["flow_px_sq"]))}
        scored[label] = s
        del net
        torch.cuda.empty_cache()
        core.log(f"{label}: IR-AP {point['irap']:.4f} AP {point['ap']:.4f}")

# nearest-neighbour distance of every label (same references for all models)
s0 = next(iter(scored.values()))
neighbour = np.full(len(s0.ref_frame), np.inf)
starts = np.searchsorted(s0.ref_frame, np.arange(len(val) + 1))
for i in range(len(val)):
    rc = s0.ref_rc[starts[i]:starts[i + 1]]
    if len(rc) > 1:
        neighbour[starts[i]:starts[i + 1]] = cKDTree(rc).query(rc, k=2)[0][:, 1]
# a common number of true positives: 90% of the smallest best-F1 count among the epoch-25 models
common_tp = None
for label, s in scored.items():
    t = best_threshold(s)
    results[label]["best_f1"] = at_threshold(s, t, len(val), neighbour)
    n = int(((s.pred["score"] >= t) & (s.pred_ref >= 0)).sum())
    if "epoch 25" in label:
        common_tp = n if common_tp is None else min(common_tp, n)
common_tp = int(0.9 * common_tp)
for label, s in scored.items():
    results[label]["common_recall"] = at_threshold(s, threshold_for_tp(s, common_tp), len(val), neighbour)
out = {"frames": int(len(val)), "split": "validation (20 crystals); the test split was not read", "match_radius_px": float(cfg["decode"]["match_radius_px"]),
       "nms_radius_px": float(cfg["decode"]["nms_radius_px"]), "common_true_positives": common_tp, "labels": int(len(s0.ref_frame)),
       "commit": core.git_commit(), "time": core.utc_now(), "models": results}
core.write_json(runs / "flow_loss" / "evaluation.json", out)
for label, r in results.items():
    b, c, v = r["best_f1"], r["common_recall"], r["validation_losses"]
    print(f"\n== {label}: IR-AP {r['irap']:.4f} AP {r['ap']:.4f} | heatmap {r['heatmap_loss_all_levels']:.4f} | flow L1 {v['flow_l1']:.4f} cos {v['flow_cosine']:.4f} geo {v['flow_geodesic']:.4f} "
          f"| px near centres mean {v['flow_px']:.4f} rmse {r['flow_px_rmse_near_centres']:.4f} rejected {v['flow_px_rejected']:.3f}")
    for name, q in (("best F1", b), ("common recall", c)):
        l = q["localization_px"]
        print(f"   {name}: P {q['precision']:.4f} R {q['recall']:.4f} F1 {q['f1']:.4f} TP {q['tp_per_frame']:.1f} FP {q['fp_per_frame']:.1f} FN {q['fn_per_frame']:.1f} | loc mean {l['mean']:.4f} "
              f"median {l['median']:.4f} rmse {l['rmse']:.4f} p95 {l['p95']:.4f} within 0.5 px {l['within_0.5px']:.4f}")
    print("   by neighbour distance (best F1):", [(x["label_to_nearest_label_px"], x["labels"], round(x["recall"], 3), round(x["localization_px"].get("rmse", float("nan")), 3)) for x in b["by_neighbour_distance"]])
