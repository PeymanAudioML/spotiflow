#!/usr/bin/env python
"""Evaluation of the context study (run folder ``<runs>/a8crop``), VALIDATION frames only.

    python launch/a8crop_evaluate.py                    # GPU, about 10 minutes; takes the run lock
    A8CROP_FRAMES=150 python launch/a8crop_evaluate.py  # every 10th validation frame: a test of this script

Models, all at epoch 15 (the end of the schedule), FiLM with the frame's own radius:
    A1f   A8_film_all_s0           trained on whole frames (run folder a8c15), the reference
    A1fm  A8_film_all_crop128_s0   trained on 128 px crops
    A1fs  A8_film_all_crop64_s0    trained on 64 px crops
A model whose checkpoint does not exist yet is left out.

Every model is applied in three ways: to the whole frame; to 128 px tiles (stride 64, 3 x 3 tiles); to 64 px tiles
(stride 32, 7 x 7 tiles). A tile is processed alone; the logits and the flow of the region it owns are pasted into
full-frame maps (crop.forward_tiled), which are decoded and scored like a whole-frame output: 2 px suppression, A8
labels, three-class rule with match and ignore radius 2 px. The row that answers the question is a crop fit on tiles
of its training size against the reference on the whole frame; the reference on tiles shows what an untrained change
of input costs, and a crop fit on the whole frame shows whether it can use an input larger than its training crops.

Reported per row: IR-AP, AP, best F1, true detections per frame at 50 / 100 / 168.44 false ones, false detections per
frame at 150 / 200 / 250 true ones, candidates per frame, IR-AP per convergence angle, and the paired difference of the
per-crystal IR-AP to the reference on the whole frame (mean over the 20 validation crystals, 95% interval from
resampling crystals). Writes ``evaluation.json``, ``evaluation.md`` and the candidates ``candidates_<model>_<input>.npz``
in ``<runs>/a8crop/evaluation``.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("TMPDIR", "/mnt/data/tmp")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from bragg_spotiflow import a8, core, data, decode, metrics, train  # noqa: E402
from bragg_spotiflow import crop as crop_mod  # noqa: E402
from bragg_spotiflow import model as model_mod  # noqa: E402

RUN = "a8crop"
EPOCH = 15
NAMES = {"A1f": "Whole frames (reference)", "A1fm": "128 px crops", "A1fs": "64 px crops"}
INPUTS = {256: "whole frame", 128: "128 px tiles", 64: "64 px tiles"}
BUDGETS, TP_LEVELS, ANGLES = (50, 100, 168.44), (150, 200, 250), (1.0, 2.0, 4.0)
main_cfg = core.load_config("ec2")
cfg = a8.config(main_cfg, run=RUN)
runs, main_runs = cfg["machine"]["runs"], main_cfg["machine"]["runs"]
folder = runs / "evaluation"
folder.mkdir(parents=True, exist_ok=True)
MODELS = {"A1f": main_runs / "a8c15" / "fits" / "A1f_s0" / f"epoch_{EPOCH:02d}.pt", "A1fm": runs / "fits" / "A1fm_s0" / f"epoch_{EPOCH:02d}.pt",
          "A1fs": runs / "fits" / "A1fs_s0" / f"epoch_{EPOCH:02d}.pt"}
MODELS = {k: v for k, v in MODELS.items() if v.exists()}
MATCH = float(cfg["decode"]["match_radius_px"])
device = torch.device("cuda")
context = train.make_context(cfg)
dataset, centres, unresolved = context["dataset"], context["centres"], context["unresolved"]
val = np.asarray(context["val_frames"])
SUBSET = int(os.environ.get("A8CROP_FRAMES", 0))
if SUBSET:
    val = val[::max(1, len(val) // SUBSET)]
group = context["group_index"][val]
alpha = dataset.alpha[val]


def candidates(net, size: int) -> np.ndarray:
    found = []
    for raw in data.loader(dataset, [val[i:i + 16] for i in range(0, len(val), 16)], cfg["machine"]["workers"]):
        b = data.unpack(raw, device)
        ids = [int(f) for f in b["frame"]]
        logits, flow = crop_mod.forward_tiled(net, b["img"], dataset, ids, size)
        found.append(decode.decode_batch(logits, flow, data.geometry_tensor(cfg, dataset.alpha[ids], device), ids,
                                         radius=float(cfg["decode"]["nms_radius_px"]), sigma=float(cfg["targets"]["sigma"])))
    return np.concatenate(found)


def summarize(pred: np.ndarray, frames: np.ndarray) -> dict:
    """Scores of the candidates of ``frames`` (a subset of the validation frames, in their order)."""
    pred = pred[np.isin(pred["frame"], frames)]
    s = metrics.score(pred, frames, context["group_index"][frames], context["n_groups"], centres, radius=MATCH, unresolved=unresolved)
    point = metrics.point_scores(s)
    order = np.argsort(-s.pred["score"].astype(np.float64), kind="stable")
    hit = (s.pred_ref >= 0)[order]
    n, n_ref = len(frames), len(s.ref_frame)
    ctp, cfp = np.cumsum(hit), np.cumsum(~hit)
    f1 = 2 * ctp / (np.arange(1, len(ctp) + 1) + n_ref)
    j = int(np.argmax(f1))
    out = {"irap": point["irap"], "ap": point["ap"], "candidates_per_frame": len(s.pred) / n, "final_count_recall": point["final_recall_ap"],
           "best_f1": {"f1": float(f1[j]), "precision": float(ctp[j] / (j + 1)), "recall": float(ctp[j] / n_ref), "tp_per_frame": float(ctp[j] / n), "fp_per_frame": float(cfp[j] / n)},
           "tp_per_frame_at_fp": {}, "fp_per_frame_at_tp": {}}
    for budget in BUDGETS:
        j = min(int(np.searchsorted(cfp, budget * n, side="left")), len(ctp) - 1)
        out["tp_per_frame_at_fp"][f"{budget:g}"] = float(ctp[j] / n)
    for level in TP_LEVELS:                           # None: the model never reaches that many true detections
        j = int(np.searchsorted(ctp, level * n, side="left"))
        out["fp_per_frame_at_tp"][f"{level:g}"] = float(cfp[j] / n) if j < len(ctp) else None
    return out


def per_crystal(pred: np.ndarray) -> np.ndarray:
    return np.array([summarize(pred, val[group == g])["irap"] for g in np.unique(group)])


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Mean of ``a - b`` over crystals with a 95% interval from 10,000 resamples of the crystals."""
    d = a - b
    rng = np.random.default_rng(20261229)
    means = d[rng.integers(0, len(d), (10_000, len(d)))].mean(1)
    return {"mean": float(d.mean()), "low": float(np.quantile(means, 0.025)), "high": float(np.quantile(means, 0.975)), "crystals_better": int((d > 0).sum()), "crystals": int(len(d))}


with core.run_lock(main_cfg):
    rows, crystal = {}, {}
    for config_id, path in MODELS.items():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert ck["fit"][0] == config_id, (ck["fit"], config_id)
        net = model_mod.build_model(config_id, 0)
        net.load_state_dict(ck["model"])
        net = net.to(device).eval()
        for size in INPUTS:
            pred = candidates(net, size)
            np.savez_compressed(folder / f"candidates_{config_id}_{size}.npz", pred=pred, frames=val)
            res = summarize(pred, val)
            res["irap_by_angle"] = {f"{a:g}": summarize(pred, val[alpha == a])["irap"] for a in ANGLES}
            rows[(config_id, size)], crystal[(config_id, size)] = res, per_crystal(pred)
            print(f"{NAMES[config_id]:26s} on {INPUTS[size]:13s} IR-AP {res['irap']:.4f} AP {res['ap']:.4f} true at 50 false {res['tp_per_frame_at_fp']['50']:.0f}", flush=True)
        del net
    reference = core.read_json(main_runs / "a8c15" / "fits" / "A1f_s0" / "done.json")["final_val"]
    if not SUBSET:                                    # this script's whole-frame pass must be the study's validation pass
        gap = abs(rows[("A1f", 256)]["irap"] - reference["irap"])
        assert gap < 1e-4, f"reference on whole frames: IR-AP {rows[('A1f', 256)]['irap']:.5f}, recorded {reference['irap']:.5f}"
    for key in rows:
        rows[key]["irap_minus_reference_whole_frame"] = None if key == ("A1f", 256) else paired(crystal[key], crystal[("A1f", 256)])
        rows[key]["irap_per_crystal"] = crystal[key].tolist()

lines = [f"# Context study: FiLM trained on crops, evaluated on tiles ({len(val)} validation frames, epoch {EPOCH}, 2 px rule)", "",
         "| Trained on | Applied to | IR-AP | AP | Best F1 | True per frame at 50 / 100 / 168 false | False per frame at 150 / 200 / 250 true | Candidates per frame | IR-AP at 1 / 2 / 4 mrad | IR-AP minus reference on whole frame (95% interval, crystals better) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
for (config_id, size), r in rows.items():
    d = r["irap_minus_reference_whole_frame"]
    lines.append(f"| {NAMES[config_id]} | {INPUTS[size]} | {r['irap']:.4f} | {r['ap']:.4f} | {r['best_f1']['f1']:.3f} | " + " / ".join(f"{v:.0f}" for v in r["tp_per_frame_at_fp"].values()) + " | "
                 + " / ".join("-" if v is None else f"{v:.0f}" for v in r["fp_per_frame_at_tp"].values()) + f" | {r['candidates_per_frame']:.0f} | " + " / ".join(f"{v:.3f}" for v in r["irap_by_angle"].values()) + " | "
                 + ("-" if d is None else f"{d['mean']:+.4f} ({d['low']:+.4f} to {d['high']:+.4f}, {d['crystals_better']} of {d['crystals']})") + " |")
missing = [NAMES[k] for k in NAMES if k not in MODELS]
if missing:
    lines += ["", "Not yet trained: " + ", ".join(missing) + "."]
core.write_json(folder / "evaluation.json", {"run": RUN, "epoch": EPOCH, "frames": int(len(val)), "subset": bool(SUBSET), "match_radius_px": MATCH, "suppression_px": cfg["decode"]["nms_radius_px"],
                                             "tile_stride_px": crop_mod.TILE_STRIDE, "rows": [{"trained_on": k[0], "applied_to_px": k[1], **v} for k, v in rows.items()],
                                             "checkpoints": {k: str(v) for k, v in MODELS.items()}, "commit": core.git_commit(), "time": core.utc_now()})
core.write_text(folder / "evaluation.md", "\n".join(lines) + "\n")
print("\n".join(lines))
