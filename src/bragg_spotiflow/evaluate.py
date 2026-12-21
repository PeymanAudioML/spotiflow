"""Stages ``thresholds`` and ``test``: decode once, then score (plan, sections 5 and 6).

``thresholds`` uses validation only. For every fit it decodes the validation frames with the best checkpoint, chooses
the two operating thresholds, and ranks the ten configurations by mean validation IR-AP over seeds 0 and 1. Its marker
freezes all of this. ``test`` refuses to run without that marker; it then decodes the test frames once per fit, clean
and with counting noise (P3), and writes every table the report needs:

- ``predictions/<fit>/<set>.npy``: all candidates (no score cutoff);
- ``results/matching/<fit>__<set>.parquet``: one row per reference (match, distances, strata);
- ``results/tables/<fit>__<set>.json``: point values, strata, weak-miss diagnosis, sensitivity;
- ``results/draws/<fit>__<set>.npz``: 2,001 whole-group bootstrap rows (row 0 = point estimate) of every metric,
  with multiplicities common to all fits;
- ``results/summary.json``: configuration means, paired effects and intervals.

Nothing here feeds back into training, checkpoint selection or thresholds.
"""

import time

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

from . import cache as cache_mod
from . import core, data, metrics, train
from . import model as model_mod
from .audit import log_window

DRAW_METRICS = ("irap", "ap", "precision", "recall", "f1", "fp_per_frame", "wrecall", "weak_recall", "top_recall",
                "mae", "rmse", "S")
EFFECT_METRICS = ("irap", "ap", "weak_recall", "S", "fp_per_frame", "mae", "precision", "recall", "f1", "wrecall")


def fit_name(config_id: str, seed: int) -> str:
    return f"{config_id}_s{seed}"


def all_fits(cfg: dict) -> list[tuple[str, int]]:
    return [(str(c), int(s)) for c, s in cfg["fits"]]


def load_best(cfg: dict, config_id: str, seed: int, device):
    net = model_mod.build_model(config_id, seed)
    best = torch.load(train.fit_dir(cfg, config_id, seed) / "best.pt", map_location="cpu", weights_only=False)
    net.load_state_dict(best["model"])
    return net.to(device).eval(), best


def prediction_path(cfg: dict, name: str, which: str):
    return cfg["machine"]["runs"] / "predictions" / name / f"{which}.npy"


def predictions(cfg: dict, context: dict, config_id: str, seed: int, which: str, frames: np.ndarray, device,
                images_fn=None) -> np.ndarray:
    """Candidates of one fit on one frame set; computed once and stored."""
    path = prediction_path(cfg, fit_name(config_id, seed), which)
    if path.exists():
        return np.load(path)
    net, _ = load_best(cfg, config_id, seed, device)
    pred, _ = train.predict(cfg, net, frames, context["dataset"], device, images_fn=images_fn)
    with core.atomic_path(path) as tmp:
        with open(tmp, "wb") as handle:
            np.save(handle, pred)
    del net
    torch.cuda.empty_cache()
    return pred


# ---------------------------------------------------------------------------------------------------------------------
# Counted-noise inputs (P3)
# ---------------------------------------------------------------------------------------------------------------------


def noisy_inputs(cfg: dict, manifest: pd.DataFrame, frames: np.ndarray) -> np.ndarray:
    """Windowed test inputs with Poisson counting noise at the fixed dose, one fixed draw per frame for all fits.

    ``counts ~ Poisson(dose / probe_sum * I)``, then ``counts / (dose / probe_sum)`` and the fixed log window (the
    earlier project's ``count_frame``). The generator of a frame is keyed by (noise seed, frame id). Stored as float16
    like the clean inputs; rebuildable.
    """
    e = cfg["evaluate"]
    path = cfg["machine"]["scratch"] / f"noise_inputs_seed{e['noise_seed']}.npy"
    if path.exists():
        stored = np.load(path, mmap_mode="r")
        if len(stored) == len(frames):
            return stored
    w = cfg["data"]["log_window"]
    out = np.zeros((len(frames), 256, 256), np.float16)
    rows = manifest.set_index("frame").loc[frames]
    planes, last = None, None
    for k, (frame, row) in enumerate(rows.iterrows()):
        if row["relpath"] != last:
            with h5py.File(cfg["machine"]["data_root"] / row["relpath"], "r") as h:
                planes = h["dataMeas"][...]
            last = row["relpath"]
        scale = float(e["noise_dose"]) / float(row["probe_sum"])
        rng = np.random.default_rng([int(e["noise_seed"]), int(frame)])
        counts = rng.poisson(scale * planes[:, :, int(row["depth_index"])].astype(np.float64))
        out[k] = log_window((counts / scale).astype(np.float32), w["offset"], w["ceiling"])
    with core.atomic_path(path) as tmp:
        with open(tmp, "wb") as handle:
            np.save(handle, out)
    return np.load(path, mmap_mode="r")


# ---------------------------------------------------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------------------------------------------------


def choose_thresholds(s: metrics.Scored, weight: np.ndarray, max_fp_per_frame: float) -> dict:
    """The two frozen operating thresholds of a fit, from validation candidates (scores are logits).

    ``f1``: maximum count F1 over all score levels, the higher threshold on ties. ``fp_cap``: the lowest threshold
    whose false positives per frame (over all frames) stay at or below the cap, which maximizes weighted recall; if
    even the first level exceeds the cap, the empty prediction (threshold +inf).
    """
    order = np.argsort(-s.pred["score"].astype(np.float64), kind="stable")
    sc = s.pred["score"][order]
    tp = (s.pred_ref >= 0)[order]
    gain = np.zeros(len(order))
    gain[tp] = weight[s.pred_ref[order][tp]]
    last = np.r_[sc[1:] != sc[:-1], True]
    cum_tp = np.cumsum(tp)[last].astype(np.float64)
    seen = (np.flatnonzero(last) + 1).astype(np.float64)
    fp, fn = seen - cum_tp, len(s.ref_frame) - cum_tp
    f1 = 2 * cum_tp / (2 * cum_tp + fp + fn)
    wrecall = np.cumsum(gain)[last] / max(weight.sum(), 1e-300)
    levels = sc[last].astype(np.float64)
    i = int(np.argmax(f1))                                   # first maximum = highest threshold among ties
    within = np.flatnonzero(fp / len(s.frames) <= max_fp_per_frame)
    out = {"f1": {"threshold": float(levels[i]), "val_f1": float(f1[i]), "val_precision": float(cum_tp[i] / seen[i]),
                  "val_recall": float(cum_tp[i] / len(s.ref_frame)), "val_fp_per_frame": float(fp[i] / len(s.frames))}}
    if len(within):
        j = int(within[-1])
        out["fp_cap"] = {"threshold": float(levels[j]), "val_weighted_recall": float(wrecall[j]),
                         "val_fp_per_frame": float(fp[j] / len(s.frames)), "empty": False}
    else:
        out["fp_cap"] = {"threshold": float("inf"), "val_weighted_recall": 0.0, "val_fp_per_frame": 0.0,
                         "empty": True}
    for key in ("f1", "fp_cap"):
        t = out[key]["threshold"]
        out[key]["probability"] = float(1.0 / (1.0 + np.exp(-t))) if np.isfinite(t) else 1.0
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Per-reference table and operating points
# ---------------------------------------------------------------------------------------------------------------------


def reference_table(cfg: dict, s: metrics.Scored, manifest: pd.DataFrame) -> pd.DataFrame:
    """One row per reference of the scored frames: identity, strength strata, the ranked match and context."""
    v3 = metrics.load_v3(cfg)
    weights = v3.reference_weights(s.ref_strength, s.ref_frame, s.frame_group, s.n_groups, metrics.PRIMARY)
    strata = v3.strength_strata(s.ref_strength, s.ref_frame, 10, [0, 0.01, 0.03, 0.1, 0.3, 1], 0.10, 0.75)
    info = manifest.set_index("frame").loc[s.frames]
    matched = s.ref_pred >= 0
    match_score = np.full(len(matched), -np.inf)
    match_score[matched] = s.pred["score"][s.ref_pred[matched]]
    distance = np.full(len(matched), np.nan)
    distance[matched] = s.pred_distance[s.ref_pred[matched]]
    anchor = np.full(len(matched), np.nan)
    p = s.pred[s.ref_pred[matched]]
    anchor[matched] = np.hypot(p["anchor_row"] - s.ref_rc[matched, 0], p["anchor_col"] - s.ref_rc[matched, 1])
    # Best score of any candidate within the radius (matched to this reference or not), and the overlap proxy.
    best_any = np.full(len(matched), -np.inf)
    overlap = np.zeros(len(matched), bool)
    radius_px = info["probe_radius_px"].to_numpy()
    pred_start = np.searchsorted(s.pred_frame, np.arange(len(s.frames) + 1))
    ref_start = np.searchsorted(s.ref_frame, np.arange(len(s.frames) + 1))
    for i in range(len(s.frames)):
        a, b = ref_start[i], ref_start[i + 1]
        if a == b:
            continue
        ref = s.ref_rc[a:b]
        tree = cKDTree(ref)
        if b - a > 1:
            nearest = tree.query(ref, k=2)[0][:, 1]
            overlap[a:b] = nearest < 2.0 * radius_px[i]
        c, d = pred_start[i], pred_start[i + 1]
        if c == d:
            continue
        cand = np.column_stack([s.pred["row"][c:d], s.pred["col"][c:d]]).astype(np.float64)
        pairs = tree.sparse_distance_matrix(cKDTree(cand), np.nextafter(s.radius, np.inf), output_type="coo_matrix")
        keep = np.hypot(*(ref[pairs.row] - cand[pairs.col]).T) <= s.radius
        np.maximum.at(best_any, a + pairs.row[keep], s.pred["score"][c:d][pairs.col[keep]].astype(np.float64))
    return pd.DataFrame({
        "frame": s.frames[s.ref_frame], "frame_pos": s.ref_frame, "group": s.frame_group[s.ref_frame],
        "alpha_mrad": info["alpha_mrad"].to_numpy()[s.ref_frame],
        "thickness_A": info["thickness_A"].to_numpy()[s.ref_frame],
        "row": s.ref_rc[:, 0].astype(np.float32), "col": s.ref_rc[:, 1].astype(np.float32),
        "I_G": s.ref_strength.astype(np.float32), "weight": weights.weight,
        "percentile": strata.percentile.astype(np.float32), "rank_bin": strata.rank_bin.astype(np.int8),
        "weak": strata.weakest, "top": strata.strongest, "overlap": overlap,
        "match_score": match_score.astype(np.float32), "match_distance": distance.astype(np.float32),
        "anchor_distance": anchor.astype(np.float32), "best_any_score": best_any.astype(np.float32)})


def group_statistics(s: metrics.Scored, refs: pd.DataFrame, threshold: float, agreement: np.ndarray) -> dict:
    """Per-group sums at one threshold, from which every operating metric and its bootstrap draws follow."""
    g, n = refs["group"].to_numpy(), s.n_groups
    hit = refs["match_score"].to_numpy() >= threshold

    def per_group(values, mask=None):
        mask = np.ones(len(g), bool) if mask is None else mask
        return np.bincount(g[mask], weights=np.asarray(values, np.float64)[mask], minlength=n)
    taken = s.pred["score"] >= threshold
    pred_group = s.frame_group[s.pred_frame]
    d = np.nan_to_num(refs["match_distance"].to_numpy().astype(np.float64))
    weak, top = refs["weak"].to_numpy(), refs["top"].to_numpy()
    defined = np.isfinite(agreement)
    tp = per_group(hit)
    return {"tp": tp, "fp": np.bincount(pred_group[taken], minlength=n) - tp, "fn": per_group(~hit),
            "frames": np.bincount(s.frame_group, minlength=n).astype(np.float64),
            "w_num": per_group(refs["weight"].to_numpy(), hit), "w_den": per_group(refs["weight"].to_numpy()),
            "weak_num": per_group(hit, weak), "weak_den": per_group(np.ones(len(g)), weak),
            "top_num": per_group(hit, top), "top_den": per_group(np.ones(len(g)), top),
            "d_sum": per_group(d, hit), "d2_sum": per_group(d**2, hit),
            "s_mean": np.divide(np.bincount(s.frame_group[defined], weights=agreement[defined], minlength=n),
                                np.bincount(s.frame_group[defined], minlength=n),
                                out=np.zeros(n), where=np.bincount(s.frame_group[defined], minlength=n) > 0),
            "s_has": (np.bincount(s.frame_group[defined], minlength=n) > 0).astype(np.float64)}


def operating_draws(stats: dict, multiplicity: np.ndarray) -> dict:
    """Operating metrics for each row of group multiplicities (row 0 = all ones = the point estimate)."""
    m = np.atleast_2d(multiplicity).astype(np.float64)
    t = {k: m @ v for k, v in stats.items()}

    def ratio(a, b):
        return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)
    return {"precision": ratio(t["tp"], t["tp"] + t["fp"]), "recall": ratio(t["tp"], t["tp"] + t["fn"]),
            "f1": ratio(2 * t["tp"], 2 * t["tp"] + t["fp"] + t["fn"]), "fp_per_frame": ratio(t["fp"], t["frames"]),
            "wrecall": ratio(t["w_num"], t["w_den"]), "weak_recall": ratio(t["weak_num"], t["weak_den"]),
            "top_recall": ratio(t["top_num"], t["top_den"]), "mae": ratio(t["d_sum"], t["tp"]),
            "rmse": np.sqrt(ratio(t["d2_sum"], t["tp"])), "S": ratio(m @ (stats["s_mean"] * stats["s_has"]),
                                                                      t["s_has"])}


def frame_agreement(s: metrics.Scored, threshold: float) -> np.ndarray:
    """Unit-strength set agreement S of every frame at the threshold (NaN where both sets are empty)."""
    pred_start = np.searchsorted(s.pred_frame, np.arange(len(s.frames) + 1))
    ref_start = np.searchsorted(s.ref_frame, np.arange(len(s.frames) + 1))
    out = np.empty(len(s.frames))
    for i in range(len(s.frames)):
        c, d = pred_start[i], pred_start[i + 1]
        keep = s.pred["score"][c:d] >= threshold
        cand = np.column_stack([s.pred["row"][c:d][keep], s.pred["col"][c:d][keep]])
        out[i] = metrics.set_agreement(cand, s.ref_rc[ref_start[i]:ref_start[i + 1]], s.radius)
    return out


def multiplicities(n_groups: int, draws: int, seed: int) -> np.ndarray:
    """Row 0: ones. Rows 1..draws: whole-group resamples with replacement, the same for every fit."""
    rng = np.random.default_rng(int(seed))
    pick = rng.integers(0, n_groups, size=(draws, n_groups))
    counts = np.stack([np.bincount(row, minlength=n_groups) for row in pick]).astype(np.float64)
    return np.vstack([np.ones((1, n_groups)), counts])


def strata_tables(refs: pd.DataFrame, s: metrics.Scored, threshold: float, manifest: pd.DataFrame) -> dict:
    """Recall and related counts at the threshold by angle, thickness, strength decile and overlap; and why weak
    references are missed (no candidate within the radius, a candidate only below the threshold, or competition)."""
    hit = refs["match_score"].to_numpy() >= threshold
    refs = refs.assign(hit=hit)
    info = manifest.set_index("frame").loc[s.frames]
    taken = s.pred["score"] >= threshold
    fp_frame = np.bincount(s.pred_frame[taken & (s.pred_ref < 0)], minlength=len(s.frames))
    frames = pd.DataFrame({"alpha_mrad": info["alpha_mrad"].to_numpy(), "thickness_A": info["thickness_A"].to_numpy(),
                           "fp": fp_frame})

    def by(column):
        out = {}
        fp = frames.groupby(column)["fp"].agg(["sum", "size"]) if column in frames else None
        for key, group in refs.groupby(column):
            row = {"references": int(len(group)), "recovered": int(group["hit"].sum()),
                   "recall": float(group["hit"].mean()),
                   "weak_recall": float(group.loc[group["weak"], "hit"].mean()) if group["weak"].any() else None,
                   "mae_px": float(group.loc[group["hit"], "match_distance"].mean()) if group["hit"].any() else None}
            if fp is not None:
                row |= {"fp_per_frame": float(fp.loc[key, "sum"] / fp.loc[key, "size"]),
                        "precision": float(row["recovered"] / max(1, row["recovered"] + fp.loc[key, "sum"]))}
            out[str(key)] = row
        return out
    weak = refs[refs["weak"]]
    diagnosis = {}
    for key, group in [("all", weak)] + [(f"{a:g} mrad", g) for a, g in weak.groupby("alpha_mrad")]:
        any_candidate = np.isfinite(group["best_any_score"].to_numpy())
        above = group["best_any_score"].to_numpy() >= threshold
        diagnosis[key] = {
            "weak_references": int(len(group)), "any_candidate_within_radius": float(any_candidate.mean()),
            "recovered": float(group["hit"].mean()),
            "missed_no_candidate": float((~group["hit"] & ~any_candidate).mean()),
            "missed_candidate_only_below_threshold": float((~group["hit"] & any_candidate & ~above).mean()),
            "missed_competition": float((~group["hit"] & above).mean())}
    recovered = refs[refs["hit"]]
    return {"by_angle": by("alpha_mrad"), "by_thickness": by("thickness_A"), "by_strength_decile": by("rank_bin"),
            "by_overlap": {f"{a:g} mrad / {'overlap' if o else 'isolated'}": {
                "references": int(len(g)), "recall": float(g["hit"].mean())}
                for (a, o), g in refs.groupby(["alpha_mrad", "overlap"])},
            "weak_miss_diagnosis": diagnosis,
            "localization": {"refined_mae": float(recovered["match_distance"].mean()),
                             "refined_rmse": float(np.sqrt((recovered["match_distance"]**2).mean())),
                             "anchor_mae": float(recovered["anchor_distance"].mean()),
                             "anchor_rmse": float(np.sqrt((recovered["anchor_distance"]**2).mean())),
                             "recovered": int(len(recovered))}}


def analyse(cfg: dict, context: dict, name: str, which: str, pred: np.ndarray, frames: np.ndarray,
            thresholds: dict, mult: np.ndarray | None, full: bool = True) -> dict:
    """Score one prediction set and write its matching table, tables and bootstrap draws. Returns the point values."""
    runs = cfg["machine"]["runs"]
    table_path = runs / "results" / "tables" / f"{name}__{which}.json"
    if table_path.exists():
        return core.read_json(table_path)
    group_ids = np.unique(context["group_index"][frames])
    local = np.full(context["n_groups"], -1)
    local[group_ids] = np.arange(len(group_ids))
    frame_group = local[context["group_index"][frames]]
    radius = float(cfg["decode"]["match_radius_px"])
    s = metrics.score(pred, frames, frame_group, len(group_ids), context["centres"], radius=radius)
    refs = reference_table(cfg, s, context["manifest"])
    out = {"fit": name, "set": which, "frames": int(len(frames)), "groups": int(len(group_ids)),
           "references": int(len(refs)), "candidates": int(len(pred)), **metrics.point_scores(s), "operating": {}}
    draws = {}
    if mult is not None:
        levels, _ = metrics.ranked_levels(cfg, s)
        ranked = levels.evaluate(mult)
        draws |= {"irap": ranked["irap__irap"], "ap": ranked["irap__ap"]}
        del levels
    for key in ("f1", "fp_cap"):
        t = thresholds[key]["threshold"]
        agreement = frame_agreement(s, t) if key == "f1" else np.full(len(frames), np.nan)
        stats = group_statistics(s, refs, t, agreement)
        point = {k: float(v[0]) for k, v in operating_draws(stats, np.ones((1, len(group_ids)))).items()}
        point |= {"threshold": t, "tp": int(stats["tp"].sum()), "fp": int(stats["fp"].sum()),
                  "fn": int(stats["fn"].sum()), "frames_with_both_sets_empty": int(np.isnan(agreement).sum())
                  if key == "f1" else None}
        out["operating"][key] = point
        if mult is not None and key == "f1":
            draws |= operating_draws(stats, mult)
    if full:
        t = thresholds["f1"]["threshold"]
        out["strata"] = strata_tables(refs, s, t, context["manifest"])
        # Point IR-AP by angle and by thickness (scoring restricted to those frames).
        info = context["manifest"].set_index("frame").loc[frames]
        for column, label in (("alpha_mrad", "irap_by_angle"), ("thickness_A", "irap_by_thickness")):
            out[label] = {}
            for value in sorted(info[column].unique()):
                sub = frames[(info[column] == value).to_numpy()]
                sub_scored = metrics.score(pred[np.isin(pred["frame"], sub)], sub,
                                           local[context["group_index"][sub]], len(group_ids), context["centres"],
                                           radius=radius)
                point = metrics.point_scores(sub_scored)
                out[label][f"{value:g}"] = {"irap": point["irap"], "ap": point["ap"]}
        # Sensitivity: matching radius 1 and 4 px, and anchors instead of refined coordinates (same candidates).
        out["sensitivity"] = {}
        for r in cfg["decode"]["sensitivity_radii_px"]:
            alt = metrics.score(pred, frames, frame_group, len(group_ids), context["centres"], radius=float(r))
            hit = alt.pred_ref[alt.pred["score"] >= t] >= 0
            out["sensitivity"][f"radius_{r:g}px"] = {**{k: v for k, v in metrics.point_scores(alt).items()
                                                        if k in ("irap", "ap")},
                                                     "precision_at_f1_threshold": float(hit.mean()) if len(hit) else None,
                                                     "recall_at_f1_threshold": float(hit.sum() / len(alt.ref_frame))}
        anchor = metrics.score(pred, frames, frame_group, len(group_ids), context["centres"], radius=radius,
                               use_anchor=True)
        out["sensitivity"]["anchor_coordinates"] = {k: v for k, v in metrics.point_scores(anchor).items()
                                                    if k in ("irap", "ap")}
        with core.atomic_path(runs / "results" / "matching" / f"{name}__{which}.parquet") as tmp:
            refs.drop(columns=["frame_pos"]).to_parquet(tmp, index=False)
    if draws:
        with core.atomic_path(runs / "results" / "draws" / f"{name}__{which}.npz") as tmp:
            with open(tmp, "wb") as handle:
                np.savez(handle, **{k: np.asarray(v, np.float64) for k, v in draws.items()})
    core.write_json(table_path, out)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Stage: thresholds (validation only)
# ---------------------------------------------------------------------------------------------------------------------


def run_thresholds(cfg: dict, status=None, force: bool = False) -> None:
    runs = cfg["machine"]["runs"]
    fits = all_fits(cfg)
    if not core.marker_valid(cfg, "train", verify_hashes=False):
        raise core.StopAndAsk("The thresholds stage needs all fits finished (stage train).")
    inputs = {"fits": {fit_name(c, s): core.read_json(train.fit_dir(cfg, c, s) / "done.json")["best_checkpoint_sha256"]
                       for c, s in fits}}
    settings = {"decode": cfg["decode"], "evaluate": cfg["evaluate"]}
    if not force and core.marker_valid(cfg, "thresholds", inputs=inputs, settings=settings):
        core.log("thresholds: marker valid, skipped")
        return
    device = torch.device("cuda")
    context = train.make_context(cfg)
    val = context["val_frames"]
    v3 = metrics.load_v3(cfg)
    table, mismatch = {}, {}
    for k, (config_id, seed) in enumerate(fits):
        name = fit_name(config_id, seed)
        if status:
            status.set(progress=f"thresholds: {k + 1} / {len(fits)} ({name})")
        pred = predictions(cfg, context, config_id, seed, "val", val, device)
        group_ids = np.unique(context["group_index"][val])
        local = np.full(context["n_groups"], -1)
        local[group_ids] = np.arange(len(group_ids))
        s = metrics.score(pred, val, local[context["group_index"][val]], len(group_ids), context["centres"],
                          radius=float(cfg["decode"]["match_radius_px"]))
        weights = v3.reference_weights(s.ref_strength, s.ref_frame, s.frame_group, s.n_groups, metrics.PRIMARY)
        chosen = choose_thresholds(s, weights.weight, float(cfg["decode"]["max_fp_per_frame"]))
        point = metrics.point_scores(s)
        done = core.read_json(train.fit_dir(cfg, config_id, seed) / "done.json")
        mismatch[name] = abs(point["irap"] - done["best"]["irap"])
        table[name] = {"config": config_id, "seed": seed, "best_epoch": done["best"]["epoch"],
                       "val_irap": point["irap"], "val_ap": point["ap"], "thresholds": chosen}
        analyse(cfg, context, name, "val", pred, val, chosen, None, full=False)
        core.log(f"thresholds: {name}: val IR-AP {point['irap']:.4f}, F1 threshold p = "
                 f"{chosen['f1']['probability']:.3f} (F1 {chosen['f1']['val_f1']:.3f}), FP-cap threshold p = "
                 f"{chosen['fp_cap']['probability']:.3f}")
    configs = sorted({c for c, _ in fits})
    ranking = sorted(({"config": c, "mean_val_irap_seeds_0_1": float(np.mean(
        [table[fit_name(c, s)]["val_irap"] for s in (0, 1)])), "seeds": {s: table[fit_name(c, s)]["val_irap"]
                                                                     for s in (0, 1)}} for c in configs),
                     key=lambda r: -r["mean_val_irap_seeds_0_1"])
    out = {"fits": table, "ranking": ranking, "ranked_first": ranking[0]["config"],
           "max_abs_difference_to_training_validation_irap": float(max(mismatch.values())),
           "note": "thresholds are logits (probability = sigmoid); chosen on validation and frozen here; the test "
                   "set is not read before this file exists"}
    core.write_json(runs / "results" / "thresholds.json", out)
    core.write_marker(cfg, "thresholds", inputs=inputs, settings=settings,
                      outputs=[runs / "results" / "thresholds.json"],
                      extra={"ranked_first": ranking[0]["config"]})


# ---------------------------------------------------------------------------------------------------------------------
# Stage: test (clean and counted noise) and the summary
# ---------------------------------------------------------------------------------------------------------------------


def _load_draws(cfg: dict, name: str, which: str) -> dict:
    with np.load(cfg["machine"]["runs"] / "results" / "draws" / f"{name}__{which}.npz") as data_:
        return {k: data_[k] for k in data_.files}


def _interval(values: np.ndarray) -> dict:
    draws = values[1:]
    draws = draws[np.isfinite(draws)]
    return {"point": float(values[0]), "lo": float(np.quantile(draws, 0.025)), "hi": float(np.quantile(draws, 0.975)),
            "draws_defined": int(len(draws))}


def summarize(cfg: dict, which: str) -> dict:
    """Configuration means, paired effects and 95% intervals for one test condition, from the stored draws."""
    fits = all_fits(cfg)
    draws = {fit_name(c, s): _load_draws(cfg, fit_name(c, s), which) for c, s in fits}
    configs = sorted({c for c, _ in fits})

    def mean_of(config_id, seeds=(0, 1)):
        return {m: np.mean([draws[fit_name(config_id, s)][m] for s in seeds], axis=0) for m in DRAW_METRICS}

    def effect(a, b, seeds=(0, 1)):
        per_seed = {m: [draws[fit_name(a, s)][m] - draws[fit_name(b, s)][m] for s in seeds] for m in EFFECT_METRICS}
        return {m: {**_interval(np.mean(v, axis=0)), "by_seed": [float(x[0]) for x in v]}
                for m, v in per_seed.items()}
    means = {c: {m: _interval(v) for m, v in mean_of(c).items()} for c in configs}
    letters = sorted({c[0] for c in configs})
    pretrained = [x for x in letters if x != "C"]
    effects = {"initialization": {}, "dice": {}, "between_pretrained": {}}
    for loss in ("1", "2"):
        for x in ("D", "A", "B", "E"):
            effects["initialization"][f"{x}{loss}-C{loss}"] = effect(f"{x}{loss}", f"C{loss}")
        for i, x in enumerate(pretrained):
            for y in pretrained[i + 1:]:
                effects["between_pretrained"][f"{x}{loss}-{y}{loss}"] = effect(f"{x}{loss}", f"{y}{loss}")
    for x in letters:
        effects["dice"][f"{x}2-{x}1"] = effect(f"{x}2", f"{x}1")
    three = effect("D1", "C1", seeds=(0, 1, 2)) if ("D1", 2) in fits and ("C1", 2) in fits else None
    return {"set": which, "configuration_means_seeds_0_1": means, "effects": effects,
            "headline_D1_minus_C1_three_seeds": three,
            "interval": "2.5th and 97.5th percentiles of 2,000 paired whole-group bootstrap draws with common "
                        "resamples; seed effects are averaged inside each draw; conditional on these seeds"}


def common_localization(cfg: dict, which: str, pairs: list[tuple[str, str]], seeds=(0, 1)) -> dict:
    """Localization error of each pair of configurations on the references both recover (at their F1 thresholds)."""
    runs = cfg["machine"]["runs"]
    thresholds = core.read_json(runs / "results" / "thresholds.json")["fits"]
    out = {}
    for a, b in pairs:
        rows = []
        for seed in seeds:
            ta = pd.read_parquet(runs / "results" / "matching" / f"{fit_name(a, seed)}__{which}.parquet",
                                 columns=["match_score", "match_distance"])
            tb = pd.read_parquet(runs / "results" / "matching" / f"{fit_name(b, seed)}__{which}.parquet",
                                 columns=["match_score", "match_distance"])
            both = ((ta["match_score"] >= thresholds[fit_name(a, seed)]["thresholds"]["f1"]["threshold"])
                    & (tb["match_score"] >= thresholds[fit_name(b, seed)]["thresholds"]["f1"]["threshold"])).to_numpy()
            rows.append({"seed": seed, "common": int(both.sum()),
                         "mae_a": float(ta["match_distance"][both].mean()),
                         "mae_b": float(tb["match_distance"][both].mean())})
        out[f"{a}-{b}"] = {"by_seed": rows, "mae_a": float(np.mean([r["mae_a"] for r in rows])),
                           "mae_b": float(np.mean([r["mae_b"] for r in rows]))}
    return out


def example_frames(context: dict) -> np.ndarray:
    """Six test frames chosen before any result is seen: per angle, the first test group (sorted) at 100 and 300 A."""
    m = context["manifest"]
    test = m[(m["split"] == "test") & m["eligible"]]
    first_group = sorted(test["group"].unique())[0]
    rows = test[(test["group"] == first_group) & test["thickness_A"].isin([100, 300])]
    rows = rows.sort_values(["crystal", "alpha_mrad", "thickness_A"]).groupby(["alpha_mrad", "thickness_A"]).head(1)
    return rows.sort_values(["alpha_mrad", "thickness_A"])["frame"].to_numpy()


def run_test(cfg: dict, status=None, force: bool = False) -> None:
    runs = cfg["machine"]["runs"]
    if not core.marker_valid(cfg, "thresholds", verify_hashes=True):
        raise core.StopAndAsk("The test set stays closed until the thresholds stage has frozen every choice.")
    frozen = core.read_json(runs / "results" / "thresholds.json")
    inputs = {"thresholds": core.sha256_file(runs / "results" / "thresholds.json")}
    settings = {"decode": cfg["decode"], "evaluate": cfg["evaluate"]}
    if not force and core.marker_valid(cfg, "test", inputs=inputs, settings=settings):
        core.log("test: marker valid, skipped")
        return
    device = torch.device("cuda")
    context = train.make_context(cfg)
    frames = data.frames_of(context["manifest"], "test")
    n_groups = len(np.unique(context["group_index"][frames]))
    mult = multiplicities(n_groups, int(cfg["evaluate"]["bootstrap_draws"]), int(cfg["evaluate"]["bootstrap_seed"]))
    noisy = noisy_inputs(cfg, context["manifest"], frames)
    position = {int(f): i for i, f in enumerate(frames)}

    def noisy_fn(ids):
        return torch.from_numpy(np.stack([np.asarray(noisy[position[i]]) for i in ids]).astype(np.float32))[:, None]
    examples = example_frames(context)
    fits = all_fits(cfg)
    start = time.time()
    for k, (config_id, seed) in enumerate(fits):
        name = fit_name(config_id, seed)
        if status:
            status.set(progress=f"test scoring: {k + 1} / {len(fits)} ({name})")
        thresholds = frozen["fits"][name]["thresholds"]
        clean = predictions(cfg, context, config_id, seed, "test", frames, device)
        point = analyse(cfg, context, name, "test", clean, frames, thresholds, mult)
        noise = predictions(cfg, context, config_id, seed, "test_noise", frames, device, images_fn=noisy_fn)
        point_noise = analyse(cfg, context, name, "test_noise", noise, frames, thresholds, mult)
        example_path = runs / "results" / "examples" / f"{name}.npz"
        if not example_path.exists():
            net, _ = load_best(cfg, config_id, seed, device)
            with torch.no_grad():
                items = [context["dataset"][int(f)] for f in examples]
                batch = data.unpack({"rec": torch.stack([i["rec"] for i in items]),
                                     "valid": torch.stack([i["valid"] for i in items]),
                                     "frame": torch.tensor([i["frame"] for i in items])}, device)
                prob = torch.sigmoid(net(batch["img"])["heatmaps"][0][:, 0]).cpu().numpy().astype(np.float16)
            with core.atomic_path(example_path) as tmp:
                with open(tmp, "wb") as handle:
                    np.savez(handle, frames=examples, prob=prob,
                             img=batch["img"][:, 0].cpu().numpy().astype(np.float16))
            del net
        core.log(f"test: {name}: IR-AP clean {point['irap']:.4f}, noise {point_noise['irap']:.4f} "
                 f"({core.elapsed(start)})")
    summary = {"clean": summarize(cfg, "test"), "noise": summarize(cfg, "test_noise")}
    pairs = [(f"{x}{loss}", f"C{loss}") for loss in ("1", "2") for x in ("D", "A", "B", "E")]
    pairs += [(f"{x}2", f"{x}1") for x in ("A", "B", "C", "D", "E")]
    summary["localization_on_common_references"] = common_localization(cfg, "test", pairs)
    summary["bootstrap"] = {"draws": int(cfg["evaluate"]["bootstrap_draws"]), "groups": n_groups,
                            "seed": int(cfg["evaluate"]["bootstrap_seed"])}
    summary["noise"]["dose"] = cfg["evaluate"]["noise_dose"]
    summary["example_frames"] = [int(f) for f in examples]
    core.write_json(runs / "results" / "summary.json", summary)
    core.write_marker(cfg, "test", inputs=inputs, settings=settings, outputs=[runs / "results" / "summary.json"],
                      extra={"fits": len(fits), "test_frames": int(len(frames)), "groups": n_groups})


def geometry_note() -> str:
    return (f"direct-beam radius 1 + alpha 1e-3 / (lambda dq): "
            f"{', '.join(f'{a:g} mrad {cache_mod.beam_radius_px(a):.2f} px' for a in (1.0, 2.0, 4.0))}")
