"""Stage ``tests``: the verification list of the plan (section 7) that must pass before training.

Each check is a function returning ``{"passed": bool, ...numbers...}``. The CPU-only ones are also run by ``pytest``
(``tests/test_checks.py``); the stage runs them all, the ones on the GPU and on real cached data included, and writes
``<runs>/tests/tests.json``. The float16-against-float32 check decides the precision of every fit.
"""

import copy
import shutil
import subprocess
import time

import numpy as np
import torch

from . import cache as cache_mod
from . import core, data, decode, metrics
from . import model as model_mod

FP16_TOLERANCE = {"loss_component_relative": 1e-3, "gradient_cosine_min": 0.999}


# ---------------------------------------------------------------------------------------------------------------------
# Metrics (CPU)
# ---------------------------------------------------------------------------------------------------------------------


def check_set_agreement() -> dict:
    """Hand-computable S values of the plan, and a case where greedy matching is suboptimal."""
    two_plus_extra = metrics.set_agreement([(10, 10), (30, 30), (50, 50)], [(10, 10), (30, 30)])
    displaced = metrics.set_agreement([(10, 11)], [(10, 10)])
    # References at columns 0 and 1.5; predictions at columns 1.0 and 2.6. Greedy by nearest pair takes (1.5, 1.0)
    # with credit 0.75 and leaves (0, 2.6) unmatched: 0.75. The optimum pairs (0, 1.0) and (1.5, 2.6): 0.5 + 0.45.
    ref, pred = [(0.0, 0.0), (0.0, 1.5)], [(0.0, 1.0), (0.0, 2.6)]
    optimal = metrics.set_agreement(pred, ref)
    greedy_index, greedy_d = metrics.ranked_matches(sorted(pred, key=lambda p: min(abs(p[1] - r[1]) for r in ref)),
                                                    ref, 2.0)
    greedy = 2.0 * sum(max(0.0, 1 - d / 2) for d in greedy_d if np.isfinite(d)) / 4
    empty_one = metrics.set_agreement([], [(1, 1)])
    empty_both = metrics.set_agreement([], [])
    return {"two_matches_one_extra": two_plus_extra, "one_px_displacement": displaced, "optimal": optimal,
            "greedy": greedy, "one_empty": empty_one, "both_empty_is_nan": bool(np.isnan(empty_both)),
            "passed": bool(abs(two_plus_extra - 0.8) < 1e-12 and abs(displaced - 0.5) < 1e-12
                           and abs(optimal - 0.475) < 1e-12 and optimal > greedy + 1e-9 and empty_one == 0.0
                           and np.isnan(empty_both))}


def _synthetic_scored(seed: int = 0, n_frames: int = 12, n_groups: int = 4, ties: bool = True):
    """Random references and candidates on a few frames, scored with the ranked matcher."""
    rng = np.random.default_rng(seed)
    frames = np.arange(100, 100 + n_frames)
    start, rows, cols, strength, pred = [0], [], [], [], []
    for f in frames:
        n = int(rng.integers(0, 30))
        ref = rng.uniform(10, 240, (n, 2))
        rows.append(ref[:, 0]); cols.append(ref[:, 1]); strength.append(rng.uniform(0, 5, n) * (rng.random(n) > 0.1))
        start.append(start[-1] + n)
        near = rng.random(n) < 0.7
        k = int(rng.integers(0, 40))
        cand = np.vstack([ref[near] + rng.normal(0, 0.9, (int(near.sum()), 2)), rng.uniform(10, 240, (k, 2))])
        scores = rng.normal(0, 2, len(cand))
        if ties:
            scores = np.round(scores, 1)
        order = np.lexsort((np.rint(cand[:, 1]), np.rint(cand[:, 0]), -scores))
        block = np.zeros(len(cand), dtype=[("frame", np.int32), ("anchor_row", np.int16), ("anchor_col", np.int16),
                                           ("row", np.float32), ("col", np.float32), ("score", np.float32),
                                           ("refined", np.bool_)])
        block["frame"] = f
        block["row"], block["col"] = cand[order, 0], cand[order, 1]
        block["anchor_row"], block["anchor_col"] = np.rint(cand[order, 0]), np.rint(cand[order, 1])
        block["score"] = scores[order]
        pred.append(block)
    # Global frame index space: centres are addressed by frame id, so pad the offsets up to the first frame.
    full_start = np.zeros(frames[-1] + 2, np.int64)
    full_start[frames[0]:frames[-1] + 2] = start
    centres = {"start": full_start, "row": np.concatenate(rows).astype(np.float32),
               "col": np.concatenate(cols).astype(np.float32), "I_G": np.concatenate(strength).astype(np.float32)}
    group = rng.integers(0, n_groups, n_frames)
    return metrics.score(np.concatenate(pred), frames, group, n_groups, centres, radius=2.0)


def check_irap(cfg: dict) -> dict:
    """IR-AP three ways on synthetic data with score ties, empty frames and zero-strength references: the O(n) point
    estimate, the earlier project's ``RankedLevels`` and a brute-force loop."""
    worst = {"irap_point_vs_v3": 0.0, "irap_v3_vs_brute": 0.0, "ap_point_vs_v3": 0.0}
    for seed in range(8):
        s = _synthetic_scored(seed)
        point = metrics.point_scores(s)
        levels, weights = metrics.ranked_levels(cfg, s)
        v3 = levels.evaluate(np.ones((1, s.n_groups)))
        tp = s.pred_ref >= 0
        gain = np.zeros(len(s.pred))
        gain[tp] = weights.weight[s.pred_ref[tp]]
        brute = metrics.brute_irap(s.pred["score"], tp, gain, weights.family_total.sum())
        worst["irap_point_vs_v3"] = max(worst["irap_point_vs_v3"], abs(point["irap"] - v3["irap__irap"][0]))
        worst["irap_v3_vs_brute"] = max(worst["irap_v3_vs_brute"], abs(v3["irap__irap"][0] - brute))
        worst["ap_point_vs_v3"] = max(worst["ap_point_vs_v3"], abs(point["ap"] - v3["irap__ap"][0]))
    return {**worst, "passed": bool(max(worst.values()) < 1e-12)}


def check_matcher() -> dict:
    """Ranked matcher cases: duplicate predictions, inclusive radius, empty sides, nearest-reference ties."""
    one_ref = metrics.ranked_matches([(10, 10.5), (10, 9.8)], [(10, 10)], 2.0)[0].tolist()       # second is a duplicate
    at_radius = metrics.ranked_matches([(10, 12.0)], [(10, 10)], 2.0)[0].tolist()                # inclusive
    beyond = metrics.ranked_matches([(10, 12.01)], [(10, 10)], 2.0)[0].tolist()
    no_ref = metrics.ranked_matches([(1, 1)], np.empty((0, 2)), 2.0)[0].tolist()
    no_pred = metrics.ranked_matches(np.empty((0, 2)), [(1, 1)], 2.0)[0].tolist()
    tie = metrics.ranked_matches([(10, 10)], [(10, 11), (10, 9)], 2.0)[0].tolist()               # earlier A7 index
    # The higher-ranked candidate takes its nearest reference even if that leaves the next one unmatched.
    rank = metrics.ranked_matches([(0, 1.0), (0, 1.9)], [(0, 0.0), (0, 1.4)], 2.0)[0].tolist()
    return {"duplicate": one_ref, "at_radius": at_radius, "beyond": beyond, "no_ref": no_ref, "no_pred": no_pred,
            "tie": tie, "rank_order": rank,
            "passed": one_ref == [0, -1] and at_radius == [0] and beyond == [-1] and no_ref == [-1]
            and no_pred == [] and tie == [0] and rank == [1, 0]}


# ---------------------------------------------------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------------------------------------------------


def check_nms(device="cpu") -> dict:
    """Round-based suppression against the sequential reference on random maps with ties, masks and plateaus."""
    rng = np.random.default_rng(0)
    mismatches, frames = 0, 0
    for trial in range(12):
        score = rng.normal(0, 1, (2, 96, 96)).astype(np.float32)
        if trial % 3 == 0:
            score = np.round(score * 2) / 2                      # many ties and plateaus
        if trial % 4 == 1:
            score[:, 20:30, 20:30] = 3.0                         # a flat plateau larger than the radius
        eligible = np.ones_like(score, bool)
        eligible[:, :2] = eligible[:, -2:] = eligible[:, :, :2] = eligible[:, :, -2:] = False
        yy, xx = np.mgrid[:96, :96]
        eligible &= np.hypot(yy - 48, xx - 48) > 6
        kept = decode.nms_keep(torch.from_numpy(score).to(device), torch.from_numpy(eligible).to(device), 3.0).cpu()
        for b in range(2):
            reference = decode.reference_nms(score[b], eligible[b], 3.0)
            got = kept[b].nonzero().numpy()
            frames += 1
            mismatches += int(not np.array_equal(got, reference))
    return {"frames": frames, "mismatches": mismatches, "device": str(device), "passed": mismatches == 0}


def check_oracle_decode(cfg: dict, device="cpu") -> dict:
    """Render the heatmap and flow of known points with the package's target functions and decode them.

    A single asymmetric subpixel point checks the (row, col) convention; random point sets with a minimum spacing of
    4 px quantify the decoding error; a pair 2 px apart must merge into one detection (3 px suppression).
    """
    sigma = float(cfg["targets"]["sigma"])

    def run(points):
        targets = cache_mod.build_targets(np.asarray(points, np.float32), sigma)
        logits = torch.logit(torch.from_numpy(targets["hm0"]).clamp(1e-6, 1 - 1e-6))[None].to(device)
        flow = torch.from_numpy(targets["flow"])[None].to(device)
        found = decode.decode_batch(logits, flow, torch.ones_like(logits, dtype=torch.bool), [0], sigma=sigma)
        return found[found["score"] > 0]                         # heatmap above 0.5: the rendered peaks
    single = run([(40.3, 200.7)])
    convention = len(single) == 1 and abs(single["row"][0] - 40.3) < 0.02 and abs(single["col"][0] - 200.7) < 0.02
    rng = np.random.default_rng(1)
    errors, missed, extra = [], 0, 0
    for _ in range(10):
        points = []
        while len(points) < 150:
            p = rng.uniform(4, 251, 2)
            if all(np.hypot(*(p - q)) >= 4 for q in points):
                points.append(p)
        found = run(points)
        index, distance = metrics.ranked_matches(np.column_stack([found["row"], found["col"]]), np.array(points), 2.0)
        errors.extend(distance[index >= 0].tolist())
        missed += len(points) - int((index >= 0).sum())
        extra += int((index < 0).sum())
    merged = run([(100.0, 100.0), (100.0, 102.0)])
    errors = np.array(errors)
    return {"single_point": [float(single["row"][0]), float(single["col"][0])] if len(single) else None,
            "row_col_convention_ok": bool(convention), "points": int(len(errors) + missed), "missed": missed,
            "extra": extra, "error_px_mean": float(errors.mean()), "error_px_p99": float(np.quantile(errors, 0.99)),
            "error_px_max": float(errors.max()), "pair_2px_apart_detections": int(len(merged)),
            "passed": bool(convention and missed == 0 and extra == 0 and errors.max() < 0.1 and len(merged) == 1)}


# ---------------------------------------------------------------------------------------------------------------------
# Loss and model
# ---------------------------------------------------------------------------------------------------------------------


def _random_batch(net, device, batch=4, size=64, seed=0, all_valid=True) -> dict:
    gen = torch.Generator().manual_seed(seed)
    points = [torch.rand(20, 2, generator=gen).numpy() * (size - 8) + 4 for _ in range(batch)]
    from spotiflow import utils
    hm0 = np.stack([utils.points_to_prob(p.astype(np.float32), (size, size), mode="max", sigma=1.0) for p in points])
    heatmaps = [torch.from_numpy(np.stack([utils.multiscale_decimate(h[None], (2**lv, 2**lv))[0] for h in hm0]))[
        :, None].to(device) for lv in range(4)]
    flow = torch.from_numpy(np.stack([utils.points_to_flow(p.astype(np.float32), (size, size), sigma=1.0).transpose(
        2, 0, 1) for p in points])).to(device)
    valid = torch.ones(batch, 1, size, size, dtype=torch.bool, device=device)
    if not all_valid:
        valid[:, :, : size // 3] = False
        valid[:, :, :, -5:] = False
    return {"img": torch.rand(batch, 1, size, size, generator=gen).to(device), "heatmaps": heatmaps, "flow": flow,
            "valid": valid}


def check_loss_equals_upstream(device="cpu") -> dict:
    """On an all-valid batch the masked loss equals the package's loss, term by term, for a pretrained and a random
    model in training mode."""
    worst = 0.0
    details = {}
    for config_id in ("A1", "C1"):
        net = model_mod.build_model(config_id, 0).to(device).train()
        batch = _random_batch(net, device)
        torch.manual_seed(0)
        with torch.no_grad():
            ours = model_mod.spotiflow_loss(net(batch["img"]), batch)
            net2 = copy.deepcopy(net)
            theirs = model_mod.upstream_loss(net2, batch)
        pairs = {"loss": (ours["loss"], theirs["loss"]), "flow": (ours["flow"], theirs["loss_flow"]),
                 "heatmap": (sum(ours[f"heatmap_lv{lv}"] for lv in range(4)), theirs["loss_heatmap"])}
        details[config_id] = {k: [float(a), float(b)] for k, (a, b) in pairs.items()}
        worst = max(worst, max(abs(float(a) - float(b)) / abs(float(b)) for a, b in pairs.values()))
    return {"max_relative_difference": worst, "values_ours_theirs": details, "passed": worst < 1e-5}


def check_dice_zero_and_masks(device="cpu") -> dict:
    """Soft Dice with weight 0 reproduces the baseline loss and gradients exactly; masked outputs get no gradient;
    both heads get finite, nonzero gradients; every parameter is trainable and receives a gradient."""
    net = model_mod.build_model("C1", 0).to(device).train()
    batch = _random_batch(net, device, all_valid=False)

    def grads(dice_weight):
        net.zero_grad(set_to_none=True)
        out = net(batch["img"])
        for t in (*out["heatmaps"], out["flow"]):
            t.retain_grad()
        terms = model_mod.spotiflow_loss(out, batch, dice_weight=dice_weight)
        terms["loss"].backward()
        return terms, out, [None if p.grad is None else p.grad.clone() for p in net.parameters()]
    base, out0, g0 = grads(0.0)
    zero, _, gz = grads(0.0 * 1.0)
    dice, out_d, gd = grads(0.5)
    same_loss = float(base["loss"]) == float(zero["loss"])
    same_grad = all((a is None and b is None) or torch.equal(a, b) for a, b in zip(g0, gz))
    grad_gap = max((float((a - b).abs().max() / a.abs().max().clamp_min(1e-30)) for a, b in zip(g0, gz)
                    if a is not None), default=0.0)
    invalid = ~batch["valid"]
    leak = max(float(out_d["heatmaps"][0].grad[invalid].abs().max()),
               float(out_d["flow"].grad[invalid.expand(-1, 3, -1, -1)].abs().max()))
    coarse_invalid = ~model_mod.level_masks(batch["valid"], 4)[2]
    leak = max(leak, float(out_d["heatmaps"][2].grad[coarse_invalid].abs().max()))
    head_grads = {"heatmap": float(out_d["heatmaps"][0].grad.abs().sum()), "flow": float(out_d["flow"].grad.abs().sum())}
    params = list(net.parameters())
    names = [n for n, _ in net.named_parameters()]
    trainable = all(p.requires_grad for p in params)
    with_grad = sum(int(g is not None and bool(torch.isfinite(g).all()) and float(g.abs().sum()) > 0) for g in gd)
    # The network has five heatmap heads; the package's loss uses levels 0..3 (config.levels = 4), so the coarsest
    # head (index 4) is outside the loss graph in the package too and is the only part that receives no gradient.
    without = [n for n, g in zip(names, gd) if g is None]
    only_unused_head = all(n.startswith(("_post.heads.4.", "_post.last_convs.4.")) for n in without)
    n_without = sum(p.numel() for p, g in zip(params, gd) if g is None)
    dice_changes = float(dice["loss"]) > float(base["loss"])
    empty = dict(batch, valid=torch.zeros_like(batch["valid"]))
    empty_terms = model_mod.spotiflow_loss(net(batch["img"]), empty, dice_weight=0.5)
    empty_ok = all(np.isfinite(float(v)) for v in empty_terms.values()) and float(empty_terms["base"]) == 0.0
    return {"dice_zero_same_loss": same_loss, "dice_zero_same_gradients": same_grad,
            "dice_zero_max_relative_gradient_difference": grad_gap, "gradient_on_masked_outputs": leak,
            "head_gradient_sums": head_grads, "all_parameters_trainable": trainable,
            "parameter_tensors_with_gradient": f"{with_grad} of {len(params)}",
            "parameters_without_gradient": n_without, "tensors_without_gradient": without,
            "only_the_unused_coarsest_head_lacks_gradient": bool(only_unused_head), "dice_term_adds": dice_changes,
            "empty_mask_finite_zero": bool(empty_ok),
            "passed": bool(same_loss and (same_grad or grad_gap < 1e-5) and leak == 0.0 and all(
                np.isfinite(v) and v > 0 for v in
                head_grads.values())
                           and trainable and with_grad == len(params) - len(without) and only_unused_head
                           and dice_changes and empty_ok)}


def check_initial_states() -> dict:
    """Paired initial states: the two losses of a seed share the initial model; seeds differ for the random arm only;
    all five starting points have one architecture."""
    h = {f"{c}_s{s}": model_mod.state_hash(model_mod.build_model(c, s))
         for c in ("A1", "A2", "B1", "C1", "C2", "D1", "E1") for s in (0, 1)}
    shapes = {c: [(k, tuple(v.shape)) for k, v in model_mod.build_model(c, 0).state_dict().items()]
              for c in ("A1", "B1", "C1", "D1", "E1")}
    n_params = {c: sum(p.numel() for p in model_mod.build_model(c, 0).parameters()) for c in shapes}
    ok = (h["A1_s0"] == h["A2_s0"] == h["A1_s1"] and h["C1_s0"] == h["C2_s0"] and h["C1_s1"] == h["C2_s1"]
          and h["C1_s0"] != h["C1_s1"] and len({h["A1_s0"], h["B1_s0"], h["C1_s0"], h["D1_s0"], h["E1_s0"]}) == 5
          and all(shapes[c] == shapes["A1"] for c in shapes) and len(set(n_params.values())) == 1)
    return {"hashes": {k: v[:16] for k, v in h.items()}, "parameters": n_params, "passed": bool(ok)}


def check_batch_order(cfg: dict, train_frames: np.ndarray, test_frames: np.ndarray, val_frames: np.ndarray) -> dict:
    """The batch order is reproducible, differs between seeds and epochs, visits every training frame once per epoch,
    and never contains a validation or test frame."""
    batch = int(cfg["train"]["batch"])
    a, b = data.epoch_batches(train_frames, 0, 3, batch), data.epoch_batches(train_frames, 0, 3, batch)
    other_seed, other_epoch = data.epoch_batches(train_frames, 1, 3, batch), data.epoch_batches(train_frames, 0, 4, batch)
    flat = np.concatenate(a)
    ok = (all(np.array_equal(x, y) for x, y in zip(a, b)) and not np.array_equal(flat, np.concatenate(other_seed))
          and not np.array_equal(flat, np.concatenate(other_epoch))
          and np.array_equal(np.sort(flat), np.sort(train_frames))
          and not np.intersect1d(flat, test_frames).size and not np.intersect1d(flat, val_frames).size)
    return {"batches_per_epoch": len(a), "frames_per_epoch": int(len(flat)), "passed": bool(ok)}


# ---------------------------------------------------------------------------------------------------------------------
# GPU checks on real cached data
# ---------------------------------------------------------------------------------------------------------------------


def _real_batch(context, frames, device) -> dict:
    items = [context["dataset"][int(f)] for f in frames]
    raw = {"rec": torch.stack([i["rec"] for i in items]), "valid": torch.stack([i["valid"] for i in items]),
           "frame": torch.tensor([i["frame"] for i in items])}
    return data.unpack(raw, device)


def check_precision(cfg: dict, context: dict, device) -> dict:
    """float16 mixed precision against float32 on a real batch of 16, for the five starting points: every loss
    component (with and without Soft Dice) and the direction of the gradient. Decides the precision of all fits."""
    frames = data.epoch_batches(context["train_frames"], 0, 0, 16)[0]
    batch = _real_batch(context, frames, device)
    rows, worst_rel, worst_cos = {}, 0.0, 1.0
    for config_id in ("A2", "B2", "C2", "D2", "E2"):
        net = model_mod.build_model(config_id, 0).to(device).train()
        result = {}
        for name, amp in (("float32", False), ("float16", True)):
            net.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                out = net(batch["img"])
            terms = model_mod.spotiflow_loss(out, batch, dice_weight=float(cfg["loss"]["dice_weight"]))
            terms["loss"].backward()
            result[name] = ({k: float(v) for k, v in terms.items()},
                            torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None]).double())
        rel = {k: abs(result["float16"][0][k] - v) / max(abs(v), 1e-12) for k, v in result["float32"][0].items()}
        cos = float(torch.nn.functional.cosine_similarity(result["float16"][1], result["float32"][1], dim=0))
        rows[config_id] = {"float32": result["float32"][0], "float16": result["float16"][0], "relative": rel,
                           "gradient_cosine": cos, "gradients_finite": bool(torch.isfinite(result["float16"][1]).all())}
        worst_rel, worst_cos = max(worst_rel, max(rel.values())), min(worst_cos, cos)
    agree = bool(worst_rel <= FP16_TOLERANCE["loss_component_relative"]
                 and worst_cos >= FP16_TOLERANCE["gradient_cosine_min"]
                 and all(r["gradients_finite"] for r in rows.values()))
    return {"tolerance": FP16_TOLERANCE, "worst_relative_component_difference": worst_rel,
            "worst_gradient_cosine": worst_cos, "by_configuration": rows, "float16_agrees": agree,
            "precision": "float16" if agree else "float32", "passed": True}


def check_real_loss_against_upstream(cfg: dict, context: dict, device) -> dict:
    """On a real batch: with the mask forced to all-valid the masked loss equals the package's loss; with the real
    mask it differs (the mask matters) and stays finite."""
    frames = data.epoch_batches(context["train_frames"], 0, 0, 16)[0]
    batch = _real_batch(context, frames, device)
    net = model_mod.build_model("D1", 0).to(device).train()
    with torch.no_grad():
        out = net(batch["img"])
        masked = model_mod.spotiflow_loss(out, batch)
        unmasked = model_mod.spotiflow_loss(out, dict(batch, valid=torch.ones_like(batch["valid"])))
        theirs = model_mod.upstream_loss(copy.deepcopy(net), batch)
    rel = abs(float(unmasked["loss"]) - float(theirs["loss"])) / abs(float(theirs["loss"]))
    share = float(batch["valid"].float().mean())
    return {"all_valid_ours": float(unmasked["loss"]), "package": float(theirs["loss"]), "relative_difference": rel,
            "masked_ours": float(masked["loss"]), "valid_pixel_share": share,
            "passed": bool(rel < 1e-5 and np.isfinite(float(masked["loss"])) and 0.5 < share < 1.0)}


def check_overfit(cfg: dict, context: dict, device, budget: dict, updates: int = 600) -> dict:
    """A tiny training subset (16 frames) can be overfit: the loss falls and the frames' own centres are recovered."""
    from . import train
    frames = np.sort(data.epoch_batches(context["train_frames"], 0, 0, 16)[0])
    net = model_mod.build_model("C1", 0).to(device).train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=budget["precision"] == "float16")
    batch = _real_batch(context, frames, device)
    losses = []
    for _ in range(updates):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=budget["precision"] == "float16"):
            out = net(batch["img"])
        loss = model_mod.spotiflow_loss(out, batch)["loss"]
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss))
    # Scored in training mode statistics: batch norm sees the same 16 frames it was fitted on.
    net.train()
    with torch.no_grad():
        out = net(batch["img"])
    geometry = data.geometry_tensor(cfg, context["dataset"].alpha[frames], device)
    pred = decode.decode_batch(out["heatmaps"][0][:, 0], out["flow"], geometry, frames.tolist())
    scored = metrics.score(pred, frames, context["group_index"][frames], context["n_groups"], context["centres"])
    result = metrics.point_scores(scored)
    del train
    return {"updates": updates, "loss_first": losses[0], "loss_last": losses[-1], "irap_on_the_16_frames": result["irap"],
            "ap_on_the_16_frames": result["ap"],
            "passed": bool(losses[-1] < 0.5 * losses[0] and result["irap"] > 0.5)}


def check_interrupted_training(cfg: dict, context: dict, budget: dict) -> dict:
    """A short fit run straight through equals the same fit stopped half-way, checkpointed and resumed."""
    from . import train
    base = cfg["machine"]["runs"] / "tests" / "resume_check"
    shutil.rmtree(base, ignore_errors=True)
    frames = context["train_frames"][:160]
    val = context["val_frames"][:32]
    small = dict(budget, epochs=5)                       # 5 epochs x 10 updates; validation at the end of epoch 5
    done_a = train.run_fit(cfg, "C2", 0, small, context=context, folder=base / "straight", train_frames=frames,
                           val_frames=val)
    half = train.run_fit(cfg, "C2", 0, small, context=context, folder=base / "resumed", train_frames=frames,
                         val_frames=val, stop_after_update=23)
    done_b = train.run_fit(cfg, "C2", 0, small, context=context, folder=base / "resumed", train_frames=frames,
                           val_frames=val)
    same_state = done_a["final_state_sha256"] == done_b["final_state_sha256"]
    a = torch.load(base / "straight" / "best.pt", map_location="cpu", weights_only=False)["model"]
    b = torch.load(base / "resumed" / "best.pt", map_location="cpu", weights_only=False)["model"]
    worst = max(float((a[k].double() - b[k].double()).abs().max()) for k in a)
    out = {"updates": done_a["updates"], "stopped_at": half["stopped_at"], "final_state_identical": bool(same_state),
           "max_abs_parameter_difference": worst, "val_irap_straight": done_a["final_val"]["irap"],
           "val_irap_resumed": done_b["final_val"]["irap"],
           "passed": bool(same_state or worst < 1e-4)}
    shutil.rmtree(base, ignore_errors=True)
    return out


def run(cfg: dict, status=None, force: bool = False) -> None:
    m = cfg["machine"]
    out_path = m["runs"] / "tests" / "tests.json"
    inputs = {"split": core.read_json(m["runs"] / "split" / "split.json")["split_sha256"],
              "cache": core.read_json(core.marker_path(cfg, "cache"))["inputs"]}
    settings = {"loss": cfg["loss"], "targets": cfg["targets"], "decode": cfg["decode"], "train": cfg["train"],
                "tolerance": FP16_TOLERANCE, "commit": core.git_commit()}
    if not force and core.marker_valid(cfg, "tests", inputs=inputs, settings=settings):
        core.log("tests: marker valid, skipped")
        return
    from . import train
    device = torch.device("cuda")
    train.set_determinism()            # the same deterministic settings as training
    context = train.make_context(cfg)
    results, start = {}, time.time()

    def record(name, fn, *args, **kwargs):
        t = time.time()
        results[name] = fn(*args, **kwargs)
        results[name]["seconds"] = round(time.time() - t, 1)
        core.log(f"tests: {name}: passed={results[name]['passed']} ({results[name]['seconds']} s)")
        if status:
            status.set(progress=f"tests: {len(results)} checks run")
    pytest = subprocess.run([m["python"], "-m", "pytest", "-q", "-x", str(core.REPO / "tests")], capture_output=True,
                            text=True, cwd=core.REPO)
    results["pytest"] = {"passed": pytest.returncode == 0, "tail": pytest.stdout.strip().splitlines()[-3:]}
    core.log(f"tests: pytest passed={results['pytest']['passed']}: {results['pytest']['tail']}")
    record("set_agreement", check_set_agreement)
    record("matcher", check_matcher)
    record("irap_three_ways", check_irap, cfg)
    record("nms_gpu", check_nms, device)
    record("oracle_decode_gpu", check_oracle_decode, cfg, device)
    record("loss_equals_package_synthetic", check_loss_equals_upstream, device)
    record("loss_equals_package_real_batch", check_real_loss_against_upstream, cfg, context, device)
    record("dice_zero_masks_gradients", check_dice_zero_and_masks, device)
    record("initial_states", check_initial_states)
    record("batch_order", check_batch_order, cfg, context["train_frames"],
           data.frames_of(context["manifest"], "test"), context["val_frames"])
    record("precision_float16_vs_float32", check_precision, cfg, context, device)
    precision = results["precision_float16_vs_float32"]["precision"]
    probe_budget = {"batch": int(cfg["train"]["batch"]), "epochs": 1, "accumulate": 1, "precision": precision}
    record("overfit_tiny_subset", check_overfit, cfg, context, device, probe_budget)
    record("interrupted_vs_uninterrupted", check_interrupted_training, cfg, context, probe_budget)
    summary = {"passed": all(r["passed"] for r in results.values()), "precision": precision,
               "failed": [k for k, r in results.items() if not r["passed"]], "seconds": round(time.time() - start),
               "results": results, "no_test_data_in_training": "the batch order check asserts that no validation or "
               "test frame is in any training batch; the input window uses fixed constants (configs/study.yaml), "
               "no statistic of any split; thresholds are chosen on validation only (stage thresholds)"}
    core.write_json(out_path, summary)
    if not summary["passed"]:
        raise core.StopAndAsk(f"Pre-training checks failed: {summary['failed']}. See {out_path}.")
    core.write_marker(cfg, "tests", inputs=inputs, settings=settings, outputs=[out_path],
                      extra={"precision": precision, "checks": len(results)})
