"""Matching and scores (plan, section 5).

The primary endpoint, frame-balanced linear IR-AP, is computed with the earlier project's own code: ``v3/metrics.py``
is read unchanged from ``origin/main`` of that repository (:func:`load_v3`) and its ``reference_weights`` and
``RankedLevels`` are called with crystal groups in the place of families. An independent brute-force IR-AP in the
tests checks the result.

Matching follows the earlier ranked matcher: within a frame, candidates in descending score (ties by anchor row, then
column) each take the nearest unmatched reference within the inclusive radius (ties: A7 order). The matches of every
threshold are a prefix of these matches, so one pass gives the curves and every operating point.
"""

import importlib.util
import subprocess
import sys
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import core

V3_PATH = "src/dinoexplora_pilot/v3/metrics.py"
PRIMARY = "frame_balanced__linear"
_V3 = None


def load_v3(cfg: dict):
    """The earlier project's ``v3/metrics.py`` module, read from ``origin/main`` and cached under ``<runs>/vendor``."""
    global _V3
    if _V3 is None:
        m = cfg["machine"]
        source = subprocess.run(["git", "-C", str(m["a7_repo"]), "show", f"{m['a7_ref']}:{V3_PATH}"],
                                capture_output=True, text=True, check=True).stdout
        path = m["runs"] / "vendor" / "v3_metrics.py"
        if not path.exists() or path.read_text() != source:
            core.write_text(path, source)
        spec = importlib.util.spec_from_file_location("v3_metrics_vendored", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["v3_metrics_vendored"] = module
        spec.loader.exec_module(module)
        _V3 = module
    return _V3


def ranked_matches(pred: np.ndarray, ref: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """For each prediction (already in ranking order) the matched reference index (-1 = false positive) and distance."""
    pred, ref = np.asarray(pred, np.float64).reshape(-1, 2), np.asarray(ref, np.float64).reshape(-1, 2)
    ref_index = np.full(len(pred), -1, dtype=np.int64)
    distance = np.full(len(pred), np.nan)
    if not len(pred) or not len(ref):
        return ref_index, distance
    edges = cKDTree(pred).sparse_distance_matrix(cKDTree(ref), np.nextafter(radius, np.inf), output_type="coo_matrix")
    d = np.hypot(*(pred[edges.row] - ref[edges.col]).T)
    keep = d <= radius
    p, r, d = edges.row[keep], edges.col[keep], d[keep]
    order = np.lexsort((r, d, p))
    taken = np.zeros(len(ref), bool)
    for pi, ri, di in zip(p[order].tolist(), r[order].tolist(), d[order].tolist()):
        if ref_index[pi] < 0 and not taken[ri]:
            ref_index[pi], distance[pi] = ri, di
            taken[ri] = True
    return ref_index, distance


def set_agreement(pred: np.ndarray, ref: np.ndarray, tolerance: float = 2.0) -> float:
    """Unit-strength peak-set agreement ``S = 2 / (N + K) max_M sum max(0, 1 - d / tolerance)``.

    Maximum-weight partial one-to-one assignment, solved exactly on each connected component of the graph of pairs
    closer than the tolerance. One empty set gives 0; two empty sets give NaN (the caller excludes and counts them).
    """
    pred, ref = np.asarray(pred, np.float64).reshape(-1, 2), np.asarray(ref, np.float64).reshape(-1, 2)
    n, k = len(ref), len(pred)
    if n == 0 and k == 0:
        return float("nan")
    if n == 0 or k == 0:
        return 0.0
    edges = cKDTree(ref).sparse_distance_matrix(cKDTree(pred), tolerance, output_type="coo_matrix")
    d = np.hypot(*(ref[edges.row] - pred[edges.col]).T)
    keep = d < tolerance
    r, p, w = edges.row[keep], edges.col[keep], 1.0 - d[keep] / tolerance
    if not len(w):
        return 0.0
    graph = coo_matrix((np.ones(len(w)), (r, n + p)), shape=(n + k, n + k))
    _, label = connected_components(graph, directed=False)
    total = 0.0
    order = np.argsort(label[r], kind="stable")
    r, p, w = r[order], p[order], w[order]
    bounds = np.flatnonzero(np.diff(label[r])) + 1
    for rr, pp, ww in zip(np.split(r, bounds), np.split(p, bounds), np.split(w, bounds)):
        if len(ww) == 1:
            total += ww[0]
            continue
        ur, ri = np.unique(rr, return_inverse=True)
        up, pi = np.unique(pp, return_inverse=True)
        weights = np.zeros((len(ur), len(up)))
        weights[ri, pi] = ww
        rows, cols = linear_sum_assignment(weights, maximize=True)
        total += weights[rows, cols].sum()
    return float(2.0 * total / (n + k))


@dataclass
class Scored:
    """Predictions of a set of frames matched to their references.

    ``frames`` are the scored frame ids (``n_frames``); per-candidate arrays are aligned with ``pred``; per-reference
    arrays cover every reference of the scored frames in frame order, then A7 order.
    """

    frames: np.ndarray            # (n_frames,) frame id
    frame_group: np.ndarray       # (n_frames,) group index 0..n_groups-1
    n_groups: int
    pred: np.ndarray              # structured candidates (decode.COLUMNS), by frame then descending score
    pred_frame: np.ndarray        # (n_pred,) position of the candidate's frame in ``frames``
    pred_ref: np.ndarray          # (n_pred,) matched reference index into the reference arrays, -1 = FP
    pred_distance: np.ndarray     # (n_pred,) distance to the matched reference (refined coordinates), NaN for FP
    ref_frame: np.ndarray         # (n_ref,) position of the reference's frame in ``frames``
    ref_rc: np.ndarray            # (n_ref, 2)
    ref_strength: np.ndarray      # (n_ref,) I_G
    ref_pred: np.ndarray          # (n_ref,) index of the matching candidate, -1 = never matched
    radius: float
    # Three-class (A8) scoring only; None for the two-class (A7) scoring.
    duplicate: np.ndarray | None = None       # (n_pred,) false positive beside an already claimed peak or unresolved site
    ignored: np.ndarray | None = None         # candidates absorbed by unresolved sites (removed from ``pred``), or flags
    ignored_per_frame: np.ndarray | None = None   # (n_frames,) number of absorbed candidates
    unresolved_per_frame: np.ndarray | None = None  # (n_frames,) number of unresolved sites


def score(pred: np.ndarray, frames: np.ndarray, frame_group: np.ndarray, n_groups: int, centres: dict,
          radius: float = 2.0, use_anchor: bool = False, unresolved: dict | None = None, ignore_radius: float = 2.0,
          count_ignored_as_false: bool = False) -> Scored:
    """Match the candidates of ``frames`` to the reference peaks with the ranked matcher.

    With ``unresolved`` (A8: ``start``, ``row``, ``col`` per frame, like ``centres``) the three-class rule of the label
    study (v2, section 7) is applied: peaks first; then every candidate left over, in ranking order, is absorbed by the
    nearest unclaimed unresolved site within ``ignore_radius`` (inclusive) and leaves the ranked list; the rest are
    false positives, flagged ``duplicate`` when they lie within reach of a peak or an unresolved site (all of which
    were claimed earlier). ``count_ignored_as_false`` keeps the absorbed candidates as false positives (sensitivity
    check). Without ``unresolved`` the result is the two-class scoring used for A7, unchanged."""
    frames = np.asarray(frames)
    position = {int(f): i for i, f in enumerate(frames)}
    pred_frame = np.fromiter((position[int(f)] for f in pred["frame"]), np.int64, len(pred))
    if np.any(np.diff(pred_frame) < 0):
        raise ValueError("candidates must be grouped by frame in the order of `frames`")
    starts = np.searchsorted(pred_frame, np.arange(len(frames) + 1))
    counts = np.array([centres["start"][f + 1] - centres["start"][f] for f in frames], dtype=np.int64)
    ref_start = np.r_[0, np.cumsum(counts)]
    ref_rc = np.empty((ref_start[-1], 2))
    ref_strength = np.empty(ref_start[-1])
    pred_ref = np.full(len(pred), -1, np.int64)
    pred_distance = np.full(len(pred), np.nan)
    ref_pred = np.full(ref_start[-1], -1, np.int64)
    absorbed, duplicate = np.zeros(len(pred), bool), np.zeros(len(pred), bool)
    n_sites = np.zeros(len(frames), np.int64)
    rows = pred["anchor_row" if use_anchor else "row"].astype(np.float64)
    cols = pred["anchor_col" if use_anchor else "col"].astype(np.float64)
    for i, f in enumerate(frames):
        a, b = centres["start"][f], centres["start"][f + 1]
        ref = np.column_stack([centres["row"][a:b], centres["col"][a:b]]).astype(np.float64)
        ref_rc[ref_start[i]:ref_start[i + 1]] = ref
        ref_strength[ref_start[i]:ref_start[i + 1]] = centres["I_G"][a:b]
        s, e = starts[i], starts[i + 1]
        points = np.column_stack([rows[s:e], cols[s:e]])
        index, distance = ranked_matches(points, ref, radius)
        hit = index >= 0
        pred_ref[s:e][hit] = index[hit] + ref_start[i]
        pred_distance[s:e] = distance
        ref_pred[index[hit] + ref_start[i]] = np.flatnonzero(hit) + s
        if unresolved is not None:
            ua, ub = unresolved["start"][f], unresolved["start"][f + 1]
            sites = np.column_stack([unresolved["row"][ua:ub], unresolved["col"][ua:ub]]).astype(np.float64)
            n_sites[i] = len(sites)
            left = np.flatnonzero(~hit)
            if len(sites) and len(left):
                taken, _ = ranked_matches(points[left], sites, ignore_radius)
                absorbed[s:e][left[taken >= 0]] = True
            rest = ~hit & ~absorbed[s:e]
            if rest.any():
                near = np.zeros(e - s, bool)
                if len(ref):
                    near |= cKDTree(ref).query(points)[0] <= radius
                if len(sites):
                    near |= cKDTree(sites).query(points)[0] <= ignore_radius
                duplicate[s:e] = rest & near
    ref_frame = np.repeat(np.arange(len(frames)), counts)
    if unresolved is None:
        return Scored(frames, np.asarray(frame_group), n_groups, pred, pred_frame, pred_ref, pred_distance,
                      ref_frame, ref_rc, ref_strength, ref_pred, radius)
    per_frame = np.bincount(pred_frame[absorbed], minlength=len(frames))
    if count_ignored_as_false:
        return Scored(frames, np.asarray(frame_group), n_groups, pred, pred_frame, pred_ref, pred_distance, ref_frame, ref_rc,
                      ref_strength, ref_pred, radius, duplicate, absorbed, per_frame, n_sites)
    keep = ~absorbed
    new_index = np.cumsum(keep) - 1
    matched = ref_pred >= 0
    ref_pred[matched] = new_index[ref_pred[matched]]
    return Scored(frames, np.asarray(frame_group), n_groups, pred[keep], pred_frame[keep], pred_ref[keep], pred_distance[keep],
                  ref_frame, ref_rc, ref_strength, ref_pred, radius, duplicate[keep], pred[absorbed], per_frame, n_sites)


def ranked_levels(cfg: dict, s: Scored):
    """The earlier project's ``RankedLevels`` for IR-AP (frame-balanced linear) and ordinary count AP."""
    v3 = load_v3(cfg)
    weights = v3.reference_weights(s.ref_strength, s.ref_frame, s.frame_group, s.n_groups, PRIMARY)
    tp = s.pred_ref >= 0
    gain = np.zeros(len(s.pred))
    gain[tp] = weights.weight[s.pred_ref[tp]]
    count_total = np.bincount(s.frame_group[s.ref_frame], minlength=s.n_groups).astype(np.float64)
    levels = v3.RankedLevels(s.pred["score"], tp, s.frame_group[s.pred_frame], s.n_groups,
                             {"irap": gain, "ap": tp.astype(np.float64)},
                             {"irap": weights.family_total, "ap": count_total})
    return levels, weights


def irap_and_ap(cfg: dict, s: Scored) -> dict:
    """Point estimates: IR-AP, ordinary AP, and the final (threshold-free) weighted and count recall."""
    levels, _ = ranked_levels(cfg, s)
    out = levels.evaluate(np.ones((1, s.n_groups)))
    return {"irap": float(out["irap__irap"][0]), "ap": float(out["irap__ap"][0]),
            "final_weighted_recall": float(out["final_recall__irap"][0]),
            "final_count_recall": float(out["final_recall__ap"][0]),
            "candidates_per_frame": float(len(s.pred) / max(1, len(s.frames))),
            "references": int(len(s.ref_frame))}


def brute_irap(scores, tp, gain, total_weight) -> float:
    """Independent IR-AP for the tests: ``sum_j P_j (R_j - R_{j-1})`` over descending distinct score levels."""
    scores, tp, gain = np.asarray(scores, np.float64), np.asarray(tp, bool), np.asarray(gain, np.float64)
    result, seen, hits, recall = 0.0, 0, 0, 0.0
    for level in sorted(set(scores.tolist()), reverse=True):
        at = scores == level
        seen += int(at.sum())
        hits += int(tp[at].sum())
        new_recall = recall + gain[at].sum() / total_weight
        result += (hits / seen) * (new_recall - recall)
        recall = new_recall
    return result


def point_scores(s: Scored) -> dict:
    """IR-AP (frame-balanced linear), ordinary AP and final recalls without resampling, in O(candidates) memory.

    Same definition as the earlier project's ``RankedLevels`` with unit multiplicities (the tests compare the two);
    used for validation during training, where the full level table would cost gigabytes.
    """
    strength = np.asarray(s.ref_strength, np.float64)
    frame_total = np.bincount(s.ref_frame, weights=strength, minlength=len(s.frames))
    eligible = frame_total > 0
    n_eligible = np.bincount(s.frame_group[eligible], minlength=s.n_groups).astype(np.float64)
    scale = np.zeros(len(s.frames))
    scale[eligible] = 1.0 / (frame_total[eligible] * n_eligible[s.frame_group[eligible]])
    weight = strength * scale[s.ref_frame]
    total_weight = float((n_eligible > 0).sum())
    tp = s.pred_ref >= 0
    gain = np.zeros(len(s.pred))
    gain[tp] = weight[s.pred_ref[tp]]
    order = np.argsort(-s.pred["score"].astype(np.float64), kind="stable")
    sc = s.pred["score"][order]
    last = np.r_[sc[1:] != sc[:-1], True] if len(sc) else np.zeros(0, bool)      # last candidate of each level
    cum_tp = np.cumsum(tp[order])[last].astype(np.float64)
    seen = (np.flatnonzero(last) + 1).astype(np.float64)
    precision = cum_tp / seen
    out = {"candidates_per_frame": float(len(s.pred) / max(1, len(s.frames))), "references": int(len(strength))}
    for name, g, total in (("irap", gain, total_weight), ("ap", tp.astype(np.float64), float(len(strength)))):
        recall = np.cumsum(g[order])[last] / total if total > 0 else np.full(int(last.sum()), np.nan)
        out[name] = float(np.sum(precision * np.diff(recall, prepend=0.0))) if total > 0 else float("nan")
        out[f"final_recall_{name}"] = float(recall[-1]) if len(recall) else 0.0
    return out
