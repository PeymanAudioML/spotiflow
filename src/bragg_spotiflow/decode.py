"""Decoding: every eligible local maximum of the finest heatmap, 3 px non-maximum suppression, flow refinement.

Rules (plan, section 5, item 1; the earlier project's ``detection.decode_centers``):

1. The geometric mask (:func:`cache.geometry_mask`, acquisition geometry only) is applied first: ineligible pixels
   can neither be candidates nor suppress one.
2. Candidates are the 8-connected local maxima of the finest heatmap, with no score cutoff and no cap.
3. Greedy suppression in descending score, ties by row then column: a kept candidate removes every candidate
   strictly closer than the radius (3 px).
4. Each kept integer anchor is refined with the package's rule for ``subpix_radius = 0``: the stereographic flow at
   the anchor is mapped back to a (row, col) vector (``flow_to_vector``); a vector longer than sqrt(2) px is rejected
   (the anchor is kept unrefined, as in ``subpixel_offset``).

Scores are the logits (monotonic in the probability, without float saturation); ``prob = sigmoid(score)``.
The suppression runs on the GPU in rounds. A candidate that outranks every undecided candidate within the radius is
kept, and the undecided candidates within the radius of a newly kept one are removed. Every candidate that greedy
suppression keeps is kept by this rule and vice versa, because a candidate is decided only when all candidates that
outrank it within the radius are decided.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

COLUMNS = ("frame", "anchor_row", "anchor_col", "row", "col", "score", "refined")


def _disk_offsets(radius: float) -> list[tuple[int, int]]:
    reach = math.ceil(radius)
    return [(dy, dx) for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1)
            if (dy or dx) and math.hypot(dy, dx) < radius]


def _neighbour_max(values: torch.Tensor, offsets, fill: float) -> torch.Tensor:
    """Maximum of ``values`` over the given (dy, dx) neighbours of each pixel (not the pixel itself)."""
    reach = max(max(abs(dy), abs(dx)) for dy, dx in offsets)
    padded = F.pad(values, (reach, reach, reach, reach), value=fill)
    h, w = values.shape[-2:]
    out = torch.full_like(values, fill)
    for dy, dx in offsets:
        out = torch.maximum(out, padded[..., reach + dy:reach + dy + h, reach + dx:reach + dx + w])
    return out


@torch.no_grad()
def nms_keep(score: torch.Tensor, eligible: torch.Tensor, radius: float) -> torch.Tensor:
    """Boolean ``(B, H, W)`` map of the candidates that survive greedy suppression (see the module docstring)."""
    b, h, w = score.shape
    masked = torch.where(eligible, score, torch.full_like(score, -torch.inf))
    ring = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    candidate = eligible & (masked >= _neighbour_max(masked, ring, -torch.inf)) & torch.isfinite(masked)
    # Priority: unique per pixel within a frame; higher = visited earlier (descending score, then row, then column).
    order = torch.sort(-masked.reshape(b, -1), dim=1, stable=True).indices
    priority = torch.empty_like(order, dtype=torch.float32)
    priority.scatter_(1, order, torch.arange(h * w, 0, -1, device=score.device, dtype=torch.float32).expand(b, -1))
    priority = priority.reshape(b, h, w)
    offsets = _disk_offsets(radius)
    undecided, kept = candidate.clone(), torch.zeros_like(candidate)
    while undecided.any():
        live = torch.where(undecided, priority, torch.zeros_like(priority))
        winners = undecided & (live > _neighbour_max(live, offsets, 0.0))
        kept |= winners
        near_winner = _neighbour_max(winners.float(), offsets, 0.0) > 0
        undecided &= ~winners & ~near_winner
    return kept


@torch.no_grad()
def decode_batch(logits: torch.Tensor, flow: torch.Tensor, geometry: torch.Tensor, frames, *, radius: float = 3.0,
                 sigma: float = 1.0) -> np.ndarray:
    """Candidates of a batch as a structured array with :data:`COLUMNS`, frame by frame in descending score.

    Parameters
    ----------
    logits : torch.Tensor
        ``(B, H, W)`` finest heatmap logits (float32).
    flow : torch.Tensor
        ``(B, 3, H, W)`` normalized stereographic flow.
    geometry : torch.Tensor
        ``(B, H, W)`` Boolean eligibility from acquisition geometry.
    frames : sequence of int
        Frame index of each batch element.
    """
    logits, flow = logits.float(), flow.float()
    kept = nms_keep(logits, geometry, radius)
    index = kept.nonzero()                                  # (n, 3): batch, row, col in row-major order
    bi, ri, ci = index.unbind(1)
    score = logits[bi, ri, ci]
    f = flow[bi, :, ri, ci]                                 # (n, 3): z', y', x'
    scale = sigma / (1.0 + f[:, 0] + 1e-20)
    offset = torch.stack([f[:, 1] * scale, f[:, 2] * scale], dim=1)
    refined = torch.linalg.norm(offset, dim=1) <= math.sqrt(2.0)
    refined &= torch.isfinite(offset).all(dim=1)
    offset = torch.where(refined[:, None], offset, torch.zeros_like(offset))
    out = np.zeros(len(index), dtype=[("frame", np.int32), ("anchor_row", np.int16), ("anchor_col", np.int16),
                                      ("row", np.float32), ("col", np.float32), ("score", np.float32),
                                      ("refined", np.bool_)])
    frames = torch.as_tensor(np.asarray(frames), device=logits.device)
    out["frame"] = frames[bi].cpu().numpy()
    out["anchor_row"], out["anchor_col"] = ri.cpu().numpy(), ci.cpu().numpy()
    out["row"] = (ri + offset[:, 0]).cpu().numpy()
    out["col"] = (ci + offset[:, 1]).cpu().numpy()
    out["score"] = score.cpu().numpy()
    out["refined"] = refined.cpu().numpy()
    # Within a frame: descending score, ties by anchor row then column (the ranking order of the matcher).
    return out[np.lexsort((out["anchor_col"], out["anchor_row"], -out["score"].astype(np.float64), out["frame"]))]


def reference_nms(score: np.ndarray, eligible: np.ndarray, radius: float = 3.0) -> np.ndarray:
    """Plain sequential greedy suppression on one frame (slow; the reference for the tests). Returns kept (row, col)."""
    padded = np.pad(np.where(eligible, score, -np.inf), 1, constant_values=-np.inf)
    is_max = np.ones(score.shape, bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                is_max &= padded[1:-1, 1:-1] >= padded[1 + dy:padded.shape[0] - 1 + dy, 1 + dx:padded.shape[1] - 1 + dx]
    is_max &= eligible & np.isfinite(score)
    rows, cols = np.nonzero(is_max)
    order = np.lexsort((cols, rows, -score[rows, cols].astype(np.float64)))
    kept = []
    for i in order:
        r, c = rows[i], cols[i]
        if all(math.hypot(r - kr, c - kc) >= radius for kr, kc in kept):
            kept.append((r, c))
    return np.array(sorted(kept), dtype=np.int64).reshape(-1, 2)
