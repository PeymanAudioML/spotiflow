"""Training-time augmentation by the eight flips and quarter turns of the square frame.

A frame, its heatmap targets at every level, its flow target and its supervision mask are transformed together. The
operations act on the array (a flip maps index r to 255 - r), so every cached target stays exact at every level: a
2 x 2 block of pixels maps onto a 2 x 2 block. The direct beam, at pixel (128, 128) in the stored frames, lands on
pixel 127 along a flipped axis; the supervision mask is transformed with the frame, so the beam exclusion follows it.

Flow target ``(z', y', x')``: a transposition swaps ``y'`` and ``x'``, a flip of the rows negates ``y'``, a flip of the
columns negates ``x'``. The disk radius given to a FiLM model does not change. Validation frames are never transformed.
"""

import numpy as np
import torch

AUG_STREAM = 20261227            # stream of the augmentation draws, separate from the batch order and the initialization
# (transpose, flip rows, flip columns), applied in this order; index 0 is the identity. Together: the 8 symmetries of a square.
OPS = tuple((t, fr, fc) for t in (False, True) for fr in (False, True) for fc in (False, True))


def ops_for(seed: int, update: int, n: int) -> np.ndarray:
    """The operation of each of the ``n`` frames of a batch: a pure function of (seed, update), the same after a restart."""
    return np.random.default_rng([AUG_STREAM, int(seed), int(update)]).integers(0, len(OPS), int(n))


def transform_map(x: torch.Tensor, op: int) -> torch.Tensor:
    """Apply operation ``op`` to the last two axes of ``x`` (square maps of any size)."""
    t, fr, fc = OPS[int(op)]
    if t:
        x = x.transpose(-2, -1)
    dims = [d for d, on in ((-2, fr), (-1, fc)) if on]
    return x.flip(dims) if dims else x


def transform_flow(flow: torch.Tensor, op: int) -> torch.Tensor:
    """Apply operation ``op`` to a flow ``(..., 3, H, W)`` with channels ``(z', y', x')``: the map and the vector."""
    t, fr, fc = OPS[int(op)]
    z, y, x = transform_map(flow, op).unbind(-3)
    if t:
        y, x = x, y
    if fr:
        y = -y
    if fc:
        x = -x
    return torch.stack([z, y, x], dim=-3)


def transform_points(points: np.ndarray, op: int, size: int = 256) -> np.ndarray:
    """Where ``(n, 2)`` (row, col) positions land under operation ``op`` on a ``size`` x ``size`` frame."""
    t, fr, fc = OPS[int(op)]
    p = np.array(points, dtype=np.float64, copy=True).reshape(-1, 2)
    if t:
        p = p[:, ::-1].copy()
    if fr:
        p[:, 0] = size - 1 - p[:, 0]
    if fc:
        p[:, 1] = size - 1 - p[:, 1]
    return p


def apply(batch: dict, ops) -> dict:
    """Transform every frame of an unpacked batch (``img``, ``heatmaps``, ``flow``, ``valid``) by its own operation."""
    ops = np.asarray(ops)
    if len(ops) != len(batch["img"]):
        raise ValueError(f"{len(ops)} operations for {len(batch['img'])} frames")
    out = {"img": torch.empty_like(batch["img"]), "heatmaps": [torch.empty_like(h) for h in batch["heatmaps"]],
           "flow": torch.empty_like(batch["flow"]), "valid": torch.empty_like(batch["valid"]), "frame": batch["frame"]}
    for op in np.unique(ops):
        k = torch.from_numpy(np.flatnonzero(ops == op)).to(batch["img"].device)
        out["img"][k] = transform_map(batch["img"][k], op)
        out["valid"][k] = transform_map(batch["valid"][k], op)
        out["flow"][k] = transform_flow(batch["flow"][k], op)
        for target, source in zip(out["heatmaps"], batch["heatmaps"]):
            target[k] = transform_map(source[k], op)
    return out


def info() -> dict:
    return {"operations": "the 8 flips and quarter turns of the frame, one drawn per frame and update",
            "stream": [AUG_STREAM, "seed", "update"], "applied_to": ["img", "heatmaps", "flow", "valid"],
            "validation": "not transformed"}
