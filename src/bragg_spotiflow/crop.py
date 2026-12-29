"""Training on square crops of the frame, and inference on tiles (context study, 29 December 2026).

Question: how much of the whole-frame result needs the image beyond a window of 128 or 64 px? A fit with the letter
``m`` (medium, 128 px) or ``s`` (small, 64 px) sees only crops of that size in training; everything else
equals the whole-frame fit.

Training (:func:`offsets_for`, :func:`apply`). After a batch of whole frames is unpacked, every frame is replaced by
``(256 / size)**2`` crops (4 or 16), so an update has the same frames and the same number of pixels as an update of
the whole-frame fit (16 frames -> 64 crops of 128 px or 256 crops of 64 px). The image, the heatmap targets of all four
levels, the flow target and the supervision mask are cut together. Offsets are multiples of 8 px, the stride of the
coarsest heatmap level, so a crop is the same window at every level and a coarse supervision mask of a crop is the
crop of the coarse mask. The values are not changed: the targets are those of the whole frame (near a crop edge a
heatmap keeps the tail of a centre outside the crop, the flow may point to a centre outside, and the coarse levels,
a block maximum followed by a Gaussian filter, are smoothed with their real neighbours), the image keeps the fixed
log window of the whole frame, and a FiLM model gets the frame's own radius. The crop fit is thus asked for the output
of the whole-frame fit on a window; only what the model can see differs.

Where the crops lie: per axis the offset is drawn uniformly from the multiples of 8 between ``-(size - 8)`` and 248
and then moved into the frame (to 0 or to ``256 - size``). Offsets drawn uniformly between 0 and ``256 - size`` would
cover the outer 8 px of the frame 16 times (128 px) or 8 times (64 px) less often than the middle; with the rule
used here every pixel is covered between 0.52 and 1 times as often as the most covered one (:func:`coverage`), and
crops that touch the frame edge, which own most of the frame at inference, are common.

Inference (:func:`tiles`, :func:`forward_tiled`). The frame is cut into overlapping tiles, each tile is processed
alone, and the logits and the flow of the region a tile owns (up to the midlines between neighbouring tile centres)
are pasted into full-frame maps. These are decoded and scored like the output of a whole-frame pass.
"""

import numpy as np
import torch

from . import film as film_mod

CROP_STREAM = 20261229           # stream of the crop draws, separate from the batch order, the initialization and the augmentations
FRAME = 256
STEP = 8                         # stride of the coarsest heatmap level (hm3: 32 px for a 256 px frame)
SIZES = {"m": 128, "s": 64}      # fit letter -> crop side in pixels (m = medium, s = small)
TILE_STRIDE = {128: 64, 64: 32}  # inference: every pixel is at least a quarter of a tile side away from an inner tile edge


def per_frame(size: int) -> int:
    """Crops per frame: as many as tile the frame, so an update keeps the pixel count of the whole-frame fit."""
    if size not in SIZES.values():
        raise ValueError(f"crop side must be one of {sorted(SIZES.values())}; got {size}")
    return (FRAME // size) ** 2


def _raw_offsets(size: int) -> np.ndarray:
    """The multiples of 8 an offset is drawn from, before it is moved into the frame."""
    return np.arange(-(size - STEP), FRAME - STEP + 1, STEP)


def offsets_for(seed: int, update: int, n: int, size: int) -> np.ndarray:
    """``(n, per_frame, 2)`` (row, col) offsets of the crops of the ``n`` frames of a batch: a pure function of
    (seed, update), the same after a restart."""
    raw = _raw_offsets(size)
    rng = np.random.default_rng([CROP_STREAM, int(seed), int(update)])
    drawn = raw[rng.integers(0, len(raw), (int(n), per_frame(size), 2))]
    return np.clip(drawn, 0, FRAME - size)


def coverage(size: int) -> np.ndarray:
    """``(256,)`` probability that a crop covers a given row (the same for columns), for the draw of :func:`offsets_for`."""
    offsets = np.clip(_raw_offsets(size), 0, FRAME - size)
    p = np.arange(FRAME)
    return ((offsets[:, None] <= p) & (p < offsets[:, None] + size)).mean(0)


def apply(batch: dict, offsets, size: int) -> dict:
    """Replace every frame of an unpacked batch by its crops. ``offsets`` is ``(B, k, 2)``; the result has ``B k``
    entries in frame order (all crops of the first frame, then of the second, ...), ``frame`` repeated accordingly."""
    offsets = np.asarray(offsets)
    n, k = offsets.shape[:2]
    if n != len(batch["img"]) or offsets.shape[2:] != (2,):
        raise ValueError(f"offsets of shape {offsets.shape} for {len(batch['img'])} frames")
    if (offsets % STEP).any() or offsets.min() < 0 or offsets.max() > FRAME - size or size % STEP:
        raise ValueError(f"offsets must be multiples of {STEP} between 0 and {FRAME - size}")

    def cut(x, scale):
        s = size // scale
        return torch.stack([x[i, ..., r // scale:r // scale + s, c // scale:c // scale + s]
                            for i in range(n) for r, c in offsets[i].tolist()])
    frames = torch.as_tensor(np.asarray(batch["frame"])).repeat_interleave(k)
    return {"img": cut(batch["img"], 1), "heatmaps": [cut(h, 2**lv) for lv, h in enumerate(batch["heatmaps"])],
            "flow": cut(batch["flow"], 1), "valid": cut(batch["valid"], 1), "frame": frames}


def tiles(size: int, stride: int) -> list[tuple[int, int, int, int, int, int]]:
    """Tiles that cover the frame: ``(row, col, own_row_from, own_row_to, own_col_from, own_col_to)``. A tile owns the
    pixels up to the midline between its centre and the centre of the next tile; edge tiles own up to the frame edge."""
    starts = list(range(0, FRAME - size + 1, stride))
    if starts[-1] + size < FRAME:
        starts.append(FRAME - size)
    centres = [v + size / 2 for v in starts]
    b = [0] + [int(round((u + v) / 2)) for u, v in zip(centres[:-1], centres[1:])] + [FRAME]
    return [(r0, c0, b[i], b[i + 1], b[j], b[j + 1]) for i, r0 in enumerate(starts) for j, c0 in enumerate(starts)]


@torch.no_grad()
def forward_tiled(net, img: torch.Tensor, dataset, frames, size: int, stride: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Finest heatmap logits ``(B, 256, 256)`` and flow ``(B, 3, 256, 256)`` assembled from tiles processed alone.
    ``size = 256`` is the ordinary whole-frame pass."""
    if size == FRAME:
        out = film_mod.forward(net, img, dataset, frames)
        return out["heatmaps"][0][:, 0].float(), out["flow"].float()
    logits = torch.zeros(len(img), FRAME, FRAME, device=img.device)
    flow = torch.zeros(len(img), 3, FRAME, FRAME, device=img.device)
    for r0, c0, lo_r, hi_r, lo_c, hi_c in tiles(size, TILE_STRIDE[size] if stride is None else stride):
        out = film_mod.forward(net, img[:, :, r0:r0 + size, c0:c0 + size], dataset, frames)
        logits[:, lo_r:hi_r, lo_c:hi_c] = out["heatmaps"][0][:, 0].float()[:, lo_r - r0:hi_r - r0, lo_c - c0:hi_c - c0]
        flow[:, :, lo_r:hi_r, lo_c:hi_c] = out["flow"].float()[:, :, lo_r - r0:hi_r - r0, lo_c - c0:hi_c - c0]
    return logits, flow


def info(size: int) -> dict:
    cover = coverage(size)
    return {"crop_px": int(size), "crops_per_frame": per_frame(size), "offset_step_px": STEP, "stream": [CROP_STREAM, "seed", "update"],
            "offsets": f"per axis uniform over the multiples of {STEP} from {-(size - STEP)} to {FRAME - STEP}, then moved into the frame",
            "pixel_coverage_min_over_max": float(cover.min() / cover.max()), "applied_to": ["img", "heatmaps", "flow", "valid"],
            "validation": "whole frames, not cropped", "inference_tile_stride_px": TILE_STRIDE[size]}
