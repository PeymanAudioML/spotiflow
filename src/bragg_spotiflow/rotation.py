"""Training-time augmentation by a turn of arbitrary angle about the direct beam, with an optional mirror.

Unlike the flips and quarter turns of :mod:`augment`, an arbitrary turn cannot reuse the cached targets, so a sample
is built for every draw: the raw ``dataMeas`` frame is turned about pixel (128, 128) with bilinear interpolation and
then given the study's intensity window; the A8 peak and unresolved-site positions are turned by the same transform;
the heatmaps of all four levels and the flow are built from the turned positions with Spotiflow's own functions
(:func:`cache.build_targets`); the supervision mask is the geometry mask, restricted to pixels whose source lies inside
the labelled part of the original frame, minus the ignore pixels of the turned unresolved sites.

One draw per frame and epoch, a pure function of (seed, epoch, frame): a mirror with probability 1/2, then a turn. A
share ``EXACT_SHARE`` of the turns are multiples of 90 degrees, which need no interpolation, so the model keeps seeing
unblurred frames like the validation frames; the rest are uniform in [0, 360) degrees. With a turn of 0 degrees and no
mirror the sample equals the cached record and the cached mask exactly. The disk radius given to a FiLM model does not
change. Validation frames are never transformed.
"""

from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import map_coordinates

from . import a8, cache
from .audit import log_window

ROT_STREAM = 20261228
EXACT_SHARE = 0.2
CENTRE = 128.0
BORDER = 2.0                     # labels exist from 2 px inside every edge of the original frame
_GRID = np.mgrid[:cache.SIZE, :cache.SIZE].astype(np.float64) - CENTRE


def draw(seed: int, epoch: int, frame: int) -> tuple[float, bool]:
    """``(degrees, mirror)`` of one frame in one epoch."""
    rng = np.random.default_rng([ROT_STREAM, int(seed), int(epoch), int(frame)])
    mirror = bool(rng.integers(0, 2))
    exact = rng.random() < EXACT_SHARE
    quarter, angle = int(rng.integers(0, 4)), float(rng.uniform(0.0, 360.0))
    return (90.0 * quarter if exact else angle), mirror


def matrix(degrees: float, mirror: bool) -> np.ndarray:
    """2 x 2 matrix A acting on (row, col) offsets from the beam: a mirror of the columns first, then the turn."""
    k = degrees / 90.0
    if float(k).is_integer():
        c, s = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[int(k) % 4]
    else:
        t = np.radians(degrees)
        c, s = float(np.cos(t)), float(np.sin(t))
    turn = np.array([[c, -s], [s, c]])
    return turn @ np.diag([1.0, -1.0]) if mirror else turn


def transform_points(points: np.ndarray, degrees: float, mirror: bool) -> np.ndarray:
    p = np.asarray(points, np.float64).reshape(-1, 2)
    return CENTRE + (p - CENTRE) @ matrix(degrees, mirror).T


def source_coordinates(degrees: float, mirror: bool) -> tuple[np.ndarray, np.ndarray]:
    """For every output pixel, the (row, col) position in the original frame it is read from."""
    inverse = np.linalg.inv(matrix(degrees, mirror))
    return (CENTRE + inverse[0, 0] * _GRID[0] + inverse[0, 1] * _GRID[1], CENTRE + inverse[1, 0] * _GRID[0] + inverse[1, 1] * _GRID[1])


def transform_image(img: np.ndarray, degrees: float, mirror: bool) -> np.ndarray:
    """``img`` under the transform: a feature at p lands at centre + A (p - centre). Bilinear, mirrored outside."""
    if degrees % 360.0 == 0.0 and not mirror:
        return np.asarray(img, np.float64)
    return map_coordinates(np.asarray(img, np.float64), source_coordinates(degrees, mirror), order=1, mode="mirror")


def build_sample(raw: np.ndarray, peaks: np.ndarray, sites: np.ndarray, alpha: float, degrees: float, mirror: bool,
                 window: dict, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """``(record, valid)`` of one transformed frame: the float16 record in the cache's layout and the Boolean mask."""
    moved, moved_sites = transform_points(peaks, degrees, mirror), transform_points(sites, degrees, mirror)
    targets = cache.build_targets(moved.astype(np.float32), sigma)          # the package drops positions outside the frame
    targets["img"] = log_window(np.clip(transform_image(raw, degrees, mirror), 0.0, None), window["offset"], window["ceiling"])
    record = np.zeros(cache.RECORD, np.float16)
    for name, (where, _shape) in cache.SLICES.items():
        record[where] = np.asarray(targets[name]).ravel()
    src_r, src_c = source_coordinates(degrees, mirror)
    top = cache.SIZE - 1 - BORDER
    inside = (src_r >= BORDER - 1e-9) & (src_r <= top + 1e-9) & (src_c >= BORDER - 1e-9) & (src_c <= top + 1e-9)
    valid = cache.geometry_mask(float(alpha)) & inside & ~a8.ignore_mask(moved, moved_sites)
    return record, valid


def raw_cache_paths(cfg: dict) -> tuple[Path, Path]:
    folder = cfg["machine"]["scratch"] / "raw"
    return folder / "train_raw.f32", folder / "train_frames.npy"


class RotatedFrameDataset(torch.utils.data.Dataset):
    """``frame -> {"rec", "valid", "frame"}`` like :class:`data.FrameDataset`, each frame under its draw of the epoch.

    Set ``epoch`` before the loader of an epoch is created. Raw frames come from the memory map written by
    ``launch/a8rot_rawcache.py``; labels from the A8 centres and unresolved sites.
    """

    def __init__(self, cfg: dict, manifest, centres: dict, unresolved: dict, seed: int):
        self.cfg, self.seed, self.epoch = cfg, int(seed), 0
        self.alpha = manifest["alpha_mrad"].to_numpy()
        self.centres, self.unresolved = centres, unresolved
        self.window, self.sigma = cfg["data"]["log_window"], float(cfg["targets"]["sigma"])
        self.raw_path, frames_path = raw_cache_paths(cfg)
        frames = np.load(frames_path)
        self.index = {int(f): i for i, f in enumerate(frames)}
        self._raw = None

    def __len__(self):
        return len(self.index)

    def positions(self, frame: int) -> tuple[np.ndarray, np.ndarray]:
        c, u = self.centres, self.unresolved
        a, b = c["start"][frame], c["start"][frame + 1]
        ua, ub = u["start"][frame], u["start"][frame + 1]
        return (np.column_stack([c["row"][a:b], c["col"][a:b]]).astype(np.float64),
                np.column_stack([u["row"][ua:ub], u["col"][ua:ub]]).astype(np.float64))

    def raw(self, frame: int) -> np.ndarray:
        if self._raw is None:
            self._raw = np.memmap(self.raw_path, dtype=np.float32, mode="r", shape=(len(self.index), cache.SIZE, cache.SIZE))
        return np.array(self._raw[self.index[int(frame)]])

    def sample(self, frame: int, degrees: float, mirror: bool) -> tuple[np.ndarray, np.ndarray]:
        peaks, sites = self.positions(int(frame))
        return build_sample(self.raw(frame), peaks, sites, float(self.alpha[int(frame)]), degrees, mirror, self.window, self.sigma)

    def __getitem__(self, frame: int) -> dict:
        frame = int(frame)
        record, valid = self.sample(frame, *draw(self.seed, self.epoch, frame))
        return {"rec": torch.from_numpy(record), "valid": torch.from_numpy(valid.astype(np.uint8)), "frame": frame}


def info() -> dict:
    return {"operations": "per frame and epoch: mirror with probability 1/2, then a turn about pixel (128, 128)",
            "angles": f"multiples of 90 degrees with probability {EXACT_SHARE} (no interpolation), otherwise uniform in [0, 360) degrees",
            "image": "raw dataMeas turned with bilinear interpolation (mirrored outside), then the intensity window",
            "targets": "heatmaps of all levels and flow built from the turned A8 positions; mask = geometry, source inside the labelled frame, minus ignore pixels of the turned unresolved sites",
            "stream": [ROT_STREAM, "seed", "epoch", "frame"], "validation": "not transformed"}
