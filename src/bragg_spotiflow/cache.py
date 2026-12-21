"""Stage ``cache``: model inputs and Spotiflow targets of every frame, as memory-mapped float16 shards.

There is no augmentation in this study, so the targets of a frame never change. One shard per crystal,
``<scratch>/targets/<crystal>.npy``, holds a ``(75, RECORD)`` float16 array in manifest order (angles 1, 2, 4 mrad,
depths 0..24). A record is the concatenation of

- ``img``: the fixed log window of ``dataMeas`` (256 x 256), values in [0, 1];
- ``hm0..hm3``: Spotiflow's heatmap targets at 256, 128, 64 and 32 px (``points_to_prob`` with sigma 1 and mode
  "max", then ``multiscale_decimate``), exactly the calls of ``spotiflow.data.SpotsDataset.__getitem__``;
- ``flow``: the stereographic flow target (3 x 256 x 256, ``points_to_flow``).

The supervision mask is not stored: it is rebuilt from the frame's angle and A7 ignore bits (:func:`valid_mask`).
The cache lives on instance storage and is rebuildable; a missing shard is rebuilt at the next run.
"""

import os
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from . import core, labels, split
from .audit import DQ, WAVELENGTH_A, log_window

SIZE = 256
LEVELS = 4
SLICES, _offset = {}, 0
for _name, _shape in (("img", (SIZE, SIZE)), ("hm0", (SIZE, SIZE)), ("hm1", (128, 128)), ("hm2", (64, 64)),
                      ("hm3", (32, 32)), ("flow", (3, SIZE, SIZE))):
    SLICES[_name] = (slice(_offset, _offset + int(np.prod(_shape))), _shape)
    _offset += int(np.prod(_shape))
RECORD = _offset
_YY, _XX = np.mgrid[:SIZE, :SIZE]
_RADIUS = np.hypot(_YY - 128, _XX - 128)
_EDGE = np.minimum.reduce([_YY, _XX, SIZE - 1 - _YY, SIZE - 1 - _XX])


def beam_radius_px(alpha_mrad: float) -> float:
    """A7's direct-beam exclusion radius ``1 + alpha 1e-3 / (lambda dq)``."""
    return float(alpha_mrad * 1e-3 / WAVELENGTH_A / DQ + 1.0)


def geometry_mask(alpha_mrad: float) -> np.ndarray:
    """Pixels that can be the nearest pixel of a centre A7 accepts. It depends only on acquisition geometry, so it is
    also the eligibility mask at inference.

    A7 accepts a refined centre farther than the beam radius ``r`` from (128, 128) and at least 2 px from every edge.
    The nearest pixel of such a centre is at least 2 px from the edge, and its own distance from (128, 128) exceeds
    ``r - sqrt(0.5)`` (rounding moves a point by at most half a pixel diagonal). Using ``> r`` on pixel centres would
    leave about 1 in 12,000 accepted centres on an unsupervised pixel.
    """
    return (_RADIUS > beam_radius_px(alpha_mrad) - np.sqrt(0.5)) & (_EDGE >= 2)


def valid_mask(alpha_mrad: float, ignore_bits: np.ndarray) -> np.ndarray:
    """Finest-level supervision mask: :func:`geometry_mask` minus the A7 ignore pixels (rejected candidates)."""
    return geometry_mask(alpha_mrad) & ~np.unpackbits(ignore_bits).reshape(SIZE, SIZE).astype(bool)


def build_targets(points: np.ndarray, sigma: float) -> dict:
    """Heatmaps at four levels and the flow for ``(n, 2)`` float32 (row, col) centres, with Spotiflow's own functions."""
    from spotiflow import utils
    points = np.asarray(points, np.float32).reshape(-1, 2)
    hm0 = utils.points_to_prob(points, (SIZE, SIZE), mode="max", sigma=sigma)[None]
    out = {f"hm{lv}": utils.multiscale_decimate(hm0, (2**lv, 2**lv))[0] for lv in range(LEVELS)}
    out["flow"] = utils.points_to_flow(points, (SIZE, SIZE), sigma=sigma).transpose(2, 0, 1)
    return out


def _build_shard(args) -> str:
    crystal, rows, out_path, root, start, row, col, window, sigma = args
    if Path(out_path).exists():
        return "skip"
    records = np.zeros((len(rows), RECORD), np.float16)
    planes = {}
    for k, (frame, relpath, depth) in enumerate(rows):
        if relpath not in planes:
            with h5py.File(Path(root) / relpath, "r") as h:
                planes[relpath] = h["dataMeas"][...]
        a, b = start[k]
        targets = build_targets(np.column_stack([row[a:b], col[a:b]]), sigma)
        targets["img"] = log_window(planes[relpath][:, :, depth], window["offset"], window["ceiling"])
        for name, (where, _shape) in SLICES.items():
            records[k, where] = targets[name].ravel()
    tmp = Path(out_path).with_name(f".{Path(out_path).name}.tmp{os.getpid()}")
    with open(tmp, "wb") as handle:
        np.save(handle, records)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, out_path)
    return "done"


def shard_dir(cfg: dict) -> Path:
    return cfg["machine"]["scratch"] / "targets"


def build(cfg: dict, status=None) -> int:
    """Build every missing shard; returns the number built."""
    m = cfg["machine"]
    manifest = split.load_manifest(cfg)
    centres, _ = labels.load(cfg)
    out = shard_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob(".*.tmp*"):
        stale.unlink()
    jobs = []
    for crystal, group in manifest.groupby("crystal", sort=True):
        path = out / f"{crystal}.npy"
        if path.exists():
            continue
        frames = group["frame"].to_numpy()
        lo, hi = centres["start"][frames[0]], centres["start"][frames[-1] + 1]
        start = [(int(centres["start"][f] - lo), int(centres["start"][f + 1] - lo)) for f in frames]
        jobs.append((crystal, list(zip(frames.tolist(), group["relpath"], group["depth_index"].tolist())), str(path),
                     str(m["data_root"]), start, centres["row"][lo:hi], centres["col"][lo:hi],
                     cfg["data"]["log_window"], float(cfg["targets"]["sigma"])))
    core.log(f"cache: {len(jobs)} shards to build, {manifest['crystal'].nunique() - len(jobs)} present")
    done = 0
    with Pool(m["cpu_procs"]) as pool:
        for _ in pool.imap_unordered(_build_shard, jobs, chunksize=1):
            done += 1
            if done % 20 == 0:
                core.log(f"cache: {done} / {len(jobs)} shards")
                if status:
                    status.set(progress=f"target cache: {done} / {len(jobs)} shards")
    return done


class Cache:
    """Read access to the shards: ``record(frame)`` returns the float16 record of one frame (a copy)."""

    def __init__(self, cfg: dict, manifest: pd.DataFrame | None = None):
        manifest = split.load_manifest(cfg) if manifest is None else manifest
        self.dir = shard_dir(cfg)
        first = manifest.groupby("crystal")["frame"].min()
        self.crystal = manifest["crystal"].to_numpy()
        self.local = (manifest["frame"] - manifest["crystal"].map(first)).to_numpy()
        self.alpha = manifest["alpha_mrad"].to_numpy()
        self._maps = {}

    def record(self, frame: int) -> np.ndarray:
        crystal = self.crystal[frame]
        if crystal not in self._maps:
            self._maps[crystal] = np.load(self.dir / f"{crystal}.npy", mmap_mode="r")
        return np.array(self._maps[crystal][self.local[frame]])

    @staticmethod
    def part(record: np.ndarray, name: str) -> np.ndarray:
        where, shape = SLICES[name]
        return record[where].reshape(shape)


def verify(cfg: dict, n_frames: int = 60, seed: int = 0) -> dict:
    """Compare cached records of a deterministic sample of frames with Spotiflow's own dataset class.

    ``SpotsDataset`` (no normalizer, no augmenter, flow on, downsample factors 1, 2, 4, 8, sigma 1) is given the
    windowed image and the A7 centres of each sampled frame; its ``img``, ``heatmap_lv0..3`` and ``flow`` must equal the
    cached record after rounding to float16. Valid centres must also stay supervised at every level.
    """
    import torch
    from spotiflow.data import SpotsDataset
    manifest = split.load_manifest(cfg)
    centres, ignore = labels.load(cfg)
    cache = Cache(cfg, manifest)
    eligible = manifest[manifest["eligible"]]
    picks = eligible.groupby("alpha_mrad", group_keys=False).apply(
        lambda g: g.sample(n_frames // 3, random_state=seed))["frame"].sort_values().tolist()
    w = cfg["data"]["log_window"]
    images, points = [], []
    for frame in picks:
        row = manifest.iloc[frame]
        with h5py.File(cfg["machine"]["data_root"] / row["relpath"], "r") as h:
            images.append(log_window(h["dataMeas"][:, :, int(row["depth_index"])], w["offset"], w["ceiling"]))
        points.append(labels.frame_centres(centres, frame)[:, :2].astype(np.float32))
    dataset = SpotsDataset(images, points, augmenter=None, downsample_factors=[2**lv for lv in range(LEVELS)],
                           sigma=float(cfg["targets"]["sigma"]), mode="max", compute_flow=True, normalizer=None)
    worst = {name: 0.0 for name in SLICES}
    exact = {name: True for name in SLICES}
    centres_lost = 0
    # Every accepted centre of every eligible frame must sit on a supervised finest-level pixel. (A coarse pixel is
    # supervised if any of its fine pixels is, so this also covers the coarser levels; they are checked on the sample.)
    lost_fine, n_centres = 0, 0
    geometry = {float(a): geometry_mask(float(a)) for a in cfg["data"]["angles_mrad"]}
    for frame, alpha in zip(eligible["frame"].to_numpy(), eligible["alpha_mrad"].to_numpy()):
        a, b = centres["start"][frame], centres["start"][frame + 1]
        if a == b:
            continue
        r, c = np.rint(centres["row"][a:b]).astype(int), np.rint(centres["col"][a:b]).astype(int)
        bits = np.unpackbits(ignore[frame]).reshape(SIZE, SIZE).astype(bool)
        lost_fine += int((~geometry[float(alpha)][r, c] | bits[r, c]).sum())
        n_centres += int(b - a)
    for k, frame in enumerate(picks):
        item = dataset[k]
        record = cache.record(frame)
        reference = {"img": item["img"][0], "flow": item["flow"], **{f"hm{lv}": item[f"heatmap_lv{lv}"][0]
                                                                     for lv in range(LEVELS)}}
        for name in SLICES:
            ref = reference[name].numpy()
            got = Cache.part(record, name)
            worst[name] = max(worst[name], float(np.abs(got.astype(np.float32) - ref).max()))
            exact[name] &= bool(np.array_equal(got, ref.astype(np.float16)))
        valid = torch.from_numpy(valid_mask(float(manifest.iloc[frame]["alpha_mrad"]), ignore[frame]))
        pts = np.rint(points[k]).astype(int)
        for lv in range(LEVELS):
            level = torch.nn.functional.max_pool2d(valid[None, None].float(), 2**lv)[0, 0].bool().numpy()
            centres_lost += int((~level[pts[:, 0] // 2**lv, pts[:, 1] // 2**lv]).sum())
    return {"frames": len(picks), "max_abs_difference": worst, "equal_after_float16_rounding": exact,
            "valid_centres_unsupervised_at_some_level": centres_lost,
            "all_frames_centres_checked": n_centres, "all_frames_centres_on_unsupervised_pixel": lost_fine,
            "passed": bool(all(exact.values()) and centres_lost == 0 and lost_fine == 0)}


def run(cfg: dict, status=None, force: bool = False) -> None:
    m = cfg["machine"]
    out = shard_dir(cfg)
    inputs = {"centres": core.sha256_file(m["runs"] / "labels" / "centres.npz"),
              "manifest": core.sha256_file(m["runs"] / "audit" / "manifest.parquet")}
    settings = {"targets": cfg["targets"], "window": cfg["data"]["log_window"], "record": RECORD}
    manifest = split.load_manifest(cfg)
    crystals = sorted(manifest["crystal"].unique())
    marker = core.marker_path(cfg, "cache")
    stale = not core.marker_valid(cfg, "cache", inputs=inputs, settings=settings, verify_hashes=False)
    if stale and marker.exists() and out.exists():
        # Labels, manifest or settings changed: every shard is out of date.
        core.log("cache: inputs changed, removing old shards")
        for path in out.glob("*.npy"):
            path.unlink()
    if force and out.exists():
        for path in out.glob("*.npy"):
            path.unlink()
    built = build(cfg, status)
    expected_bytes = 75 * RECORD * 2 + 128
    bad = [c for c in crystals if not (out / f"{c}.npy").exists()
           or (out / f"{c}.npy").stat().st_size != expected_bytes]
    if bad:
        raise RuntimeError(f"{len(bad)} cache shards missing or of the wrong size, e.g. {bad[:3]}")
    if not stale and not built and not force:
        core.log("cache: marker valid and all shards present, skipped")
        return
    check = verify(cfg)
    core.write_json(m["runs"] / "cache" / "cache.json",
                    {"shards": len(crystals), "bytes": expected_bytes * len(crystals), "record_values": RECORD,
                     "layout": {k: list(v[1]) for k, v in SLICES.items()}, "dtype": "float16", "verify": check})
    core.log(f"cache: {len(crystals)} shards, {expected_bytes * len(crystals) / 1e9:.1f} GB; verify {check}")
    if not check["passed"]:
        raise core.StopAndAsk(f"Cached targets differ from Spotiflow's own target builder: {check}")
    core.write_marker(cfg, "cache", inputs=inputs, settings=settings, outputs=[m["runs"] / "cache" / "cache.json"],
                      extra={"shards": len(crystals), "shard_bytes": expected_bytes, "dir": str(out)})
