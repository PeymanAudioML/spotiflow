"""A8 labels (label study v2, section 8: mean of the three ``dataPots`` maps, score cutoff 5, prominence test,
unresolved class) as a separate, versioned label set beside A7.

The A8 files live in ``<runs>/labels_a8_v1`` and are made by ``launch/a8_sites.py`` and ``launch/a8_assemble.py``.
A run that uses them gets its own run folder ``<runs>/a8`` (whose ``labels`` entry links to the A8 folder) and its own
target cache ``<scratch>/a8_v1/targets``; the A7 folders are never written. There is no fallback: a run configured for
A8 stops with an explicit error when the A8 labels or cache are missing, stale or belong to another manifest or split.
"""

import copy
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import core

VERSION = "a8-v1"
FOLDER = "labels_a8_v1"
RUN = "a8"


_OFFSETS = np.array([(i, j) for i in range(-2, 4) for j in range(-2, 4)])


def ignore_mask(peaks: np.ndarray, unresolved: np.ndarray, radius: float = 2.0, size: int = 256) -> np.ndarray:
    """Pixels left out of the loss: the nearest eligible site of the pixel is an unresolved site within ``radius``
    (inclusive). A peak at the same distance wins, so the pixel stays supervised. ``peaks`` and ``unresolved`` are
    ``(n, 2)`` (row, col) sites eligible for the frame; the geometry mask is applied separately by the data loader."""
    peaks = np.asarray(peaks, np.float64).reshape(-1, 2)
    unresolved = np.asarray(unresolved, np.float64).reshape(-1, 2)
    mask = np.zeros((size, size), bool)
    if len(unresolved) == 0:
        return mask
    assert radius <= 2.0, "the pixel neighbourhood below covers radii up to 2 px"
    pix = (np.floor(unresolved)[:, None, :].astype(int) + _OFFSETS[None]).reshape(-1, 2)
    pix = np.unique(pix[(pix >= 0).all(1) & (pix <= size - 1).all(1)], axis=0)
    du = cKDTree(unresolved).query(pix)[0]
    dp = cKDTree(peaks).query(pix)[0] if len(peaks) else np.full(len(pix), np.inf)
    on = (du <= radius) & (du < dp)
    mask[pix[on, 0], pix[on, 1]] = True
    return mask


def labels_info(cfg: dict) -> dict | None:
    path = cfg["machine"]["runs"] / "labels" / "labels.json"
    return core.read_json(path) if path.exists() else None


def is_a8(cfg: dict) -> bool:
    info = labels_info(cfg)
    return bool(info) and info.get("version") == VERSION


def load_unresolved(cfg: dict) -> dict | None:
    """Unresolved sites per frame (``start``, ``row``, ``col``, ``z``, ``shoulder``) of an A8 run; None for an A7 run."""
    if not is_a8(cfg):
        if cfg.get("labels_set") == "a8":
            raise core.StopAndAsk("This run is configured for A8 labels, but its labels folder does not hold A8 labels. No fallback to A7.")
        return None
    with np.load(cfg["machine"]["runs"] / "labels" / "unresolved.npz") as data:
        return {k: data[k] for k in data.files}


def config(main_cfg: dict, check_cache: bool = True, run: str = RUN) -> dict:
    """The configuration of an A8 run: run folder ``<runs>/a8``, labels linked to ``<runs>/labels_a8_v1``, target cache
    ``<scratch>/a8_v1``, 2 px suppression in the decoder, a kept checkpoint per validated epoch. Checks the A8 data."""
    main = main_cfg["machine"]["runs"]
    source, sub = main / FOLDER, main / run
    (sub / "stages").mkdir(parents=True, exist_ok=True)
    for name, target in (("audit", main / "audit"), ("split", main / "split"), ("vendor", main / "vendor"), ("labels", source)):
        link = sub / name
        if link.is_symlink() and link.resolve() != target.resolve():
            raise core.StopAndAsk(f"{link} points to {link.resolve()}, expected {target}.")
        if not link.exists():
            link.symlink_to(target)
    cfg = copy.deepcopy(main_cfg)
    cfg["machine"]["runs"] = sub
    cfg["machine"]["scratch"] = main_cfg["machine"]["scratch"] / "a8_v1"
    cfg["decode"]["nms_radius_px"] = 2.0                 # the label study's recommendation; 3 px is decoded afterwards for comparison
    cfg["labels_set"] = "a8"
    cfg["keep_validation_checkpoints"] = True
    check(cfg, main_cfg, check_cache=check_cache)
    return cfg


def cache_marker(cfg: dict) -> Path:
    return cfg["machine"]["scratch"] / "targets" / "cache.json"


def check(cfg: dict, main_cfg: dict, check_cache: bool = True) -> dict:
    """Stop unless the A8 labels exist, are version a8-v1, were built from the current manifest and split, cover every
    eligible training and validation frame, are the files recorded in ``labels.json``, and (optionally) the target
    cache was built from exactly these labels and holds every needed shard."""
    from . import split
    folder = cfg["machine"]["runs"] / "labels"
    info = labels_info(cfg)
    if info is None or info.get("version") != VERSION:
        raise core.StopAndAsk(f"A8 labels ({VERSION}) not found in {folder.resolve()}. Run launch/a8_sites.py and launch/a8_assemble.py. No fallback to A7.")
    main = main_cfg["machine"]["runs"]
    if info["inputs"]["manifest_sha256"] != core.sha256_file(main / "split" / "manifest.parquet"):
        raise core.StopAndAsk("The A8 labels were built from another manifest (stale).")
    if info["inputs"]["split_sha256"] != core.read_json(main / "split" / "split.json")["split_sha256"]:
        raise core.StopAndAsk("The A8 labels were built for another split (stale).")
    for name, digest in info["files"].items():
        if not (folder / name).exists() or core.sha256_file(folder / name) != digest:
            raise core.StopAndAsk(f"A8 file {name} is missing or differs from the one recorded in labels.json.")
    manifest = split.load_manifest(cfg)
    need = manifest[manifest["split"].isin(["train", "val"]) & manifest["eligible"]]
    built = np.load(folder / "built.npy")
    if not built[need["frame"].to_numpy()].all() or int(built.sum()) != len(need):
        raise core.StopAndAsk("The A8 labels do not cover exactly the eligible training and validation frames.")
    if hashlib.sha256(np.flatnonzero(built).astype(np.int64).tobytes()).hexdigest() != info["frames"]["built_frame_ids_sha256"]:
        raise core.StopAndAsk("The A8 frame ids differ from the ones recorded in labels.json.")
    if check_cache:
        marker = cache_marker(cfg)
        if not marker.exists():
            raise core.StopAndAsk(f"The A8 target cache is missing ({marker}). Run launch/a8_cache.py.")
        record = core.read_json(marker)
        if record.get("labels_digest") != info["digest"]:
            raise core.StopAndAsk("The A8 target cache was built from other labels (stale). Remove it and run launch/a8_cache.py.")
        missing = [c for c in sorted(need["crystal"].unique()) if not (marker.parent / f"{c}.npy").exists()]
        if missing:
            raise core.StopAndAsk(f"The A8 target cache lacks {len(missing)} shards, e.g. {missing[0]}. Run launch/a8_cache.py.")
    return info
