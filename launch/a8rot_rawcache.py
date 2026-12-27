#!/usr/bin/env python
"""Raw ``dataMeas`` frames of the training split as one memory map, for the fit with arbitrary-angle rotation (CPU).

    python launch/a8rot_rawcache.py

Writes ``<scratch>/raw/train_raw.f32`` (n x 256 x 256 float32, in the order of ``train_frames.npy``), about 7 GB on the
instance storage (rebuildable). Checks 300 frames: the raw frame with the study's window equals the cached model input.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("TMPDIR", "/mnt/data/tmp")

import h5py  # noqa: E402
import numpy as np  # noqa: E402

from bragg_spotiflow import a8, cache, core, data, rotation, split  # noqa: E402
from bragg_spotiflow.audit import log_window  # noqa: E402

cfg = a8.config(core.load_config("ec2"), run="a8rot")
manifest = split.load_manifest(cfg)
train = data.frames_of(manifest, "train")
path, frames_path = rotation.raw_cache_paths(cfg)
path.parent.mkdir(parents=True, exist_ok=True)
if path.exists() and frames_path.exists() and np.array_equal(np.load(frames_path), train) and path.stat().st_size == len(train) * cache.SIZE * cache.SIZE * 4:
    core.log(f"raw cache present: {path}")
else:
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    out = np.memmap(tmp, dtype=np.float32, mode="w+", shape=(len(train), cache.SIZE, cache.SIZE))
    rows = manifest.set_index("frame").loc[train]
    rel, depth = rows["relpath"].to_numpy(), rows["depth_index"].to_numpy()
    files = np.unique(rel)
    for k, name in enumerate(files):
        with h5py.File(cfg["machine"]["data_root"] / name, "r") as h:
            plane = h["dataMeas"][...]
        for i in np.flatnonzero(rel == name):
            out[i] = plane[:, :, int(depth[i])]
        if (k + 1) % 200 == 0:
            core.log(f"raw cache: {k + 1} / {len(files)} files")
    out.flush()
    del out
    os.replace(tmp, path)
    np.save(frames_path, train)
    core.log(f"raw cache written: {path} ({path.stat().st_size / 1e9:.2f} GB, {len(train)} frames)")
raw = np.memmap(path, dtype=np.float32, mode="r", shape=(len(train), cache.SIZE, cache.SIZE))
store = cache.Cache(cfg, manifest)
w = cfg["data"]["log_window"]
picks = np.random.default_rng(0).choice(len(train), 300, replace=False)
worst = max(float(np.abs(cache.Cache.part(store.record(int(train[i])), "img").astype(np.float32)
                         - log_window(raw[i], w["offset"], w["ceiling"]).astype(np.float16).astype(np.float32)).max()) for i in picks)
print(f"[{'PASS' if worst == 0.0 else 'FAIL'}] raw frames with the study's window equal the cached model input (300 frames)  (largest difference {worst:.1e})")
sys.exit(0 if worst == 0.0 else 1)
