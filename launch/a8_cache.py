#!/usr/bin/env python
"""A8 target cache: model inputs and Spotiflow targets (heatmaps at four levels, flow) from the A8 peaks.

    python launch/a8_cache.py

Same record layout and target functions as the A7 cache (``bragg_spotiflow.cache``), written to ``<scratch>/a8_v1/targets``
for the crystals with eligible training or validation frames only; no file of a test crystal is read. The marker
``cache.json`` records the digest of the labels the cache was built from; a run refuses a cache with another digest.
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bragg_spotiflow import a8, cache, core, labels, split  # noqa: E402

main_cfg = core.load_config("ec2")
cfg = a8.config(main_cfg, check_cache=False)
info = a8.labels_info(cfg)
manifest = split.load_manifest(cfg)
centres, _ = labels.load(cfg)
out = cache.shard_dir(cfg)
out.mkdir(parents=True, exist_ok=True)
marker = a8.cache_marker(cfg)
if marker.exists() and core.read_json(marker).get("labels_digest") != info["digest"]:
    raise SystemExit(f"{out} holds a cache built from other labels; remove it first (it is rebuildable).")
if not marker.exists() and any(out.glob("*.npy")):
    raise SystemExit(f"{out} holds shards without a marker; remove them first.")
for stale in out.glob(".*.tmp*"):
    stale.unlink()
need = manifest[manifest["split"].isin(["train", "val"]) & manifest["eligible"]]["crystal"].unique()
jobs = []
for crystal, group in manifest[manifest["crystal"].isin(need)].groupby("crystal", sort=True):
    path = out / f"{crystal}.npy"
    if path.exists():
        continue
    frames = group["frame"].to_numpy()
    lo, hi = centres["start"][frames[0]], centres["start"][frames[-1] + 1]
    start = [(int(centres["start"][f] - lo), int(centres["start"][f + 1] - lo)) for f in frames]
    jobs.append((crystal, list(zip(frames.tolist(), group["relpath"], group["depth_index"].tolist())), str(path), str(cfg["machine"]["data_root"]), start,
                 centres["row"][lo:hi], centres["col"][lo:hi], cfg["data"]["log_window"], float(cfg["targets"]["sigma"])))
core.write_json(marker, {"labels_version": info["version"], "labels_digest": info["digest"], "sigma": float(cfg["targets"]["sigma"]), "crystals": int(len(need)),
                         "log_window": cfg["data"]["log_window"], "state": "building", "time": core.utc_now(), "commit": core.git_commit()})
t0, done = time.time(), 0
print(f"{len(jobs)} shards to build, {len(need) - len(jobs)} present", flush=True)
with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
    for _ in pool.imap_unordered(cache._build_shard, jobs, chunksize=1):
        done += 1
        if done % 20 == 0 or done == len(jobs):
            print(f"[{time.time() - t0:5.0f} s] {done} / {len(jobs)} shards", flush=True)
record = core.read_json(marker) | {"state": "complete", "shards": len(list(out.glob("*.npy"))), "seconds": round(time.time() - t0), "time": core.utc_now()}
core.write_json(marker, record)
a8.check(cfg, main_cfg)
print("cache complete:", record)
