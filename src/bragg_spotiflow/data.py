"""Batches for training and inference: cached records, supervision masks and the deterministic batch order."""

import numpy as np
import torch

from . import cache as cache_mod
from . import labels, split

ORDER_STREAM = 20261221      # sampling stream; the initialization stream is separate (model.build_model)


class FrameDataset(torch.utils.data.Dataset):
    """``frame -> {"rec": float16 record, "valid": uint8 mask, "frame": int}`` from the target cache.

    The memory maps are opened lazily, so the dataset can be sent to worker processes.
    """

    def __init__(self, cfg: dict, manifest=None):
        self.cfg = cfg
        self.manifest = split.load_manifest(cfg) if manifest is None else manifest
        self.alpha = self.manifest["alpha_mrad"].to_numpy()
        self.geometry = {float(a): cache_mod.geometry_mask(float(a)) for a in cfg["data"]["angles_mrad"]}
        self._cache = self._ignore = None

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, frame: int) -> dict:
        if self._cache is None:
            self._cache = cache_mod.Cache(self.cfg, self.manifest)
            self._ignore = np.load(self.cfg["machine"]["runs"] / "labels" / "ignore.npy", mmap_mode="r")
        frame = int(frame)
        bits = np.asarray(self._ignore[frame])
        valid = self.geometry[float(self.alpha[frame])] & ~np.unpackbits(bits).reshape(256, 256).astype(bool)
        return {"rec": torch.from_numpy(self._cache.record(frame)), "valid": torch.from_numpy(valid.astype(np.uint8)),
                "frame": frame}


def unpack(batch: dict, device) -> dict:
    """Move a collated batch to the device and split the records into float32 tensors."""
    rec = batch["rec"].to(device, non_blocking=True)

    def part(name):
        where, shape = cache_mod.SLICES[name]
        return rec[:, where].reshape(len(rec), *shape).float()
    return {"img": part("img")[:, None], "heatmaps": [part(f"hm{lv}")[:, None] for lv in range(cache_mod.LEVELS)],
            "flow": part("flow"), "valid": batch["valid"].to(device, non_blocking=True).bool()[:, None],
            "frame": batch["frame"]}


def frames_of(manifest, split_name: str) -> np.ndarray:
    """Eligible frame ids of a split, ascending."""
    rows = manifest[(manifest["split"] == split_name) & manifest["eligible"]]
    return np.sort(rows["frame"].to_numpy())


def epoch_batches(train_frames: np.ndarray, seed: int, epoch: int, batch: int) -> list[np.ndarray]:
    """The batches of one epoch: a pure function of (seed, epoch), shared by every configuration of a seed."""
    rng = np.random.default_rng([ORDER_STREAM, int(seed), int(epoch)])
    order = np.asarray(train_frames)[rng.permutation(len(train_frames))]
    return [order[i:i + batch] for i in range(0, len(order), batch)]


def loader(dataset: FrameDataset, batches, workers: int) -> torch.utils.data.DataLoader:
    return torch.utils.data.DataLoader(dataset, batch_sampler=[list(map(int, b)) for b in batches],
                                       num_workers=workers, pin_memory=True, prefetch_factor=4 if workers else None)


def geometry_tensor(cfg: dict, alphas, device) -> torch.Tensor:
    """``(B, H, W)`` Boolean eligibility masks for the given angles (acquisition geometry only)."""
    masks = {float(a): torch.from_numpy(cache_mod.geometry_mask(float(a))) for a in cfg["data"]["angles_mrad"]}
    return torch.stack([masks[float(a)] for a in alphas]).to(device)


def load_references(cfg: dict):
    """A7 centres for scoring (never given to the model)."""
    return labels.load(cfg)[0]


def example_frames(manifest) -> np.ndarray:
    """Six test frames for the example figures, fixed by rule before any result exists: per convergence angle, the
    frames at 100 and 300 A of the first test crystal group (groups sorted by name)."""
    test = manifest[(manifest["split"] == "test") & manifest["eligible"]]
    first_group = sorted(test["group"].unique())[0]
    rows = test[(test["group"] == first_group) & test["thickness_A"].isin([100, 300])]
    rows = rows.sort_values(["crystal", "alpha_mrad", "thickness_A"]).groupby(["alpha_mrad", "thickness_A"]).head(1)
    return rows.sort_values(["alpha_mrad", "thickness_A"])["frame"].to_numpy()
