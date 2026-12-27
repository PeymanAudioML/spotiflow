"""Checks of the training augmentation by flips and quarter turns (CPU only)."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bragg_spotiflow import augment as A  # noqa: E402
from bragg_spotiflow import cache  # noqa: E402
from bragg_spotiflow import model as M  # noqa: E402


def points(n=300, seed=0):
    return np.random.default_rng(seed).uniform(6.0, 249.0, (n, 2)).astype(np.float32)


def targets(p):
    t = cache.build_targets(p.astype(np.float32), 1.0)
    return [torch.from_numpy(np.asarray(t[f"hm{lv}"], np.float32)) for lv in range(cache.LEVELS)], torch.from_numpy(np.asarray(t["flow"], np.float32))


def test_eight_distinct_operations_identity_first():
    x = torch.arange(36.0).reshape(6, 6)
    seen = {tuple(A.transform_map(x, op).flatten().tolist()) for op in range(len(A.OPS))}
    assert len(A.OPS) == 8 and len(seen) == 8
    assert torch.equal(A.transform_map(x, 0), x)


def test_points_follow_the_map():
    """A marked pixel lands where transform_points says."""
    for op in range(8):
        x = torch.zeros(256, 256)
        x[10, 200] = 1.0
        r, c = A.transform_points(np.array([[10.0, 200.0]]), op)[0]
        assert A.transform_map(x, op)[int(r), int(c)] == 1.0


def test_targets_of_turned_points_equal_turned_targets():
    """Heatmaps at every level and the flow: transforming the targets equals building them from the transformed points."""
    p = points()
    heat, flow = targets(p)
    for op in range(8):
        heat_ref, flow_ref = targets(A.transform_points(p, op))
        for lv, (h, ref) in enumerate(zip(heat, heat_ref)):
            assert float((A.transform_map(h, op) - ref).abs().max()) < 1e-5, (op, lv)
        diff = (A.transform_flow(flow, op) - flow_ref).abs().amax(0)
        # the flow points to the nearest centre: a pixel at equal distance from two centres may choose the other one
        assert float((diff > 1e-4).float().mean()) < 1e-3, (op, float((diff > 1e-4).float().mean()))
        near = heat_ref[0] >= 0.5                       # within 1.18 px of a centre: where the flow is decoded
        assert float(diff[near].max()) < 1e-4, (op, float(diff[near].max()))


def test_flow_keeps_unit_length_and_decodes_to_the_turned_offset():
    p = points(50, seed=1)
    _, flow = targets(p)
    for op in range(8):
        f = A.transform_flow(flow, op)
        assert float((f.norm(dim=0) - A.transform_map(flow.norm(dim=0), op)).abs().max()) < 1e-6
        q = A.transform_points(p, op)
        r, c = np.rint(q[:, 0]).astype(int), np.rint(q[:, 1]).astype(int)
        v = f[:, r, c]
        offset = (v[1:3] / (1.0 + v[0:1] + 1e-20)).T.numpy()
        assert np.abs(offset - (q - np.column_stack([r, c]))).max() < 1e-3, op


def test_apply_transforms_each_frame_by_its_own_operation():
    g = torch.Generator().manual_seed(0)
    batch = {"img": torch.rand(8, 1, 16, 16, generator=g), "heatmaps": [torch.rand(8, 1, 16 // 2**lv, 16 // 2**lv, generator=g) for lv in range(4)],
             "flow": torch.rand(8, 3, 16, 16, generator=g), "valid": torch.rand(8, 1, 16, 16, generator=g) > 0.5, "frame": list(range(8))}
    ops = np.array([0, 1, 2, 3, 4, 5, 6, 7])
    out = A.apply(batch, ops)
    assert out["frame"] == batch["frame"] and out["valid"].dtype == torch.bool
    for i, op in enumerate(ops):
        assert torch.equal(out["img"][i], A.transform_map(batch["img"][i], op))
        assert torch.equal(out["valid"][i], A.transform_map(batch["valid"][i], op))
        assert torch.equal(out["flow"][i], A.transform_flow(batch["flow"][i], op))
        for lv in range(4):
            assert torch.equal(out["heatmaps"][lv][i], A.transform_map(batch["heatmaps"][lv][i], op))
    same = A.apply(batch, np.zeros(8, int))
    assert all(torch.equal(same[k], batch[k]) for k in ("img", "flow", "valid")) and all(torch.equal(a, b) for a, b in zip(same["heatmaps"], batch["heatmaps"]))


def test_operations_are_a_pure_function_of_seed_and_update():
    a, b = A.ops_for(0, 123, 16), A.ops_for(0, 123, 16)
    assert np.array_equal(a, b) and not np.array_equal(a, A.ops_for(0, 124, 16)) and not np.array_equal(a, A.ops_for(1, 123, 16))
    counts = np.bincount(np.concatenate([A.ops_for(0, u, 16) for u in range(500)]), minlength=8)
    assert counts.min() > 800 and counts.max() < 1200                 # 8,000 draws, 1,000 expected per operation


def test_fit_identifier():
    assert M.augment_of("A1fa") and not M.augment_of("A1f") and not M.augment_of("A1")
    assert M.film_of("A1fa") == "true" and M.flow_loss_of("A1fa") == "l1" and M.film_of("A1a") is None
