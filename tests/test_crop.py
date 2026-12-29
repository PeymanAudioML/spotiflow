"""Checks of training on crops and of tiled inference (CPU only)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bragg_spotiflow import cache  # noqa: E402
from bragg_spotiflow import crop as C  # noqa: E402
from bragg_spotiflow import model as M  # noqa: E402


def full_batch(n=3, seed=0):
    """A batch of whole frames with real targets of random centres and a random supervision mask."""
    rng = np.random.default_rng(seed)
    img, heat, flow = [], [[] for _ in range(cache.LEVELS)], []
    for _ in range(n):
        t = cache.build_targets(rng.uniform(4.0, 251.0, (400, 2)).astype(np.float32), 1.0)
        img.append(torch.from_numpy(rng.random((1, 256, 256), dtype=np.float32)))
        flow.append(torch.from_numpy(np.asarray(t["flow"], np.float32)))
        for lv in range(cache.LEVELS):
            heat[lv].append(torch.from_numpy(np.asarray(t[f"hm{lv}"], np.float32))[None])
    return {"img": torch.stack(img), "heatmaps": [torch.stack(h) for h in heat], "flow": torch.stack(flow),
            "valid": torch.from_numpy(rng.random((n, 1, 256, 256)) > 0.2), "frame": torch.tensor([11, 5, 42][:n])}


def test_fit_letters():
    assert M.crop_of("A1fm") == 128 and M.crop_of("A1fs") == 64 and M.crop_of("A1f") is None and M.crop_of("A1") is None
    assert M.film_of("A1fm") == "true" and M.film_of("A1fs") == "true" and not M.augment_of("A1fm") and not M.rotation_of("A1fs")
    assert M.flow_loss_of("A1fm") == "l1" and M.parse_config("A1fs") == ("general", False)
    with pytest.raises(KeyError):
        M.crop_of("A1fms")


def test_offsets_are_aligned_inside_the_frame_and_a_pure_function_of_seed_and_update():
    for size, k in ((128, 4), (64, 16)):
        a = C.offsets_for(0, 7, 16, size)
        assert a.shape == (16, k, 2) and C.per_frame(size) == k
        assert not (a % C.STEP).any() and a.min() >= 0 and a.max() <= 256 - size
        assert np.array_equal(a, C.offsets_for(0, 7, 16, size))
        assert not np.array_equal(a, C.offsets_for(0, 8, 16, size)) and not np.array_equal(a, C.offsets_for(1, 7, 16, size))
    with pytest.raises(ValueError):
        C.per_frame(96)


def test_an_update_keeps_the_pixel_count_of_the_whole_frame_fit():
    for size in (128, 64):
        assert 16 * C.per_frame(size) * size * size == 16 * 256 * 256


def test_every_pixel_is_covered_at_least_half_as_often_as_the_most_covered_one():
    for size in (128, 64):
        cover = C.coverage(size)
        assert cover.min() / cover.max() > 0.5 and np.allclose(cover, cover[::-1])
        assert abs(cover.mean() - size / 256) < 1e-12              # the mean coverage of a crop of that size
        drawn = np.concatenate([C.offsets_for(0, u, 16, size).reshape(-1) for u in range(400)])
        seen = ((drawn[:, None] <= np.arange(256)) & (np.arange(256) < drawn[:, None] + size)).mean(0)
        assert np.abs(seen - cover).max() < 0.02                    # the draws follow the stated distribution


def test_apply_cuts_image_targets_and_mask_together_at_every_level():
    b = full_batch()
    for size in (128, 64):
        off = C.offsets_for(0, 3, len(b["img"]), size)
        out = C.apply(b, off, size)
        k = C.per_frame(size)
        assert out["img"].shape == (3 * k, 1, size, size) and out["flow"].shape == (3 * k, 3, size, size) and out["valid"].dtype == torch.bool
        assert out["frame"].tolist() == [f for f in b["frame"].tolist() for _ in range(k)]
        for i in range(3):
            for j, (r, c) in enumerate(off[i].tolist()):
                n = i * k + j
                assert torch.equal(out["img"][n], b["img"][i][:, r:r + size, c:c + size])
                assert torch.equal(out["flow"][n], b["flow"][i][:, r:r + size, c:c + size])
                assert torch.equal(out["valid"][n], b["valid"][i][:, r:r + size, c:c + size])
                for lv in range(cache.LEVELS):
                    f = 2**lv
                    assert out["heatmaps"][lv].shape[-1] == size // f
                    assert torch.equal(out["heatmaps"][lv][n], b["heatmaps"][lv][i][:, r // f:r // f + size // f, c // f:c // f + size // f])


def test_coarse_targets_and_masks_of_a_crop_are_those_of_its_own_finest_level():
    """Offsets are multiples of 8, so the levels of a crop show the same window: decimating the finest crop gives the
    coarse crops away from the crop edge (the package's decimation is a block maximum followed by a Gaussian filter
    of 4 coarse pixels reach; at the edge the crop keeps the whole-frame value), and the coarse supervision masks built
    from the cropped mask are the crops of the whole-frame coarse masks."""
    from spotiflow import utils
    b = full_batch(2, seed=1)
    for size in (128, 64):
        off = C.offsets_for(0, 5, 2, size)
        out = C.apply(b, off, size)
        masks_full = M.level_masks(b["valid"], cache.LEVELS)
        masks_crop = M.level_masks(out["valid"], cache.LEVELS)
        k = C.per_frame(size)
        for n in range(len(out["img"])):
            i, (r, c) = n // k, off[n // k, n % k].tolist()
            fine = out["heatmaps"][0][n].numpy()
            for lv in range(1, cache.LEVELS):
                f = 2**lv
                if size // f > 8:
                    own = utils.multiscale_decimate(fine, (f, f))[0][4:-4, 4:-4]
                    assert np.abs(own - out["heatmaps"][lv][n, 0].numpy()[4:-4, 4:-4]).max() < 1e-6, (size, lv)
                assert torch.equal(masks_crop[lv][n], masks_full[lv][i][:, r // f:r // f + size // f, c // f:c // f + size // f])


def test_apply_rejects_unaligned_or_outside_offsets():
    b = full_batch(1)
    for bad in ([[[4, 0]] * 4], [[[0, 136]] * 4], [[[-8, 0]] * 4]):
        with pytest.raises(ValueError):
            C.apply(b, np.array(bad), 128)
    with pytest.raises(ValueError):
        C.apply(b, C.offsets_for(0, 0, 2, 128), 128)                 # offsets of two frames for a batch of one


def test_loss_of_the_crops_that_tile_the_frame_equals_the_whole_frame_loss():
    """With the same outputs, the masked loss over the 4 (16) crops that tile a frame is the loss of the frame: no
    pixel is weighted differently by the cropping."""
    b = full_batch(2, seed=2)
    g = torch.Generator().manual_seed(0)
    out_full = {"heatmaps": [torch.randn(2, 1, 256 // 2**lv, 256 // 2**lv, generator=g) for lv in range(5)],
                "flow": torch.nn.functional.normalize(torch.randn(2, 3, 256, 256, generator=g), dim=1)}
    whole = M.spotiflow_loss(out_full, b)
    for size in (128, 64):
        grid = np.array([[(r, c) for r in range(0, 256, size) for c in range(0, 256, size)]] * 2)
        cut = C.apply({"img": b["img"], "heatmaps": out_full["heatmaps"][:4], "flow": out_full["flow"], "valid": b["valid"], "frame": b["frame"]}, grid, size)
        parts = M.spotiflow_loss({"heatmaps": cut["heatmaps"], "flow": cut["flow"]}, C.apply(b, grid, size))
        for key in ("loss", "heatmap_lv0", "heatmap_lv1", "heatmap_lv2", "heatmap_lv3", "flow"):
            assert abs(float(parts[key]) - float(whole[key])) < 1e-5 * max(1.0, abs(float(whole[key]))), (size, key)


def test_tiles_own_the_frame_once_and_keep_a_margin():
    for size, stride in ((128, 64), (64, 32), (64, 48)):
        owner = np.zeros((256, 256), int)
        for r0, c0, lo_r, hi_r, lo_c, hi_c in C.tiles(size, stride):
            assert r0 <= lo_r < hi_r <= r0 + size and c0 <= lo_c < hi_c <= c0 + size and 0 <= r0 <= 256 - size and 0 <= c0 <= 256 - size
            owner[lo_r:hi_r, lo_c:hi_c] += 1
            for lo, hi, start in ((lo_r, hi_r, r0), (lo_c, hi_c, c0)):       # distance of the owned region from inner tile edges
                if start > 0:
                    assert lo - start >= (size - stride) // 2
                if start + size < 256:
                    assert start + size - hi >= (size - stride) // 2
        assert (owner == 1).all()
    assert all((size - stride) // 2 >= size // 4 for size, stride in C.TILE_STRIDE.items())
    assert len(C.tiles(128, 64)) == 9 and len(C.tiles(64, 32)) == 49 and len(C.tiles(64, 48)) == 25


class _Local(torch.nn.Module):
    """A model whose output at a pixel depends on that pixel only."""

    def forward(self, x):
        return {"heatmaps": [3.0 * x - 1.0], "flow": torch.cat([x, 2.0 * x, -x], dim=1)}


def test_tiled_pass_of_a_local_model_equals_the_whole_frame_pass():
    img = torch.rand(2, 1, 256, 256, generator=torch.Generator().manual_seed(3))
    net = _Local()
    ref_logits, ref_flow = C.forward_tiled(net, img, None, [0, 1], 256)
    assert torch.equal(ref_logits, 3.0 * img[:, 0] - 1.0)
    for size, stride in ((128, None), (64, None), (64, 48)):
        logits, flow = C.forward_tiled(net, img, None, [0, 1], size, stride)
        assert torch.equal(logits, ref_logits) and torch.equal(flow, ref_flow)


def test_info_records_the_draw():
    for size in (128, 64):
        i = C.info(size)
        assert i["crop_px"] == size and i["crops_per_frame"] == (256 // size) ** 2 and i["stream"] == [C.CROP_STREAM, "seed", "update"]
        assert 0.5 < i["pixel_coverage_min_over_max"] < 0.54
