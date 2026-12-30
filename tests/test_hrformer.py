"""Checks of the HRFormer backbone under the Spotiflow heads (CPU only, small frames)."""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bragg_spotiflow import film  # noqa: E402
from bragg_spotiflow import hrformer as H  # noqa: E402
from bragg_spotiflow import model as M  # noqa: E402
from bragg_spotiflow import train as T  # noqa: E402

ANGLES = [1.0, 2.0, 4.0]


def images(b=2, h=64, w=64, seed=0):
    return torch.rand(b, 1, h, w, generator=torch.Generator().manual_seed(seed)) * 2.0


@pytest.fixture(scope="module")
def plain():
    return M.build_model("C1h", 0).eval()


@pytest.fixture()
def wrapped():
    net = M.build_model("C1hf", 0).eval()
    net.fit_normalization(ANGLES * 10)
    return net


# ---------------------------------------------------------------------------------------------- identifiers
def test_fit_letter_h_selects_the_backbone_and_needs_the_random_arm():
    assert M.backbone_of("A1f") == "unet" and M.backbone_of("C1") == "unet"
    assert M.backbone_of("C1h") == "hrformer" and M.backbone_of("C1hfr") == "hrformer"
    assert M.film_of("C1hfr") == "true" and M.rotation_of("C1hfr") and not M.augment_of("C1hfr")
    for bad in ("A1h", "A1hf", "D1hfr"):
        with pytest.raises(KeyError):
            M.build_model(bad, 0)


def test_unet_models_are_untouched_by_the_new_code():
    """The U-Net arms build exactly as before: same class, five outputs, 27 FiLM sites, and the initial state of the
    FiLM fit of the conditioning study (``a8c15/fits/A1f_s0/init.json``)."""
    net = M.build_model("A1f", 0)
    assert type(net.net._backbone).__name__ == "UNetBackbone" and len(net.channels) == 27
    assert net.net._backbone.out_channels_list == [32, 32, 64, 128, 256]
    manifest = Path("/mnt/data/spotiflow_runs/split/manifest.parquet")
    if not manifest.exists():
        pytest.skip("the study's manifest is not on this machine")
    import pandas as pd
    rows = pd.read_parquet(manifest)
    rows = rows[(rows["split"] == "train") & rows["eligible"]].sort_values("frame")
    net.fit_normalization(rows["alpha_mrad"].to_numpy())                   # as run_fit does before it records the state
    assert M.state_hash(net) == "990c9e457c8f69a7cb4f00426fda750395f75c3ef8e96a4abf69b8258caf815d"


# ---------------------------------------------------------------------------------------------- shapes
@pytest.mark.parametrize("b,h,w", [(1, 64, 64), (2, 64, 88), (1, 120, 72)])
def test_four_maps_fine_to_coarse_and_a_unit_flow(plain, b, h, w):
    x = images(b, h, w)
    with torch.no_grad():
        feats = plain._backbone(x)
        out = plain(x)
    assert [tuple(f.shape) for f in feats] == [(b, c, h >> lv, w >> lv) for lv, c in enumerate(H.OUT_WIDTHS)]
    assert plain._backbone.out_channels_list == list(H.OUT_WIDTHS)
    assert [tuple(z.shape) for z in out["heatmaps"]] == [(b, 1, h >> lv, w >> lv) for lv in range(4)]
    assert tuple(out["flow"].shape) == (b, 3, h, w)
    assert torch.allclose(out["flow"].norm(dim=1), torch.ones(b, h, w), atol=1e-5)
    assert all(torch.isfinite(z).all() for z in out["heatmaps"])


def test_sides_must_be_multiples_of_eight(plain):
    with pytest.raises(ValueError):
        plain._backbone(images(1, 60, 64))


def test_flow_head_reads_the_finest_map(plain):
    seen = {}
    handle = plain._flow.register_forward_hook(lambda m, i, o: seen.update(shape=tuple(i[0].shape)))
    with torch.no_grad():
        plain(images(1, 64, 96))
    handle.remove()
    assert seen["shape"] == (1, H.OUT_WIDTHS[0], 64, 96)


def test_size_and_block_count_of_the_tiny_variant(plain):
    blocks = [m for m in plain._backbone.modules() if isinstance(m, H.TransformerBlock)]
    assert len(blocks) == 2 * (1 * 2 + 3 * 3 + 2 * 4)                      # blocks per branch x branches x modules
    assert len(plain._backbone.film_layers()) == 2 * len(blocks)
    n = sum(p.numel() for p in plain._backbone.parameters())
    assert 2_400_000 < n < 2_800_000, n
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in plain._backbone.modules())
    assert any(isinstance(m, torch.nn.BatchNorm2d) for m in M.build_model("C1", 0)._backbone.modules())


def test_initial_state_depends_on_the_seed_alone():
    a, b, c = M.build_model("C1hf", 0), M.build_model("C1hf", 0), M.build_model("C1hf", 1)
    assert M.state_hash(a) == M.state_hash(b) != M.state_hash(c)
    torch.manual_seed(123)
    assert M.state_hash(M.build_model("C1hf", 0)) == M.state_hash(a)       # not a function of the global generator


# ---------------------------------------------------------------------------------------------- pieces
def test_upsample2_equals_bilinear_interpolation():
    x = torch.rand(2, 3, 5, 7, generator=torch.Generator().manual_seed(1))
    assert torch.allclose(H.upsample2(x), F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), atol=1e-6)
    assert tuple(H.Upsample(3)(x).shape) == (2, 3, 40, 56)


def test_windows_round_trip():
    x = torch.arange(2 * 14 * 21 * 3, dtype=torch.float32).reshape(2, 14, 21, 3)
    t = H.to_windows(x)
    assert tuple(t.shape) == (2 * 2 * 3, 49, 3)
    assert torch.equal(H.from_windows(t, 2, 14, 21), x)
    assert torch.equal(t[1, :, 0].reshape(7, 7), x[0, :7, 7:14, 0])        # second window of the first row of windows


def test_padded_positions_do_not_reach_the_output(monkeypatch):
    """A frame whose sides are not multiples of 7 is padded; whatever stands in the padding, the output is the same."""
    attn = H.WindowAttention(8, 2).eval()
    torch.nn.init.normal_(attn.position_bias, std=0.5)
    x = torch.rand(2, 8, 16, 10, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        reference = attn(x)
    original = H.pad_to_window

    def noisy(t, window=H.WINDOW):
        out = original(t, window)
        h, w = t.shape[1:3]
        noise = torch.randn(out.shape, generator=torch.Generator().manual_seed(3)) * 10.0
        mask = torch.ones(out.shape[1:3], dtype=torch.bool)
        mask[:h, :w] = False
        return torch.where(mask[None, :, :, None], noise, out)
    monkeypatch.setattr(H, "pad_to_window", noisy)
    with torch.no_grad():
        assert torch.allclose(attn(x), reference, atol=1e-6)
    assert tuple(reference.shape) == tuple(x.shape) and torch.isfinite(reference).all()


def test_group_counts_divide_the_channels():
    for c in (18, 36, 72, 144, 64, 256, 288, 576, 32, 128, 512, 1024):
        g = H.groups_for(c)
        assert c % g == 0 and 1 <= g <= 32 and c // g >= 8


def test_each_output_position_looks_at_its_own_place(plain):
    """Registration of the four grids: a change of one input pixel changes each map around the cell that holds that
    pixel (rows and columns not swapped, no shift by a window). With random weights the response is spread over a
    window, so its centre is compared, with a tolerance; the overfit of the pre-fit check tests positions to a pixel."""
    x = images(1, 64, 96, seed=4)
    for row, col in ((41, 77), (20, 30)):
        y = x.clone()
        y[0, 0, row, col] += 5.0
        with torch.no_grad():
            before, after = plain._backbone(x), plain._backbone(y)
        for level, (p, q) in enumerate(zip(before, after)):
            weight = (q - p).abs().sum(1)[0] ** 2
            rows, cols = torch.meshgrid(torch.arange(float(weight.shape[0])), torch.arange(float(weight.shape[1])), indexing="ij")
            centre = (float((weight * rows).sum() / weight.sum()), float((weight * cols).sum() / weight.sum()))
            expected = ((row + 0.5) / 2 ** level - 0.5, (col + 0.5) / 2 ** level - 0.5)
            tolerance = 4.0 if level == 0 else 2.0
            assert abs(centre[0] - expected[0]) < tolerance and abs(centre[1] - expected[1]) < tolerance, (row, col, level, centre, expected)


# ---------------------------------------------------------------------------------------------- FiLM
def test_film_sites_and_identity_at_the_start(plain, wrapped):
    assert len(wrapped.channels) == 76 and wrapped.where == "all"
    assert all(isinstance(m, H.LayerNorm2d) for m in wrapped._layers)
    x = images(3, 64, 64)
    wrapped.set_alpha([1.0, 2.0, 4.0])
    with torch.no_grad():
        a, b = wrapped(x), plain(x)
    assert torch.equal(a["flow"], b["flow"]) and all(torch.equal(p, q) for p, q in zip(a["heatmaps"], b["heatmaps"]))


def test_film_needs_metadata_for_every_pass_and_follows_the_batch_order(wrapped):
    x = images(3, 64, 64)
    for head in wrapped.heads:                                             # move away from the identity
        torch.nn.init.normal_(head.weight, std=0.05)
    with pytest.raises(RuntimeError):
        wrapped(x)
    wrapped.set_alpha([1.0, 2.0, 4.0])
    with torch.no_grad():
        a = wrapped(x)
    with pytest.raises(RuntimeError):                                      # the metadata is used once
        wrapped(x)
    order = [2, 0, 1]
    wrapped.set_alpha([[1.0, 2.0, 4.0][i] for i in order])
    with torch.no_grad():
        b = wrapped(x[order])
    assert torch.allclose(b["heatmaps"][0], a["heatmaps"][0][order], atol=1e-5)
    wrapped.set_alpha([4.0, 4.0, 4.0])
    with torch.no_grad():
        c = wrapped(x)
    assert not torch.allclose(c["heatmaps"][0][0], a["heatmaps"][0][0], atol=1e-4)     # the radius changes the output
    with pytest.raises(ValueError):
        wrapped.set_alpha([1.0, 2.0])
        wrapped(x)


def test_every_parameter_receives_a_finite_gradient():
    net = M.build_model("C1hf", 0).train()
    net.fit_normalization(ANGLES * 10)
    x = images(2, 64, 64)
    opt = torch.optim.SGD(net.parameters(), lr=1e-2)
    for step in range(2):                                                  # the encoder gets a gradient once the heads moved
        net.set_alpha([1.0, 4.0])
        out = net(x)
        loss = sum(F.binary_cross_entropy_with_logits(z, torch.zeros_like(z)) for z in out["heatmaps"]) + out["flow"].abs().mean()
        opt.zero_grad()
        loss.backward()
        missing = [name for name, p in net.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
        assert not missing, missing[:5]
        if step == 0:
            assert all(float(h.weight.grad.abs().sum()) > 0 for h in net.heads)
        else:
            assert float(net.encoder[0].weight.grad.abs().sum()) > 0
        opt.step()
    dead = [name for name, p in net.named_parameters() if float(p.grad.abs().sum()) == 0.0]
    assert not dead, dead[:5]


def test_state_dict_round_trip_reproduces_the_outputs(wrapped):
    for head in wrapped.heads:
        torch.nn.init.normal_(head.weight, std=0.05)
    other = M.build_model("C1hf", 1).eval()
    other.load_state_dict(wrapped.state_dict())
    x = images(2, 64, 64)
    wrapped.set_alpha([1.0, 4.0])
    other.set_alpha([1.0, 4.0])
    with torch.no_grad():
        a, b = wrapped(x), other(x)
    assert torch.equal(a["flow"], b["flow"]) and bool(other.meta_fitted)


# ---------------------------------------------------------------------------------------------- accumulation
def test_parts_of_a_batch_keep_their_frames():
    b = {"img": torch.arange(10.0).reshape(10, 1, 1, 1), "heatmaps": [torch.arange(10.0).reshape(10, 1, 1, 1)] * 2,
         "flow": torch.zeros(10, 3, 1, 1), "valid": torch.ones(10, 1, 1, 1, dtype=torch.bool), "frame": torch.arange(100, 110)}
    assert T.split_parts(b, 1)[0] is b
    parts = T.split_parts(b, 4)
    assert [len(p["img"]) for p in parts] == [3, 3, 2, 2]
    for p in parts:
        assert torch.equal(p["frame"] - 100, p["img"].flatten().long()) and torch.equal(p["heatmaps"][1].flatten(), p["img"].flatten())
    assert sorted(int(f) for p in parts for f in p["frame"]) == list(range(100, 110))
    assert [len(p["img"]) for p in T.split_parts({k: (v[:3] if not isinstance(v, list) else [x[:3] for x in v]) for k, v in b.items()}, 8)] == [1, 1, 1]


# ---------------------------------------------------------------------------------------------- review of 30 December 2026
def test_layer_norm_works_across_the_channels_of_each_position_alone():
    norm = H.LayerNorm2d(6)
    torch.nn.init.normal_(norm.weight, 1.0, 0.2)
    torch.nn.init.normal_(norm.bias, 0.0, 0.2)
    x = torch.randn(2, 6, 5, 7, generator=torch.Generator().manual_seed(5))
    reference = torch.nn.LayerNorm(6)
    reference.load_state_dict({"weight": norm.weight.data, "bias": norm.bias.data})
    with torch.no_grad():
        y = norm(x)
        assert torch.allclose(y, reference(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2), atol=1e-6)
        changed = x.clone()
        changed[1, 0, 2, 3] += 4.0                                        # one channel at one position of one frame
        z = norm(changed)
    same = torch.ones(2, 5, 7, dtype=torch.bool)
    same[1, 2, 3] = False
    assert torch.equal(z.permute(0, 2, 3, 1)[same], y.permute(0, 2, 3, 1)[same]) and not torch.allclose(z[1, :, 2, 3], y[1, :, 2, 3])


def test_feed_forward_part_follows_the_reference_order(plain):
    block = next(m for m in plain._backbone.modules() if isinstance(m, H.TransformerBlock))
    kinds = [type(m).__name__ for m in block.mlp]
    assert kinds == ["Conv2d", "GroupNorm", "GELU"] * 3
    assert block.mlp[3].groups == block.mlp[3].in_channels == 4 * block.norm1.num_features      # depthwise, four times the width


def test_outputs_are_normalized_and_rectified(plain):
    with torch.no_grad():
        feats = plain._backbone(images(2, 64, 64))
    assert all(float(f.min()) >= 0.0 for f in feats)
    assert all([type(m).__name__ for m in p] == ["Conv2d", "GroupNorm", "ReLU"] for p in plain._backbone.project)
    assert all(0.1 < float(f.std()) < 3.0 for f in feats)


@pytest.mark.parametrize("steps,peak", [(1, 0.75), (2, 0.75), (3, 0.75)])
def test_repeated_upsampling_keeps_position_and_sum(steps, peak):
    """Two or three 2 x steps are smoother than one 4 x or 8 x interpolation (peak 0.75 against 0.875 and 0.9375),
    but an impulse stays at its place and keeps its sum."""
    x = torch.zeros(1, 1, 9, 11)
    x[0, 0, 3, 6] = 1.0
    y = H.Upsample(steps)(x)[0, 0]
    k = 2 ** steps
    rows, cols = torch.meshgrid(torch.arange(float(9 * k)), torch.arange(float(11 * k)), indexing="ij")
    assert abs(float((y * rows).sum() / y.sum()) - ((3 + 0.5) * k - 0.5)) < 1e-4
    assert abs(float((y * cols).sum() / y.sum()) - ((6 + 0.5) * k - 0.5)) < 1e-4
    assert abs(float(y.sum()) - k * k) < 1e-4 and abs(float(y.max()) - peak ** 2) < 1e-6
    direct = F.interpolate(x, scale_factor=k, mode="bilinear", align_corners=False)[0, 0]
    assert abs(float((direct * cols).sum() / direct.sum()) - float((y * cols).sum() / y.sum())) < 1e-4


@pytest.mark.parametrize("config_id", ["C1hf", "C1f", "A1f"])
def test_building_a_model_leaves_the_global_generator_alone(config_id):
    torch.manual_seed(77)
    expected = torch.rand(5)
    torch.manual_seed(77)
    M.build_model(config_id, 0)
    assert torch.equal(torch.rand(5), expected)


def test_radius_must_be_finite_and_positive(wrapped):
    for bad in ([1.0, float("nan")], [0.0, 2.0], [-1.0, 2.0], [float("inf"), 1.0], []):
        with pytest.raises(ValueError):
            wrapped.set_alpha(bad)


def test_weight_of_the_finest_level_switches_at_the_threshold():
    """The package's rule, kept in every arm: weight 1 + 10 where the target or the RAW LOGIT is at least 0.01."""
    target = torch.zeros(1, 1, 8, 8)
    valid = torch.ones(1, 1, 8, 8, dtype=torch.bool)
    batch = {"heatmaps": [target, torch.zeros(1, 1, 4, 4)], "flow": torch.zeros(1, 3, 8, 8), "valid": valid}

    def lv0(logit):
        out = {"heatmaps": [torch.full((1, 1, 8, 8), logit), torch.zeros(1, 1, 4, 4)], "flow": torch.zeros(1, 3, 8, 8)}
        return float(M.spotiflow_loss(out, batch, pos_weight=10.0, positive_threshold=0.01)["heatmap_lv0"])
    below, at = lv0(0.0099), lv0(0.01)
    plain_bce = lambda z: float(F.binary_cross_entropy_with_logits(torch.tensor(z), torch.tensor(0.0)))      # noqa: E731
    assert abs(below - plain_bce(0.0099)) < 1e-6 and abs(at - 11.0 * plain_bce(0.01)) < 1e-5


def test_parts_add_up_to_the_loss_and_the_gradient_of_the_whole_step():
    """A step passed in parts gives the loss and the gradients of the whole step, also when the frames have different
    supervised areas and the last batch of an epoch is short (10 frames in 8 parts)."""
    g = torch.Generator().manual_seed(6)
    n, size = 10, 32
    valid = torch.rand(n, 1, size, size, generator=g) > torch.linspace(0.1, 0.9, n).reshape(n, 1, 1, 1)      # very unequal masks
    batch = {"img": torch.zeros(n, 1, size, size), "heatmaps": [(torch.rand(n, 1, size >> lv, size >> lv, generator=g) > 0.9).float() for lv in range(4)],
             "flow": F.normalize(torch.randn(n, 3, size, size, generator=g), dim=1), "valid": valid, "frame": torch.arange(n)}
    logits = [torch.randn(n, 1, size >> lv, size >> lv, generator=g).requires_grad_(True) for lv in range(4)]
    flow = torch.randn(n, 3, size, size, generator=g).requires_grad_(True)
    kw = {"pos_weight": 10.0, "positive_threshold": 0.01}
    whole = M.spotiflow_loss({"heatmaps": logits, "flow": F.normalize(flow, dim=1)}, batch, **kw)
    whole["loss"].backward()
    reference = [z.grad.clone() for z in logits] + [flow.grad.clone()]
    for z in logits + [flow]:
        z.grad = None
    total, by_term = 0.0, {}
    parts = T.split_parts(batch, 8)
    assert [len(p["img"]) for p in parts] == [2, 2, 1, 1, 1, 1, 1, 1]
    for i, part in enumerate(parts):
        out = {"heatmaps": [z[i::8] for z in logits], "flow": F.normalize(flow, dim=1)[i::8]}
        terms = T.part_terms(M.spotiflow_loss(out, part, **kw), part, batch)
        terms["loss"].backward()
        total += float(terms["loss"])
        for key, value in terms.items():
            by_term[key] = by_term.get(key, 0.0) + float(value)
    assert abs(total - float(whole["loss"])) < 1e-5 * float(whole["loss"])
    for key in ("heatmap_lv0", "heatmap_lv1", "heatmap_lv2", "heatmap_lv3", "flow"):
        assert abs(by_term[key] - float(whole[key])) < 1e-5 * max(float(whole[key]), 1e-3), key
    for got, want in zip([z.grad for z in logits] + [flow.grad], reference):
        assert torch.allclose(got, want, atol=1e-7, rtol=1e-4)
    naive = sum(float(M.spotiflow_loss({"heatmaps": [z[i::8] for z in logits], "flow": F.normalize(flow, dim=1)[i::8]}, p, **kw)["loss"]) * len(p["img"]) / n for i, p in enumerate(parts))
    assert abs(naive - float(whole["loss"])) > 1e-3 * float(whole["loss"])           # the frame-weighted mean of part means is not the same
