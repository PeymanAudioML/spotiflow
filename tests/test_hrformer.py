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
        top, left = H.window_padding(h)[0], H.window_padding(w)[0]
        mask[top:top + h, left:left + w] = False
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
    reference = torch.nn.LayerNorm(6, eps=norm.eps)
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


# ---------------------------------------------------------------------------------------------- HRFormer-S (31 December 2026)
RUNNING_FIT = Path("/mnt/data/spotiflow_runs/a8hrf/fits/C1hfr_s0/init.json")
MANIFEST = Path("/mnt/data/spotiflow_runs/split/manifest.parquet")


@pytest.fixture(scope="module")
def small():
    return M.build_model("C1hw", 0).eval()


@pytest.fixture(scope="module")
def launcher():
    import importlib.util
    spec = importlib.util.spec_from_file_location("a8hrfs_fits", Path(__file__).resolve().parents[1] / "launch" / "a8hrfs_fits.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fit_letter_w_selects_hrformer_s_and_needs_h():
    assert M.variant_of("A1f") is None and M.variant_of("C1f") is None
    assert M.variant_of("C1h") == "tiny" and M.variant_of("C1hf") == "tiny" and M.variant_of("C1hfr") == "tiny"
    assert M.variant_of("C1hw") == "small" and M.variant_of("C1hwf") == "small" and M.variant_of("C1hwfr") == "small"
    assert M.backbone_of("C1hwf") == "hrformer" and M.film_of("C1hwf") == "true"
    assert not M.rotation_of("C1hwf") and not M.augment_of("C1hwf") and M.crop_of("C1hwf") is None      # no rotation, no flips, whole frames
    assert M.rotation_of("C1hwfr")
    for bad in ("C1wf", "C1w", "A1wf", "A1hwf", "D1hw"):                   # "w" without "h"; HRFormer with pretrained weights
        with pytest.raises(KeyError):
            M.build_model(bad, 0)
    assert type(M.build_model("C1hwf", 0).net._backbone).__name__ == "HRFormerBackbone"
    assert M.build_model("C1hwf", 0).net._backbone.variant == "small" and M.build_model("C1hf", 0).net._backbone.variant == "tiny"


def test_fit_letter_i_selects_normalization_per_channel_and_needs_h():
    assert M.norm_of("A1f") is None and M.norm_of("C1hf") == "group" and M.norm_of("C1hwf") == "group"
    assert M.norm_of("C1hwfi") == "channel" and M.norm_of("C1hfi") == "channel" and M.variant_of("C1hwfi") == "small"
    for bad in ("C1if", "A1fi", "C1wi"):                                   # "i" without "h"
        with pytest.raises(KeyError):
            M.build_model(bad, 0)
    group, channel = M.build_model("C1hw", 0)._backbone, M.build_model("C1hwi", 0)._backbone
    assert group.norm == "group" and channel.norm == "channel"
    norms = [m for m in channel.modules() if isinstance(m, torch.nn.GroupNorm)]
    assert norms and all(m.num_groups == m.num_channels for m in norms)
    assert all(m.num_channels // m.num_groups >= 8 for m in group.modules() if isinstance(m, torch.nn.GroupNorm))
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(group) == count(channel) == 7_934_442
    assert M.state_hash(M.build_model("C1hwf", 0)) == M.state_hash(M.build_model("C1hwfi", 0))      # the same initial values
    with pytest.raises(ValueError):
        H.HRFormerBackbone("small", norm="layer")
    # what "channel" is for: after a feed-forward part every channel has the same mean, so the pre-normalization
    # over the channels removes it; with groups of 8 or more channels the means differ between channels
    x = images(1, 64, 64, seed=5)
    spread = {}
    for name, bb in (("group", group), ("channel", channel)):
        seen = {}
        handle = bb.stage2[0].branches[0][0].mlp.register_forward_hook(lambda m, i, o: seen.update(out=o))
        with torch.no_grad():
            bb(x)
        handle.remove()
        means = seen["out"].mean(dim=(0, 2, 3))
        spread[name] = float(means.std() / means.mean().abs())
    assert spread["channel"] < 0.2 * spread["group"], spread


def test_window_padding_is_on_both_sides_as_in_the_reference():
    assert [H.window_padding(n) for n in (256, 128, 64, 32, 56, 9)] == [(1, 2), (2, 3), (3, 3), (1, 2), (0, 0), (2, 3)]
    x = torch.arange(2 * 9 * 10 * 3, dtype=torch.float32).reshape(2, 9, 10, 3)
    t = H.pad_to_window(x)
    assert tuple(t.shape) == (2, 14, 14, 3) and torch.equal(t[:, 2:11, 2:12], x)
    assert float(t[:, :2].abs().sum() + t[:, 11:].abs().sum() + t[:, :, :2].abs().sum() + t[:, :, 12:].abs().sum()) == 0.0


def test_window_attention_equals_a_plain_calculation_over_the_real_positions():
    """Each real position attends to the real positions of its own 7 x 7 window, with the bias of their offset."""
    torch.manual_seed(4)
    c, heads, h, w = 6, 2, 9, 10
    attn = H.WindowAttention(c, heads).eval()
    torch.nn.init.normal_(attn.position_bias, std=0.5)
    x = torch.randn(1, c, h, w)
    with torch.no_grad():
        got = attn(x)[0].permute(1, 2, 0)                                  # (H, W, C)
        top, left = H.window_padding(h)[0], H.window_padding(w)[0]
        tokens = x[0].permute(1, 2, 0)
        q, k, v = attn.qkv(tokens).reshape(h, w, 3, heads, c // heads).unbind(2)
        want = torch.zeros(h, w, c)
        for r in range(h):
            for col in range(w):
                wr, wc = (r + top) // H.WINDOW, (col + left) // H.WINDOW
                keys = [(a, b) for a in range(h) for b in range(w) if (a + top) // H.WINDOW == wr and (b + left) // H.WINDOW == wc]
                out = []
                for head in range(heads):
                    scores = torch.stack([(q[r, col, head] * (c // heads) ** -0.5) @ k[a, b, head]
                                          + attn.position_bias[(r - a + H.WINDOW - 1) * (2 * H.WINDOW - 1) + (col - b + H.WINDOW - 1), head] for a, b in keys])
                    out.append(scores.softmax(0) @ torch.stack([v[a, b, head] for a, b in keys]))
                want[r, col] = attn.proj(torch.cat(out))
    assert torch.allclose(got, want, atol=1e-5), float((got - want).abs().max())


def test_small_follows_the_reference_layout(small, plain):
    """``cls/configs/hrt/hrt_small.yaml`` of the reference: branches of 32, 64, 128, 256 channels; 1, 4, 2 modules in
    stages 2 to 4; two blocks per branch; 1, 2, 4, 8 attention heads; 7 px windows; feed-forward ratio 4."""
    bb = small._backbone
    assert [len(stage) for stage in (bb.stage2, bb.stage3, bb.stage4)] == [1, 4, 2]
    assert [[block.norm1.num_features for block in branch][0] for branch in bb.stage4[0].branches] == [32, 64, 128, 256]
    assert all(len(branch) == H.BLOCKS == 2 for stage in (bb.stage2, bb.stage3, bb.stage4) for module in stage for branch in module.branches)
    assert [branch[0].attn.heads for branch in bb.stage4[0].branches] == [1, 2, 4, 8]
    assert [branch[0].mlp[0].out_channels for branch in bb.stage4[0].branches] == [4 * c for c in (32, 64, 128, 256)]
    blocks = [m for m in bb.modules() if isinstance(m, H.TransformerBlock)]
    assert len(blocks) == 2 * (1 * 2 + 4 * 3 + 2 * 4) == 44
    assert len(bb.film_layers()) == 88
    assert sum(p.numel() for p in bb.parameters()) == 7_934_442
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in bb.modules())
    # the heads are the ones of the tiny model: same input widths, same sizes
    assert bb.out_channels_list == plain._backbone.out_channels_list == list(H.OUT_WIDTHS)
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(small._post) == count(plain._post) == 609_280 and count(small._flow) == count(plain._flow) == 19_427


@pytest.mark.parametrize("b,h,w", [(1, 64, 64), (2, 64, 88)])
def test_small_gives_four_maps_and_a_unit_flow(small, b, h, w):
    x = images(b, h, w)
    with torch.no_grad():
        out = small(x)
    assert [tuple(z.shape) for z in out["heatmaps"]] == [(b, 1, h >> lv, w >> lv) for lv in range(4)]
    assert tuple(out["flow"].shape) == (b, 3, h, w)
    assert torch.allclose(out["flow"].norm(dim=1), torch.ones(b, h, w), atol=1e-5)
    assert all(torch.isfinite(z).all() for z in out["heatmaps"])


def test_small_film_sites_and_identity_at_the_start(small):
    net = M.build_model("C1hwf", 0).eval()
    net.fit_normalization(ANGLES * 10)
    assert len(net.channels) == 88 and sorted(set(net.channels)) == [32, 64, 128, 256]
    assert net.n_film_parameters == 1_019_328 and sum(p.numel() for p in net.parameters()) == 9_582_477
    x = images(2, 64, 64)
    net.set_alpha([1.0, 4.0])
    with torch.no_grad():
        a, c = small(x), net(x)
    assert all(torch.equal(p, q) for p, q in zip(list(a["heatmaps"]) + [a["flow"]], list(c["heatmaps"]) + [c["flow"]]))
    with pytest.raises(Exception):                                         # the metadata is used for one pass only
        net(x)


def test_small_every_parameter_receives_a_finite_gradient():
    net = M.build_model("C1hwf", 0).train()
    net.fit_normalization(ANGLES * 10)
    x = images(1, 64, 64)                                                  # one frame: the part size of the HRFormer-S fit
    opt = torch.optim.SGD(net.parameters(), lr=1e-2)
    for step in range(2):                                                  # the encoder gets a gradient once the heads moved
        net.set_alpha([4.0])                                               # not 2 mrad: its standardized log radius is 0 here, which gives the first weight no gradient
        out = net(x)
        loss = sum(F.binary_cross_entropy_with_logits(z, torch.zeros_like(z)) for z in out["heatmaps"]) + out["flow"].abs().mean()
        opt.zero_grad()
        loss.backward()
        missing = [name for name, p in net.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
        assert not missing, missing[:5]
        opt.step()
    dead = [name for name, p in net.named_parameters() if float(p.grad.abs().sum()) == 0.0]
    assert not dead, dead[:5]


def test_small_initial_state_depends_on_the_seed_and_differs_from_tiny():
    a, b, c = M.build_model("C1hwf", 0), M.build_model("C1hwf", 0), M.build_model("C1hwf", 1)
    assert M.state_hash(a) == M.state_hash(b) != M.state_hash(c)
    assert M.state_hash(a) != M.state_hash(M.build_model("C1hf", 0))
    other = M.build_model("C1hf", 0)
    with pytest.raises(RuntimeError):                                      # a tiny model does not load a small state
        other.load_state_dict(a.state_dict())


def test_checkpoints_describe_variant_and_normalization_and_refuse_the_earlier_fits():
    tiny, small_info, channel = T._hrformer_info("C1hfr"), T._hrformer_info("C1hwf"), T._hrformer_info("C1hwfi")
    assert tiny == H.info("tiny", "group") and tiny["backbone"] == "HRFormer-tiny"
    assert small_info == H.info("small", "group") and small_info["backbone"] == "HRFormer-small"
    assert small_info["branch_channels"] == [32, 64, 128, 256] and small_info["modules_stage_2_to_4"] == [1, 4, 2]
    assert channel == H.info("small", "channel") and channel["normalization"] != small_info["normalization"]
    assert len({str(tiny), str(small_info), str(channel)}) == 3            # run_fit refuses to resume one with another
    for key in ("window_padding", "relative_position_bias", "pre_normalization_eps", "flow_head_normalization"):
        assert key in tiny
    assert tiny["pre_normalization_eps"] == H.LayerNorm2d(8).eps == 1e-6
    # The fits of runs a8hrf (tiny) and a8hrfs (small) were trained with bottom-right padding and BatchNorm in the flow
    # head; their stored descriptions differ from every description of this code, so a resume is refused.
    import json
    for path, now in ((RUNNING_FIT, tiny), (Path("/mnt/data/spotiflow_runs/a8hrfs/fits/C1hwf_s0/init.json"), small_info)):
        if path.exists():
            assert json.loads(path.read_text())["backbone"] != json.loads(json.dumps(now))


def test_small_launcher_names_the_fits_and_passes_a_step_one_frame_at_a_time(launcher, tmp_path):
    from bragg_spotiflow import core
    assert launcher.RUN == "a8hrfs2" and launcher.EPOCHS == 15 and set(launcher.NAMES) == {"C1hwf", "C1hwfi", "C1f"}
    assert M.variant_of("C1hwfi") == "small" and M.norm_of("C1hwfi") == "channel" and M.norm_of("C1hwf") == "group"
    assert M.variant_of("C1hwf") == "small" and M.film_of("C1hwf") == "true" and not M.rotation_of("C1hwf")
    assert M.backbone_of("C1f") == "unet" and M.film_of("C1f") == "true" and not M.rotation_of("C1f")
    assert launcher.fits_of("C1hwf") == (("C1hwf", 0),) and launcher.fits_of("C1hwfi, C1f") == (("C1hwfi", 0), ("C1f", 0))
    for bad in ("", "C1hfr", "C1hwf,C1hwf", "C1hwf,A1f"):
        with pytest.raises(core.StopAndAsk):
            launcher.fits_of(bad)
    frozen = {"batch": 16, "updates_per_epoch": 1683, "precision": "float32"}
    budgets = launcher.budgets_of(frozen, "float32")
    assert budgets["C1hwf"]["accumulate"] == budgets["C1hwfi"]["accumulate"] == 16 and budgets["C1f"]["accumulate"] == 1
    assert budgets["C1hwf"]["epochs"] == 15 and budgets["C1hwf"]["updates_per_fit"] == 15 * 1683 and budgets["C1hwf"]["batch"] == 16
    assert launcher.budgets_of(frozen, "float16")["C1hwf"]["accumulate"] == 8
    assert budgets["C1hwf"]["val_batch"] == budgets["C1f"]["val_batch"] == launcher.VAL_BATCH == 8
    with pytest.raises(core.StopAndAsk):
        launcher.budgets_of(frozen, "float64")
    b = {"img": torch.arange(16.0).reshape(16, 1, 1, 1), "heatmaps": [torch.arange(16.0).reshape(16, 1, 1, 1)], "flow": torch.zeros(16, 3, 1, 1),
         "valid": torch.ones(16, 1, 1, 1, dtype=torch.bool), "frame": torch.arange(200, 216)}
    parts = T.split_parts(b, budgets["C1hwf"]["accumulate"])
    assert [len(p["img"]) for p in parts] == [1] * 16 and [int(p["frame"]) for p in parts] == list(range(200, 216))
    # the launcher does not start a fit before its own pre-fit check has passed with the code revision in use
    cfg = {"machine": {"runs": tmp_path}}
    assert launcher.check_path(cfg, "C1hwfi") == tmp_path / "check_C1hwfi.json"
    assert not launcher.check_passed(cfg, "C1hwf")
    core.write_json(launcher.check_path(cfg, "C1hwf"), {"checks": {"a": True, "b": False}, "commit": core.git_commit()})
    assert not launcher.check_passed(cfg, "C1hwf")
    core.write_json(launcher.check_path(cfg, "C1hwf"), {"checks": {}, "commit": core.git_commit()})
    assert not launcher.check_passed(cfg, "C1hwf")
    core.write_json(launcher.check_path(cfg, "C1hwf"), {"checks": {"a": True, "b": True}, "commit": "another revision"})
    assert not launcher.check_passed(cfg, "C1hwf")
    core.write_json(launcher.check_path(cfg, "C1hwf"), {"checks": {"a": True, "b": True}, "commit": core.git_commit()})
    assert launcher.check_passed(cfg, "C1hwf") and not launcher.check_passed(cfg, "C1hwfi")


def test_validation_passes_the_number_of_frames_of_the_budget(monkeypatch):
    """``validate`` hands its ``batch`` to ``predict``; 32, the study's value, unless the budget of the fit says otherwise."""
    class Seen(Exception):
        pass

    def fake(cfg, net, frames, dataset, device, *, batch=32, **kw):
        raise Seen(batch)
    monkeypatch.setattr(T, "predict", fake)
    for given, want in (({}, 32), ({"batch": 8}, 8)):
        with pytest.raises(Seen) as seen:
            T.validate(None, None, None, None, None, None, None, None, None, None, **given)
        assert seen.value.args[0] == want
    import inspect
    assert 'batch=int(budget.get("val_batch", 32))' in inspect.getsource(T.run_fit)


# ---------------------------------------------------------------------------------------------- corrections of 31 December 2026
def _with_batchnorm_flow_head(net):
    """A copy of a model whose flow head has the package's BatchNorm layers again (same weights and biases)."""
    import copy
    old = copy.deepcopy(net)
    flow = (old.net if hasattr(old, "net") else old)._flow
    for name, layer in list(flow.named_children()):
        if isinstance(layer, torch.nn.GroupNorm):
            bn = torch.nn.BatchNorm2d(layer.num_channels, eps=layer.eps)
            with torch.no_grad():
                bn.weight.copy_(layer.weight)
                bn.bias.copy_(layer.bias)
            setattr(flow, name, bn)
    return old


def test_flow_head_is_normalized_per_frame_and_no_batchnorm_is_left(small, plain):
    norm = torch.nn.modules.batchnorm._BatchNorm
    for net in (small, plain, M.build_model("C1hwi", 0)):                   # HRFormer-S, HRFormer-T, HRFormer-S per channel
        assert not any(isinstance(m, norm) for m in net.modules())
        layers = [m for m in net._flow if isinstance(m, torch.nn.GroupNorm)]
        assert len(layers) == 2 and all(m.num_groups == m.num_channels == 32 and m.eps == 1e-5 for m in layers)
        assert not [k for k in net.state_dict() if k.rsplit(".", 1)[-1] in ("running_mean", "running_var", "num_batches_tracked")]
    assert sum(isinstance(m, torch.nn.BatchNorm2d) for m in M.build_model("C1", 0)._flow) == 2      # the package's flow head, U-Net fits


def test_per_frame_flow_head_computes_what_batchnorm_computes_on_one_frame(small):
    """Training mode of the earlier model (BatchNorm, one frame per pass) = the new model, in training and in evaluation."""
    import copy
    new = copy.deepcopy(small)
    g = torch.Generator().manual_seed(11)
    for m in new._flow:
        if isinstance(m, torch.nn.GroupNorm):                                  # not the values of the start (1 and 0)
            with torch.no_grad():
                m.weight.copy_(torch.rand(m.num_channels, generator=g) + 0.5)
                m.bias.copy_(torch.randn(m.num_channels, generator=g) * 0.3)
    old = _with_batchnorm_flow_head(new).train()
    assert [n for n, _ in old.named_parameters()] == [n for n, _ in new.named_parameters()]
    outs = {}
    for name, net in (("old", old), ("new", new.train()), ("new_eval", copy.deepcopy(new).eval())):
        grads = []
        for seed in (3, 4):
            x = images(1, 64, 64, seed=seed)
            net.zero_grad()
            o = net(x)
            (o["flow"][:, 0].mean() + sum(z.pow(2).mean() for z in o["heatmaps"])).backward()
            grads.append((o["flow"].detach().clone(), o["heatmaps"][0].detach().clone(), torch.cat([p.grad.flatten() for p in net.parameters()])))
        outs[name] = grads
    for a, b in zip(outs["old"], outs["new"]):
        assert torch.allclose(a[0], b[0], atol=1e-5) and torch.allclose(a[1], b[1], atol=1e-5)
        assert float((a[2] - b[2]).norm() / a[2].norm()) < 1e-4
    for a, b in zip(outs["new"], outs["new_eval"]):
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
    # in evaluation mode the earlier model used running statistics instead: another function
    with torch.no_grad():
        assert not torch.allclose(old.eval()(images(1, 64, 64, seed=3))["flow"], outs["old"][0][0], atol=1e-3)
        # and a frame does not depend on its neighbours in the pass
        both = new.eval()(torch.cat([images(1, 64, 64, seed=3), images(1, 64, 64, seed=4)]))["flow"]
    # (to rounding: the unit flow of a pass of two differs by about 4e-5 from single passes on the CPU)
    assert torch.allclose(both[0], outs["new"][0][0][0], atol=5e-4) and torch.allclose(both[1], outs["new"][1][0][0], atol=5e-4)


def test_parts_carry_the_keys_of_a_whole_step():
    g = torch.Generator().manual_seed(2)
    n, size = 4, 16
    batch = {"img": torch.zeros(n, 1, size, size), "heatmaps": [(torch.rand(n, 1, size >> lv, size >> lv, generator=g) > 0.9).float() for lv in range(4)],
             "flow": F.normalize(torch.randn(n, 3, size, size, generator=g), dim=1), "valid": torch.rand(n, 1, size, size, generator=g) > 0.3, "frame": torch.arange(n)}
    out = {"heatmaps": [torch.randn(n, 1, size >> lv, size >> lv, generator=g) for lv in range(4)], "flow": F.normalize(torch.randn(n, 3, size, size, generator=g), dim=1)}
    whole = M.spotiflow_loss(out, batch, pos_weight=10.0, positive_threshold=0.01)
    summed = {}
    for i, part in enumerate(T.split_parts(batch, n)):
        terms = T.part_terms(M.spotiflow_loss({"heatmaps": [z[i::n] for z in out["heatmaps"]], "flow": out["flow"][i::n]}, part, pos_weight=10.0, positive_threshold=0.01), part, batch)
        assert set(terms) == set(whole)
        for key, value in terms.items():
            summed[key] = summed.get(key, 0.0) + float(value)
    assert summed["dice"] == 0.0 and abs(summed["base"] - summed["loss"]) < 1e-7
    for key in whole:
        assert abs(summed[key] - float(whole[key])) < 1e-5 * max(abs(float(whole[key])), 1e-3), key


def test_history_window_validations_left_and_best_text():
    assert T.restore_window({}) == ({}, 0, 0.0) and T.restore_window({"window": None}) == ({}, 0, 0.0)
    saved = {"window": {"terms": {"loss": 12.5, "flow": 4.0}, "n": 5, "seconds": 61.5}}
    terms, n, seconds = T.restore_window(saved)
    assert (terms, n, seconds) == ({"loss": 12.5, "flow": 4.0}, 5, 61.5)
    terms["loss"] = 0.0
    assert saved["window"]["terms"]["loss"] == 12.5                            # a copy
    assert T.validations_left(0, 1683, 15, 1) == 15 and T.validations_left(5049, 1683, 15, 1) == 12
    assert T.validations_left(5050, 1683, 15, 1) == 12 and T.validations_left(15 * 1683, 1683, 15, 1) == 0
    assert T.validations_left(0, 10, 5, 2) == 3                                # after epochs 2 and 4, and after the last
    assert T.best_text({"irap": -1.0, "epoch": None}) is None and T.best_text({"irap": 0.79922, "epoch": 3}) == "0.7992 (epoch 3)"


def test_launchers_return_the_stop_status(launcher, monkeypatch, capsys):
    """A stop that waits for an answer ends the launcher with status 3; an escaping exception would end it with 1 and a
    service with Restart=on-failure would start it again every minute."""
    import importlib.util
    from bragg_spotiflow import core
    assert core.STOP_EXIT == 3

    def refuse():
        raise core.StopAndAsk("the labels are missing")
    monkeypatch.setattr(launcher, "configuration", refuse)
    assert launcher.main() == 3
    assert "STOP AND ASK: the labels are missing" in capsys.readouterr().out
    spec = importlib.util.spec_from_file_location("a8hrf_fits", Path(__file__).resolve().parents[1] / "launch" / "a8hrf_fits.py")
    tiny = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tiny)
    monkeypatch.setattr(tiny, "configuration", refuse)
    assert tiny.main() == 3

    class Status:
        def __init__(self):
            self.fields, self.asked = {}, None

        def set(self, **fields):
            self.fields.update(fields)

        def question(self, text):
            self.asked = text
    status = Status()
    assert core.stop_exit(core.StopAndAsk("why"), status) == 3 and status.asked == "why" and status.fields == {"last_error": "why"}
