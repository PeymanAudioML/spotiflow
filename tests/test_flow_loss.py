"""Checks of the cosine and geodesic flow losses and regression checks of the L1 flow loss (CPU only)."""

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bragg_spotiflow import model as M  # noqa: E402


def field(vectors):
    """``(n, 3)`` vectors as a ``(n, 3, 1, 1)`` flow field."""
    return torch.tensor(vectors, dtype=torch.float32).reshape(-1, 3, 1, 1)


def random_unit(shape, seed):
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(shape, generator=g), dim=1)


def random_rotation(seed):
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=g))
    q = q * torch.sign(torch.diagonal(r))
    return q if torch.det(q) > 0 else -q


def batch_and_output(seed=0, b=3, size=32):
    """A synthetic batch and model output with the shapes of the study (four heatmap levels, unit flow)."""
    g = torch.Generator().manual_seed(seed)
    targets = [torch.rand(b, 1, size // 2**lv, size // 2**lv, generator=g) ** 6 for lv in range(4)]
    logits = [torch.randn(b, 1, size // 2**lv, size // 2**lv, generator=g) for lv in range(5)]
    valid = torch.rand(b, 1, size, size, generator=g) > 0.2
    batch = {"heatmaps": targets, "flow": random_unit((b, 3, size, size), seed + 1), "valid": valid}
    out = {"heatmaps": logits, "flow": random_unit((b, 3, size, size), seed + 2)}
    return out, batch


# ---------------------------------------------------------------------------------------------- values
@pytest.mark.parametrize("kind, same, orthogonal, opposite", [("cosine", 0.0, 1.0, 2.0), ("geodesic", 0.0, math.pi / 2, math.pi)])
def test_identical_orthogonal_opposite(kind, same, orthogonal, opposite):
    t = field([[0, 0, 1], [0, 0, 1], [0, 0, 1], [0.6, 0.8, 0.0]])
    p = field([[0, 0, 1], [1, 0, 0], [0, 0, -1], [-0.6, -0.8, 0.0]])
    got = M.flow_error(p, t, kind).flatten()
    assert got.shape == (4,)
    assert torch.allclose(got, torch.tensor([same, orthogonal, opposite, opposite]), atol=2e-6)


def test_geodesic_equals_arccos():
    p, t = random_unit((500, 3, 1, 1), 1), random_unit((500, 3, 1, 1), 2)
    reference = torch.arccos((p * t).sum(dim=1, keepdim=True).clamp(-1, 1))
    assert torch.allclose(M.flow_error(p, t, "geodesic"), reference, atol=5e-4)       # arccos itself is inexact near 0 and pi


@pytest.mark.parametrize("kind", ["cosine", "geodesic"])
def test_rotation_invariance(kind):
    p, t = random_unit((4, 3, 8, 8), 3), random_unit((4, 3, 8, 8), 4)
    for seed in range(5):
        r = random_rotation(seed)
        rotate = lambda x: torch.einsum("ij,bjhw->bihw", r, x)       # noqa: E731
        assert torch.allclose(M.flow_error(rotate(p), rotate(t), kind), M.flow_error(p, t, kind), atol=2e-5)


def test_l1_is_not_rotation_invariant():
    """The property the alternatives add: the L1 error of the same pair of vectors depends on their orientation."""
    p, t = random_unit((4, 3, 8, 8), 3), random_unit((4, 3, 8, 8), 4)
    rotate = lambda x: torch.einsum("ij,bjhw->bihw", random_rotation(0), x)       # noqa: E731
    assert not torch.allclose(M.flow_error(rotate(p), rotate(t), "l1").sum(1), M.flow_error(p, t, "l1").sum(1), atol=1e-3)


def test_target_is_renormalized_for_angular_losses_only():
    p = field([[0, 0, 1]])
    t = field([[0, 0, 1.001]])                                        # a float16-rounded target
    assert abs(float(M.flow_error(p, t, "cosine"))) < 1e-6
    assert float(M.flow_error(p, t, "geodesic")) < 2e-6
    assert torch.allclose(M.flow_error(p, t, "l1").flatten(), torch.tensor([0.0, 0.0, 0.001]), atol=1e-6)


# ---------------------------------------------------------------------------------------------- shapes, weighting, reduction
def test_shapes_for_batched_input():
    p, t = random_unit((5, 3, 16, 12), 5), random_unit((5, 3, 16, 12), 6)
    assert M.flow_error(p, t, "l1").shape == (5, 3, 16, 12)
    assert M.flow_error(p, t, "cosine").shape == (5, 1, 16, 12)
    assert M.flow_error(p, t, "geodesic").shape == (5, 1, 16, 12)
    with pytest.raises(ValueError):
        M.flow_error(p, t, "l2")


@pytest.mark.parametrize("kind", ["l1", "cosine", "geodesic"])
def test_weighting_mask_and_reduction(kind):
    """The flow term is the weighted mean over valid entries, with the level-0 weight of the heatmap loss."""
    out, batch = batch_and_output()
    terms = M.spotiflow_loss(out, batch, flow_loss=kind)
    positive = torch.max(batch["heatmaps"][0] >= 0.01, out["heatmaps"][0] >= 0.01)
    weight = 1.0 + 10.0 * positive.float()
    error = M.flow_error(out["flow"], batch["flow"], kind)
    valid = batch["valid"].float().expand_as(error)
    expected = (error * weight * valid).sum() / valid.sum()
    assert terms["flow"].ndim == 0
    assert torch.allclose(terms["flow"], expected, rtol=1e-6)
    # the heatmap terms do not depend on the flow loss
    reference = M.spotiflow_loss(out, batch)
    for lv in range(4):
        assert torch.equal(terms[f"heatmap_lv{lv}"], reference[f"heatmap_lv{lv}"])
    assert torch.allclose(terms["loss"], sum(terms[f"heatmap_lv{lv}"] for lv in range(4)) + terms["flow"])


def test_invalid_pixels_do_not_contribute():
    out, batch = batch_and_output()
    for kind in ("cosine", "geodesic"):
        a = M.spotiflow_loss(out, batch, flow_loss=kind)["flow"]
        changed = {**out, "flow": torch.where(batch["valid"], out["flow"], -out["flow"])}
        assert torch.equal(a, M.spotiflow_loss(changed, batch, flow_loss=kind)["flow"])


# ---------------------------------------------------------------------------------------------- L1 regression
def test_l1_default_is_the_original_expression():
    out, batch = batch_and_output()
    terms = M.spotiflow_loss(out, batch)
    positive = torch.max(batch["heatmaps"][0] >= 0.01, out["heatmaps"][0] >= 0.01)
    weight = 1.0 + 10.0 * positive.float()
    original = M.masked_mean(torch.abs(out["flow"].float() - batch["flow"].float()) * weight, batch["valid"])
    assert torch.equal(terms["flow"], original)
    assert torch.equal(M.spotiflow_loss(out, batch, flow_loss="l1")["loss"], terms["loss"])
    assert set(terms) == {"heatmap_lv0", "heatmap_lv1", "heatmap_lv2", "heatmap_lv3", "flow", "base", "dice", "loss"}


def test_fit_identifiers():
    assert M.flow_loss_of("A1") == "l1" and M.flow_loss_of("C2") == "l1"
    assert M.flow_loss_of("A1c") == "cosine" and M.flow_loss_of("A1g") == "geodesic"
    assert M.parse_config("A1c") == ("general", False) and M.parse_config("A1g") == ("general", False)
    assert M.parse_config("A1") == ("general", False) and M.parse_config("D2") == ("fluo_live", True)


# ---------------------------------------------------------------------------------------------- stability and gradients
@pytest.mark.parametrize("kind", ["cosine", "geodesic"])
@pytest.mark.parametrize("case", ["equal", "opposite", "nearly equal", "nearly opposite"])
def test_finite_values_and_gradients(kind, case):
    t = random_unit((64, 3, 4, 4), 7)
    g = torch.Generator().manual_seed(8)
    noise = 1e-7 * torch.randn(t.shape, generator=g)
    raw = {"equal": t.clone(), "opposite": -t.clone(), "nearly equal": t + noise, "nearly opposite": -t + noise}[case]
    raw.requires_grad_(True)
    pred = F.normalize(raw, dim=1)                                   # as in the model's forward pass
    error = M.flow_error(pred, t, kind)
    assert torch.isfinite(error).all()
    error.sum().backward()
    assert torch.isfinite(raw.grad).all()
    limit = {"equal": 5e-6, "nearly equal": 5e-6}.get(case)
    if limit is not None:
        assert float(error.abs().max()) < limit
    else:
        assert float((error - (2.0 if kind == "cosine" else math.pi)).abs().max()) < 5e-6


def test_gradients_pull_the_prediction_toward_the_target():
    t = random_unit((32, 3, 4, 4), 9)
    for kind in ("cosine", "geodesic"):
        raw = random_unit((32, 3, 4, 4), 10).requires_grad_(True)
        before = M.flow_error(F.normalize(raw, dim=1), t, kind)
        before.sum().backward()
        stepped = F.normalize(raw.detach() - 0.05 * raw.grad, dim=1)
        assert (M.flow_error(stepped, t, kind) <= before.detach() + 1e-6).all()


def test_geodesic_gradient_size():
    """Away from 0 and pi the geodesic gradient with respect to the unit prediction has length 1 along the sphere."""
    t = random_unit((200, 3, 1, 1), 11)
    p = random_unit((200, 3, 1, 1), 12).requires_grad_(True)
    M.flow_error(p, t, "geodesic").sum().backward()
    tangent = p.grad - (p.grad * p.detach()).sum(dim=1, keepdim=True) * p.detach()
    assert torch.allclose(tangent.norm(dim=1), torch.ones(200, 1, 1), atol=1e-3)


# ---------------------------------------------------------------------------------------------- common metrics
def test_flow_metrics_are_extra_terms_only():
    out, batch = batch_and_output()
    plain = M.spotiflow_loss(out, batch, flow_loss="geodesic")
    with_metrics = M.spotiflow_loss(out, batch, flow_loss="geodesic", flow_metrics=True)
    for key in plain:
        assert torch.equal(plain[key], with_metrics[key])
    assert torch.equal(with_metrics["flow_geodesic"], with_metrics["flow"])
    assert torch.equal(with_metrics["flow_l1"], M.spotiflow_loss(out, batch)["flow"])
    for key in ("flow_cosine", "flow_px", "flow_px_sq", "flow_px_rejected"):
        assert torch.isfinite(with_metrics[key])
    # random unit predictions decode to long displacements at many pixels: they are rejected, so the error stays bounded
    assert float(with_metrics["flow_px"]) <= 1.18 + 2.0 ** 0.5 and 0.0 < float(with_metrics["flow_px_rejected"]) < 1.0
    assert not with_metrics["flow_l1"].requires_grad


def test_decoded_displacement_error_in_pixels():
    """A prediction that points 0.3 px away from the target displacement gives flow_px = 0.3."""
    from spotiflow import utils
    points = torch.tensor([[10.3, 12.6]]).numpy()
    shifted = torch.tensor([[10.3, 12.9]]).numpy()
    flow = lambda pts: torch.from_numpy(utils.points_to_flow(pts, (24, 24), sigma=1.0).transpose(2, 0, 1))[None]      # noqa: E731
    heat = torch.from_numpy(utils.points_to_prob(points, (24, 24), mode="max", sigma=1.0))[None, None]
    batch = {"heatmaps": [heat, heat[..., ::2, ::2], heat[..., ::4, ::4], heat[..., ::8, ::8]], "flow": flow(points),
             "valid": torch.ones(1, 1, 24, 24, dtype=torch.bool)}
    out = {"heatmaps": [torch.zeros_like(h) for h in batch["heatmaps"]] + [torch.zeros(1, 1, 1, 1)], "flow": flow(shifted)}
    terms = M.spotiflow_loss(out, batch, flow_metrics=True)
    assert abs(float(terms["flow_px"]) - 0.3) < 1e-4
    assert abs(float(terms["flow_px_sq"]) - 0.09) < 1e-4
    assert float(terms["flow_px_rejected"]) == 0.0


def test_decoded_displacement_error_is_bounded_for_a_prediction_pointing_far_away():
    """A prediction that points to a centre 9 px away, at the pixels of a true centre, is rejected like the decoder does."""
    from spotiflow import utils
    points = torch.tensor([[10.3, 12.6]]).numpy()
    target = torch.from_numpy(utils.points_to_flow(points, (24, 24), sigma=1.0).transpose(2, 0, 1))[None]
    heat = torch.from_numpy(utils.points_to_prob(points, (24, 24), mode="max", sigma=1.0))[None, None]
    batch = {"heatmaps": [heat, heat[..., ::2, ::2], heat[..., ::4, ::4], heat[..., ::8, ::8]], "flow": target,
             "valid": torch.ones(1, 1, 24, 24, dtype=torch.bool)}
    far = torch.from_numpy(utils.points_to_flow(torch.tensor([[19.3, 12.6]]).numpy(), (24, 24), sigma=1.0).transpose(2, 0, 1))[None]
    out = {"heatmaps": [torch.zeros_like(h) for h in batch["heatmaps"]] + [torch.zeros(1, 1, 1, 1)], "flow": far}
    terms = M.spotiflow_loss(out, batch, flow_metrics=True)
    assert float(terms["flow_px_rejected"]) == 1.0
    assert 0.0 < float(terms["flow_px"]) <= 1.18                     # the error is the true displacement itself
