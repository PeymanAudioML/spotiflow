"""Checks of the FiLM wrapper around the Spotiflow model (CPU only)."""

import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bragg_spotiflow import film as F  # noqa: E402
from bragg_spotiflow import model as M  # noqa: E402

ANGLES = [1.0, 2.0, 4.0]


@pytest.fixture(scope="module")
def plain():
    return M.build_model("A1", 0).eval()


@pytest.fixture()
def wrapped():
    net = M.build_model("A1f", 0).eval()
    net.fit_normalization(ANGLES * 10)
    return net


def images(b=3, size=64, seed=0):
    return torch.rand(b, 1, size, size, generator=torch.Generator().manual_seed(seed)) * 2.0


def run(net, x, alpha):
    net.set_alpha(alpha)
    with torch.no_grad():
        return net(x)


def perturb_heads(net, scale=0.05, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for head in net.heads:
            head.weight.copy_(scale * torch.randn(head.weight.shape, generator=g))
            head.bias.copy_(scale * torch.randn(head.bias.shape, generator=g))


# ---------------------------------------------------------------------------------------------- construction
def test_fit_identifiers():
    assert M.film_of("A1") is None and M.film_of("C2") is None and M.film_of("A1g") is None
    assert M.film_of("A1f") == "true" and M.film_of("A1x") == "shuffled" and M.film_of("A1gf") == "true"
    assert M.flow_loss_of("A1f") == "l1" and M.flow_loss_of("A1gf") == "geodesic" and M.flow_loss_of("A1c") == "cosine"
    assert M.parse_config("A1f") == ("general", False)
    for bad in ("A1q", "A1cg", "A1fx"):
        with pytest.raises(KeyError):
            M.flow_loss_of(bad)


def test_film_off_is_the_plain_spotiflow_model(plain):
    from spotiflow.model import Spotiflow
    assert type(plain) is Spotiflow
    assert isinstance(M.build_model("A1f", 0), F.FiLMSpotiflow) and not M.build_model("A1f", 0).shuffled
    assert M.build_model("A1x", 0).shuffled


def test_conditioned_layers_and_parameter_count(wrapped):
    assert len(wrapped.channels) == 27                                     # 12 encoder, 3 middle, 12 decoder BatchNorm layers
    assert sum(wrapped.channels) == 3936
    assert wrapped.n_film_parameters == (1 * 64 + 64) + (64 * 64 + 64) + sum(65 * 2 * c for c in wrapped.channels)
    plain_parameters = sum(p.numel() for p in wrapped.net.parameters())
    assert plain_parameters == 11_826_115
    assert sum(p.numel() for p in wrapped.parameters()) == plain_parameters + wrapped.n_film_parameters
    for where, n in (("encoder", 12), ("bottleneck", 3), ("decoder", 12)):
        assert len(F.backbone_norm_layers(wrapped.net, where)) == n
    with pytest.raises(ValueError):
        F.backbone_norm_layers(wrapped.net, "head")


# ---------------------------------------------------------------------------------------------- identity and compatibility
@pytest.mark.parametrize("mode", ["eval", "train"])
def test_identity_at_initialization(plain, wrapped, mode):
    x = images()
    a, b = copy.deepcopy(plain), wrapped
    getattr(a, mode)(), getattr(b, mode)()
    with torch.no_grad():
        reference = a(x)
    out = run(b, x, [1.0, 2.0, 4.0])
    assert len(out["heatmaps"]) == len(reference["heatmaps"])
    for got, want in zip(out["heatmaps"], reference["heatmaps"]):
        assert torch.equal(got, want)
    assert torch.equal(out["flow"], reference["flow"])


def test_checkpoint_compatibility(plain, wrapped):
    assert list(wrapped.net.state_dict()) == list(plain.state_dict())
    wrapped.net.load_state_dict(plain.state_dict())                       # a plain checkpoint loads into the wrapper
    stripped = {k[4:]: v for k, v in wrapped.state_dict().items() if k.startswith("net.")}
    copy.deepcopy(plain).load_state_dict(stripped)                        # and the weights of a FiLM fit into a plain model
    extra = [k for k in wrapped.state_dict() if not k.startswith("net.")]
    assert {k.split(".")[0] for k in extra} == {"encoder", "heads", "meta_mean", "meta_std", "meta_fitted"}


def test_save_and_restore(wrapped, tmp_path):
    perturb_heads(wrapped)
    x = images()
    before = run(wrapped, x, [1.0, 2.0, 4.0])
    torch.save(wrapped.state_dict(), tmp_path / "film.pt")
    fresh = M.build_model("A1f", 0).eval()                                 # normalization not fitted: it comes from the file
    fresh.load_state_dict(torch.load(tmp_path / "film.pt"))
    after = run(fresh, x, [1.0, 2.0, 4.0])
    assert torch.equal(before["heatmaps"][0], after["heatmaps"][0]) and torch.equal(before["flow"], after["flow"])
    assert bool(fresh.meta_fitted) and float(fresh.meta_std) == float(wrapped.meta_std)


# ---------------------------------------------------------------------------------------------- metadata
def test_normalization_of_the_three_angles(wrapped):
    info = wrapped.fit_normalization(ANGLES * 100)
    assert abs(info["log_radius_mean"] - float(torch.log(torch.tensor(2.0 / F.MRAD_PER_PIXEL)))) < 1e-5
    assert abs(info["log_radius_std"] - float(torch.log(torch.tensor(2.0))) * (2 / 3) ** 0.5) < 1e-5
    assert torch.allclose(wrapped.encode(ANGLES).flatten(), torch.tensor([-1.2247449, 0.0, 1.2247449]), atol=1e-4)
    assert abs(float(F.disk_radius_px(2.0)) - 5.0794) < 1e-3


def test_missing_and_invalid_metadata(wrapped):
    x = images(b=2)
    with pytest.raises(RuntimeError, match="missing"):
        wrapped(x)                                                         # no metadata given
    run(wrapped, x, [1.0, 2.0])
    with pytest.raises(RuntimeError, match="missing"):
        wrapped(x)                                                         # the metadata of the last batch is not reused
    with pytest.raises(ValueError):
        run(wrapped, x, [1.0, 2.0, 4.0])                                   # three values for two images
    for bad in ([float("nan"), 1.0], [0.0, 1.0], [-2.0, 1.0], [float("inf"), 1.0], []):
        with pytest.raises(ValueError):
            wrapped.set_alpha(bad)
    with pytest.raises(RuntimeError, match="not fitted"):
        M.build_model("A1f", 0).set_alpha([1.0])


def test_coefficient_shapes_and_broadcasting(wrapped):
    perturb_heads(wrapped)
    coefficients = wrapped.coefficients([1.0, 2.0, 4.0, 4.0])
    assert len(coefficients) == 27
    for (gamma, beta), c in zip(coefficients, wrapped.channels):
        assert gamma.shape == beta.shape == (4, c, 1, 1)
    # equal angles give equal coefficients, different angles different ones
    assert torch.equal(coefficients[0][0][2], coefficients[0][0][3]) and not torch.equal(coefficients[0][0][0], coefficients[0][0][1])


def test_each_image_gets_its_own_metadata(wrapped):
    perturb_heads(wrapped)
    x = images(b=1).repeat(3, 1, 1, 1)                                     # the same image three times
    together = run(wrapped, x, [1.0, 2.0, 4.0])
    assert not torch.allclose(together["heatmaps"][0][0], together["heatmaps"][0][2])
    for k, alpha in enumerate([1.0, 2.0, 4.0]):                            # each row equals a single-image pass (eval mode)
        alone = run(wrapped, x[k:k + 1], [alpha])
        assert torch.allclose(together["heatmaps"][0][k], alone["heatmaps"][0][0], atol=1e-5)
        assert torch.allclose(together["flow"][k], alone["flow"][0], atol=1e-5)


def test_deterministic_inference(wrapped):
    perturb_heads(wrapped)
    x = images()
    a, b = run(wrapped, x, [4.0, 1.0, 2.0]), run(wrapped, x, [4.0, 1.0, 2.0])
    assert torch.equal(a["heatmaps"][0], b["heatmaps"][0]) and torch.equal(a["flow"], b["flow"])


def test_shuffled_control():
    frames = list(range(3000))
    a, b = F.shuffled_alpha(frames), F.shuffled_alpha(frames)
    assert a == b and set(a) == {1.0, 2.0, 4.0}
    assert all(abs(a.count(v) / 3000 - 1 / 3) < 0.05 for v in (1.0, 2.0, 4.0))

    class Data:
        cfg = {"data": {"angles_mrad": [1.0, 2.0, 4.0]}}
        alpha = [1.0, 2.0, 4.0] * 1000

    true_net, control = M.build_model("A1f", 0), M.build_model("A1x", 0)
    assert F.alpha_for(true_net, Data, frames) == Data.alpha
    shuffled = F.alpha_for(control, Data, frames)
    assert shuffled == a
    agreement = sum(x == y for x, y in zip(shuffled, Data.alpha)) / 3000
    assert abs(agreement - 1 / 3) < 0.05                                   # unrelated to the true angle


# ---------------------------------------------------------------------------------------------- training
def loss_of(net, x, alpha):
    net.set_alpha(alpha)
    out = net(x)
    return out["heatmaps"][0].square().mean() + out["flow"][:, 1:].abs().mean()


def test_gradients_reach_the_film_parameters(wrapped):
    wrapped.train()
    loss_of(wrapped, images(), [1.0, 2.0, 4.0]).backward()
    assert all(h.weight.grad is not None and torch.isfinite(h.weight.grad).all() for h in wrapped.heads)
    assert sum(float(h.weight.grad.abs().sum()) for h in wrapped.heads) > 0
    assert sum(float(h.bias.grad.abs().sum()) for h in wrapped.heads) > 0
    # with heads at zero the encoder cannot yet receive a gradient; after one step of the heads it does
    assert float(wrapped.encoder[0].weight.grad.abs().sum()) == 0.0
    optimizer = torch.optim.SGD(wrapped.heads.parameters(), lr=0.1)
    optimizer.step()
    wrapped.zero_grad()
    loss_of(wrapped, images(), [1.0, 2.0, 4.0]).backward()
    assert float(wrapped.encoder[0].weight.grad.abs().sum()) > 0


def test_frozen_backbone_training(wrapped):
    wrapped.train()
    for p in wrapped.net.parameters():
        p.requires_grad_(False)
    trainable = [p for p in wrapped.parameters() if p.requires_grad]
    assert sum(p.numel() for p in trainable) == wrapped.n_film_parameters
    before_net = copy.deepcopy(wrapped.net.state_dict())
    before_head = wrapped.heads[0].weight.detach().clone()
    optimizer = torch.optim.AdamW(trainable, lr=1e-2)
    loss_of(wrapped, images(), [1.0, 2.0, 4.0]).backward()
    optimizer.step()
    assert not torch.equal(wrapped.heads[0].weight, before_head)
    after = wrapped.net.state_dict()
    assert all(torch.equal(after[k], v) for k, v in before_net.items() if "running_" not in k and "num_batches" not in k)


def test_end_to_end_training_step_and_loss(wrapped):
    wrapped.train()
    x = images(b=2)
    wrapped.set_alpha([1.0, 4.0])
    out = wrapped(x)
    batch = {"heatmaps": [torch.rand(2, 1, 64 // 2**lv, 64 // 2**lv) for lv in range(4)],
             "flow": torch.nn.functional.normalize(torch.randn(2, 3, 64, 64), dim=1), "valid": torch.ones(2, 1, 64, 64, dtype=torch.bool)}
    terms = M.spotiflow_loss(out, batch)
    terms["loss"].backward()
    assert torch.isfinite(terms["loss"])
    assert wrapped.net._backbone.down_blocks[0][0].block[0].weight.grad is not None
    assert wrapped.heads[5].weight.grad is not None
