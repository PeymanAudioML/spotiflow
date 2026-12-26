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
    for bad in ("A1q", "A1cg", "A1fx", "A1fk"):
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


# ---------------------------------------------------------------------------------------------- independent copies
def test_deep_copies_are_independent(plain, wrapped):
    """A deep copy has its own hooks and coefficients (the defect found on 25 December 2026: the hooks of a copy read
    the coefficients of the original object)."""
    perturb_heads(wrapped)
    x = images()
    twin = copy.deepcopy(wrapped)
    reference = run(wrapped, x, ANGLES)
    same = run(twin, x, ANGLES)
    assert torch.equal(reference["flow"], same["flow"]) and all(torch.equal(a, b) for a, b in zip(reference["heatmaps"], same["heatmaps"]))
    # different metadata on the copy and on the original, interleaved: neither sees the other's coefficients
    wrapped.set_alpha([1.0, 1.0, 1.0])
    twin.set_alpha([4.0, 4.0, 4.0])
    with torch.no_grad():
        a, b = wrapped(x), twin(x)
    assert torch.equal(a["flow"], run(wrapped, x, [1.0, 1.0, 1.0])["flow"])
    assert torch.equal(b["flow"], run(twin, x, [4.0, 4.0, 4.0])["flow"])
    assert not torch.equal(a["flow"], b["flow"])
    # the copy's own heads decide its output: zeroed heads give the plain model, the original stays modulated
    with torch.no_grad():
        for head in twin.heads:
            head.weight.zero_(), head.bias.zero_()
        expected = plain(x)
    assert torch.equal(run(twin, x, ANGLES)["flow"], expected["flow"])
    assert torch.equal(run(wrapped, x, ANGLES)["flow"], reference["flow"])
    # metadata given to the original does not serve the copy
    wrapped.set_alpha(ANGLES)
    with pytest.raises(RuntimeError, match="metadata is missing"):
        twin(x)
    with torch.no_grad():
        wrapped(x)
    # a copy is trainable on its own and leaves the original's parameters alone
    twin.train()
    before = [p.detach().clone() for p in wrapped.parameters()]
    optimizer = torch.optim.SGD(twin.parameters(), lr=0.1)
    loss_of(twin, x, ANGLES).backward()
    optimizer.step()
    assert all(torch.equal(p, q) for p, q in zip(wrapped.parameters(), before))
    assert all(p.grad is None for p in wrapped.parameters())


def test_set_coefficients_and_pickle(wrapped, tmp_path):
    perturb_heads(wrapped)
    x = images()
    with torch.no_grad():
        zeros = [(torch.zeros_like(g), torch.zeros_like(b)) for g, b in wrapped.coefficients(ANGLES)]
        wrapped.set_coefficients(zeros)
        off = wrapped(x)
        with pytest.raises(RuntimeError, match="metadata is missing"):
            wrapped(x)                                           # coefficients are used once
        with pytest.raises(ValueError):
            wrapped.set_coefficients(zeros[:3])
    assert not torch.equal(off["flow"], run(wrapped, x, ANGLES)["flow"])
    torch.save(wrapped, tmp_path / "whole.pt")                    # the hook is a module-level function, so the wrapper pickles
    loaded = torch.load(tmp_path / "whole.pt", weights_only=False)
    assert torch.equal(run(loaded, x, ANGLES)["flow"], run(wrapped, x, ANGLES)["flow"])


# ---------------------------------------------------------------------------------------------- metadata modes (A8 study)
class _Frames:
    """The two things the metadata functions read from a dataset."""
    cfg = {"data": {"angles_mrad": [1.0, 2.0, 4.0]}}

    def __init__(self, n=120):
        import numpy as np
        self.alpha = np.tile([1.0, 2.0, 4.0], n // 3)


def test_metadata_modes(plain):
    import numpy as np
    assert M.film_of("A1p") == "permuted" and M.film_of("A1k") == "constant" and M.film_of("A1x") == "shuffled" and M.film_of("A1f") == "true"
    for bad in ("A1fp", "A1pk", "A1xk"):
        with pytest.raises(KeyError):
            M.film_of(bad)
    ds = _Frames()
    frames = np.arange(len(ds.alpha))
    true = ds.alpha.tolist()
    # permuted: a new pairing every training epoch, the same set of angles, the true angles in validation
    net = M.build_model("A1p", 0)
    net.fit_normalization(ds.alpha)
    net.train()
    with pytest.raises(RuntimeError, match="begin_epoch"):
        F.alpha_for(net, ds, [0, 1])
    F.begin_epoch(net, ds, frames, 0)
    first = F.alpha_for(net, ds, frames)
    assert sorted(first) == sorted(true) and first != true
    assert np.mean(np.array(first) == ds.alpha) < 0.5                       # about one third agree by chance
    F.begin_epoch(net, ds, frames, 1)
    second = F.alpha_for(net, ds, frames)
    assert sorted(second) == sorted(true) and second != first
    again = M.build_model("A1p", 0)                                          # a resumed fit draws the same permutation for the epoch
    again.fit_normalization(ds.alpha)
    again.train()
    F.begin_epoch(again, ds, frames, 1)
    assert F.alpha_for(again, ds, frames) == second
    other = M.build_model("A1p", 1)
    other.fit_normalization(ds.alpha)
    other.train()
    F.begin_epoch(other, ds, frames, 1)
    assert F.alpha_for(other, ds, frames) != second                          # the seed of the fit enters the generator
    net.eval()
    assert F.alpha_for(net, ds, frames) == true                              # validation and inference use the frame's own angle
    assert F.permuted_alpha(frames, ds.alpha, 0, 1) == dict(zip(frames.tolist(), second))
    # constant: one value for every image in both modes, standardized log radius 0
    const = M.build_model("A1k", 0)
    const.fit_normalization(ds.alpha)
    for mode in (True, False):
        const.train(mode)
        values = F.alpha_for(const, ds, frames[:7])
        assert len(set(values)) == 1 and abs(values[0] - 2.0) < 1e-5
    assert float(const.encode(values).abs().max()) < 1e-5
    perturb_heads(const)
    with torch.no_grad():
        g, b = const.coefficients(values)[3]
    assert torch.equal(g[0], g[6]) and torch.equal(b[0], b[6])
    # true mode ignores begin_epoch; every mode is the plain model at the start
    x = images(b=3)
    with torch.no_grad():
        expected = plain(x)
    for config_id in ("A1f", "A1p", "A1k"):
        fresh = M.build_model(config_id, 0)
        fresh.fit_normalization(ds.alpha)
        fresh.eval()
        F.begin_epoch(fresh, ds, frames, 0)
        with torch.no_grad():
            got = F.forward(fresh, x, ds, [0, 1, 2])
        assert torch.equal(got["flow"], expected["flow"]) and torch.equal(got["heatmaps"][0], expected["heatmaps"][0]), config_id
    # with trained heads the permuted model gives, in training mode, what the true model gives for the permuted angles
    a, b_ = M.build_model("A1p", 0), M.build_model("A1f", 0)
    for m in (a, b_):
        m.fit_normalization(ds.alpha)
        perturb_heads(m)
        m.eval()
    b_.load_state_dict(a.state_dict())
    F.begin_epoch(a, ds, frames, 0)
    a.training = True                                                        # the flag only: BatchNorm layers stay in eval mode for this comparison
    with torch.no_grad():
        permuted_out = F.forward(a, x, ds, [0, 1, 2])
    a.training = False
    b_.set_alpha(first[:3])
    with torch.no_grad():
        direct = b_(x)
    assert torch.equal(permuted_out["flow"], direct["flow"])
