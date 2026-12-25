"""FiLM conditioning of the Spotiflow U-Net on acquisition geometry (Perez et al. 2018, arXiv:1709.07871).

The Spotiflow model itself is not changed. :class:`FiLMSpotiflow` wraps it and adds

* a metadata encoder, an MLP on the standardized logarithm of the calibrated disk radius ``R = alpha / (lambda dq)``;
* one linear head per conditioned BatchNorm layer that gives a scale ``gamma`` and a shift ``beta`` per channel;
* forward hooks that turn the output ``y`` of those BatchNorm layers into ``(1 + gamma) y + beta``, that is FiLM
  after the normalization and before the activation of the block ``Conv -> BatchNorm -> ReLU``.

The heads start at zero, so ``gamma = beta = 0`` and the wrapped model returns exactly what the unwrapped model
returns. The Spotiflow weights keep their names under the prefix ``net.``, so a plain checkpoint loads into
``wrapper.net`` unchanged and the weights of a FiLM fit load into a plain Spotiflow model.

In this dataset one detector calibration is used, so the convergence semi-angle and the disk radius are proportional
and carry the same information; one of them is enough. The radius is used.
"""

import math

import torch
import torch.nn as nn

from .audit import DQ, WAVELENGTH_A

MRAD_PER_PIXEL = 1e3 * WAVELENGTH_A * DQ                    # angular calibration of the detector
PLACES = ("all", "encoder", "bottleneck", "decoder")


def disk_radius_px(alpha_mrad):
    """Calibrated disk radius in pixels for a convergence semi-angle in mrad."""
    return alpha_mrad / MRAD_PER_PIXEL


def backbone_norm_layers(net, where: str = "all") -> list[nn.BatchNorm2d]:
    """The BatchNorm layers of the U-Net backbone, in forward order: encoder levels, middle block, decoder levels."""
    if where not in PLACES:
        raise ValueError(f"where must be one of {PLACES}")
    backbone = net._backbone
    parts = {"encoder": backbone.down_blocks, "bottleneck": backbone.middle, "decoder": backbone.up_blocks}
    chosen = parts.values() if where == "all" else [parts[where]]
    return [m for part in chosen for m in part.modules() if isinstance(m, nn.BatchNorm2d)]


class FiLMSpotiflow(nn.Module):
    """A Spotiflow model whose backbone features are modulated by the calibrated disk radius.

    Call :meth:`set_alpha` with the convergence semi-angles (mrad) of the batch, then the model with the images. The
    metadata is used for exactly one forward pass; a forward pass without metadata raises an error.
    """

    def __init__(self, net, *, where: str = "all", hidden: int = 64, shuffled: bool = False, seed: int = 0):
        super().__init__()
        self.net = net
        self.where, self.shuffled = where, bool(shuffled)
        layers = backbone_norm_layers(net, where)
        self.channels = [m.num_features for m in layers]
        state = torch.random.get_rng_state()
        torch.manual_seed(3_000_017 + int(seed))            # stream of the metadata encoder, separate from all others
        self.encoder = nn.Sequential(nn.Linear(1, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.heads = nn.ModuleList(nn.Linear(hidden, 2 * c) for c in self.channels)
        torch.random.set_rng_state(state)
        for head in self.heads:                              # identity at the start: gamma = beta = 0
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        # Standardization of log R, from the training frames (fit_normalization); saved with every checkpoint.
        self.register_buffer("meta_mean", torch.zeros(()))
        self.register_buffer("meta_std", torch.ones(()))
        self.register_buffer("meta_fitted", torch.zeros((), dtype=torch.bool))
        # The coefficients of the next forward pass are placed on the conditioned layers themselves (attribute
        # ``_film``) and read there by a hook that holds no reference to this wrapper. A deep copy of the wrapper is
        # therefore independent: its layers carry its own coefficients. (Before 26 December 2026 the hooks were
        # closures over the wrapper, and the hooks of a deep copy read the coefficients of the original object.)
        self._layers = layers
        for m in layers:
            m._film = None
            m.register_forward_hook(_film_hook)

    # ------------------------------------------------------------------------------------------ metadata
    @staticmethod
    def _check(alpha_mrad) -> torch.Tensor:
        alpha = torch.as_tensor(alpha_mrad, dtype=torch.float32).reshape(-1)
        if alpha.numel() == 0 or not bool(torch.isfinite(alpha).all()) or bool((alpha <= 0).any()):
            raise ValueError(f"convergence semi-angles must be finite and positive (mrad); got {alpha.tolist()[:8]}")
        return alpha

    def fit_normalization(self, alpha_mrad) -> dict:
        """Mean and standard deviation of ``log R`` over the given (training) frames."""
        x = torch.log(disk_radius_px(self._check(alpha_mrad).double()))
        self.meta_mean.fill_(float(x.mean()))
        self.meta_std.fill_(float(x.std(unbiased=False)))
        self.meta_fitted.fill_(True)
        return {"log_radius_mean": float(self.meta_mean), "log_radius_std": float(self.meta_std), "frames": int(x.numel())}

    def encode(self, alpha_mrad) -> torch.Tensor:
        """``(B, 1)`` standardized ``log R``."""
        if not bool(self.meta_fitted):
            raise RuntimeError("metadata normalization is not fitted: call fit_normalization or load a checkpoint")
        x = torch.log(disk_radius_px(self._check(alpha_mrad))).to(self.meta_mean.device)
        return ((x - self.meta_mean) / (self.meta_std + 1e-8)).reshape(-1, 1).float()

    def coefficients(self, alpha_mrad) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """``(gamma, beta)`` per conditioned layer, each ``(B, C, 1, 1)``."""
        e = self.encoder(self.encode(alpha_mrad))
        out = []
        for head, c in zip(self.heads, self.channels):
            g, b = head(e).reshape(len(e), 2, c, 1, 1).unbind(1)
            out.append((g, b))
        return out

    def set_alpha(self, alpha_mrad) -> None:
        """Give the convergence semi-angles (mrad) of the next batch, one per image."""
        self.set_coefficients(self.coefficients(alpha_mrad))

    def set_coefficients(self, coefficients) -> None:
        """Place ``(gamma, beta)`` per conditioned layer for exactly one forward pass (``set_alpha`` does this with the
        coefficients of the metadata; diagnostics may pass others, for example zeros for the unmodulated backbone)."""
        if len(coefficients) != len(self._layers):
            raise ValueError(f"{len(coefficients)} coefficient pairs for {len(self._layers)} conditioned layers")
        for layer, pair in zip(self._layers, coefficients):
            layer._film = pair

    # ------------------------------------------------------------------------------------------ forward
    def forward(self, x: torch.Tensor) -> dict:
        try:
            return self.net(x)
        finally:
            for layer in self._layers:                       # never reuse the metadata of an earlier batch
                layer._film = None

    @property
    def n_film_parameters(self) -> int:
        return sum(p.numel() for p in self.encoder.parameters()) + sum(p.numel() for p in self.heads.parameters())

    def film_parameters(self):
        yield from self.encoder.parameters()
        yield from self.heads.parameters()


def _film_hook(module, inputs, output):
    """Forward hook of a conditioned BatchNorm layer: ``(1 + gamma) y + beta`` with the coefficients placed on the layer."""
    if module._film is None:
        raise RuntimeError("FiLM metadata is missing: call set_alpha(alpha_mrad) before the forward pass")
    gamma, beta = module._film
    if gamma.shape[0] != output.shape[0]:
        raise ValueError(f"{gamma.shape[0]} metadata values for a batch of {output.shape[0]} images")
    return output * (1.0 + gamma) + beta


def shuffled_alpha(frames, angles=(1.0, 2.0, 4.0), seed: int = 20261225) -> list[float]:
    """The shuffled-metadata control: a convergence angle drawn at random for every frame, fixed by the frame number
    and independent of the image."""
    out = []
    for f in frames:
        g = torch.Generator().manual_seed(seed * 1_000_003 + int(f))
        out.append(float(angles[int(torch.randint(len(angles), (1,), generator=g))]))
    return out


def alpha_for(net, dataset, frames) -> list[float]:
    """The angles given to the model for these frames: the true ones, or the shuffled ones for the control."""
    frames = [int(f) for f in frames]
    if getattr(net, "shuffled", False):
        return shuffled_alpha(frames, tuple(float(a) for a in dataset.cfg["data"]["angles_mrad"]))
    return [float(dataset.alpha[f]) for f in frames]


def forward(net, images: torch.Tensor, dataset, frames) -> dict:
    """Forward pass of a plain or a FiLM model; the FiLM model first gets the angles of the frames."""
    if isinstance(net, FiLMSpotiflow):
        net.set_alpha(alpha_for(net, dataset, frames))
    return net(images)


assert math.isclose(MRAD_PER_PIXEL, 0.39375, rel_tol=1e-3)
