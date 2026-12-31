"""Models and the masked Spotiflow objective (plan, sections 1 and 4).

The configurations of the first plan share one architecture: the Spotiflow 2-D U-Net of the four official checkpoints
(identical configurations, 11,826,115 parameters). A pretrained arm loads a checkpoint with
``Spotiflow.from_pretrained`` (strict loading by the package); the random arm builds the same configuration without
loading anything. Fits with the letter ``h`` replace the U-Net by an HRFormer backbone (hrformer.py) under the same
heads.

The loss reproduces ``spotiflow.model.trainer.SpotiflowTrainingWrapper._common_step`` of Spotiflow 0.6.5 with a
supervision mask. Read from the pinned code: the heatmap outputs are logits, level 0 is the finest, the level-0
weight is ``1 + pos_weight`` where the target **or the raw logit** is at least 0.01 (the package tests the logit, not
the probability; this is kept), coarser levels have weight 1 and are divided by ``4**level``, and the flow loss is
L1 weighted by the level-0 weight. Every mean runs over valid entries only; with an all-valid mask the result equals
the package's loss.
"""

import copy
import hashlib

import torch
import torch.nn.functional as F

CONFIGS = {"A": "general", "B": "synth_complex", "C": None, "D": "fluo_live", "E": "hybiss"}


# Optional letters after the two characters of a fit identifier (the first two keep their meaning):
#   c = cosine flow loss, g = geodesic flow loss (default: L1, the package's loss);
#   f = FiLM conditioning on the calibrated disk radius, x = the same with shuffled metadata (the earlier control),
#   p = FiLM with the training radii permuted anew every epoch (validation with the true radii),
#   k = FiLM with one constant metadata value for every image.
#   a = training with the 8 flips and quarter turns of the frame (augment.py); combines with the letters above.
#   r = training with a turn of arbitrary angle about the beam and an optional mirror (rotation.py).
#   m = training on 128 px crops (medium), s = on 64 px crops (small) of the frame (crop.py).
#   h = HRFormer backbone at full resolution in place of the U-Net (hrformer.py), HRFormer-T unless "w" is given;
#       only with the random arm ("C").
#   w = the wider and deeper variant, HRFormer-S, in place of HRFormer-T; only together with "h" ("C1hwf").
#       ("s" is taken by the 64 px crops, and "b" would read as HRFormer-B, which this code does not have.)
#   i = the HRFormer backbone normalizes every channel by itself (one channel per group, hrformer.py "channel")
#       instead of in groups of at least 8 channels; only together with "h" ("C1hwfi").
SUFFIX_LETTERS = "cgfxpkarmshwi"
FILM_MODES = {"f": "true", "x": "shuffled", "p": "permuted", "k": "constant"}


def _suffix(config_id: str) -> str:
    suffix = config_id[2:]
    if any(ch not in SUFFIX_LETTERS for ch in suffix) or ("c" in suffix and "g" in suffix) or ("a" in suffix and "r" in suffix) or ("m" in suffix and "s" in suffix) or sum(ch in FILM_MODES for ch in suffix) > 1 or (("w" in suffix or "i" in suffix) and "h" not in suffix):
        raise KeyError(f"unknown fit identifier {config_id!r}")
    return suffix


def parse_config(config_id: str) -> tuple[str | None, bool]:
    """``"D2"`` -> (``"fluo_live"``, Soft Dice on)."""
    return CONFIGS[config_id[0]], config_id[1] == "2"


def flow_loss_of(config_id: str) -> str:
    """``"A1"`` -> ``"l1"``, ``"A1c"`` -> ``"cosine"``, ``"A1g"`` -> ``"geodesic"``."""
    suffix = _suffix(config_id)
    return "cosine" if "c" in suffix else "geodesic" if "g" in suffix else "l1"


def augment_of(config_id: str) -> bool:
    """``"A1fa"`` -> True: the fit trains with flips and quarter turns."""
    return "a" in _suffix(config_id)


def rotation_of(config_id: str) -> bool:
    """``"A1fr"`` -> True: the fit trains with turns of arbitrary angle."""
    return "r" in _suffix(config_id)


def crop_of(config_id: str) -> int | None:
    """``"A1f"`` -> None, ``"A1fm"`` -> 128, ``"A1fs"`` -> 64: the side of the training crops in pixels."""
    from .crop import SIZES
    return next((size for letter, size in SIZES.items() if letter in _suffix(config_id)), None)


def backbone_of(config_id: str) -> str:
    """``"A1f"`` -> ``"unet"``, ``"C1hf"`` -> ``"hrformer"``: the backbone under the Spotiflow heads."""
    if "h" not in _suffix(config_id):
        return "unet"
    if parse_config(config_id)[0] is not None:
        raise KeyError(f"{config_id!r}: the HRFormer backbone has no pretrained weights; use the random arm, for example 'C1hf'")
    return "hrformer"


def variant_of(config_id: str) -> str | None:
    """``"A1f"`` -> None, ``"C1hf"`` -> ``"tiny"``, ``"C1hwf"`` -> ``"small"``: the HRFormer variant of the fit."""
    if backbone_of(config_id) != "hrformer":
        return None
    return "small" if "w" in _suffix(config_id) else "tiny"


def norm_of(config_id: str) -> str | None:
    """``"A1f"`` -> None, ``"C1hwf"`` -> ``"group"``, ``"C1hwfi"`` -> ``"channel"``: the normalization of the HRFormer backbone."""
    if backbone_of(config_id) != "hrformer":
        return None
    return "channel" if "i" in _suffix(config_id) else "group"


def film_of(config_id: str) -> str | None:
    """``"A1"`` -> None, ``"A1f"`` -> ``"true"``, ``"A1x"`` -> ``"shuffled"``, ``"A1p"`` -> ``"permuted"``, ``"A1k"`` -> ``"constant"``."""
    suffix = _suffix(config_id)
    return next((mode for letter, mode in FILM_MODES.items() if letter in suffix), None)


def flow_error(pred: torch.Tensor, target: torch.Tensor, kind: str, eps: float = 1e-12) -> torch.Tensor:
    """Per-pixel error between the predicted and the target stereographic flow, both ``(B, 3, H, W)``.

    ``l1``       ``(B, 3, H, W)``: absolute difference of every component (Spotiflow's flow loss before weighting).
    ``cosine``   ``(B, 1, H, W)``: ``1 - <p, t>``, in [0, 2]; 0 for equal, 1 for orthogonal, 2 for opposite vectors.
    ``geodesic`` ``(B, 1, H, W)``: the angle between p and t in radians, ``2 atan2(|p - t|, |p + t|)``, in [0, pi].

    The prediction is used as the network returns it (unit length, ``F.normalize`` in the model's forward pass). For
    the two angular errors the target is renormalized, because the cached targets are stored in float16 and are unit
    vectors only to about 1e-3; ``l1`` uses the target unchanged, as before. The two norms of the geodesic form are
    ``sqrt(sum of squares + eps)``: values and gradients stay finite for equal and for opposite vectors, at the price
    of a floor of ``sqrt(eps)`` = 1e-6 rad on the smallest angle and gradients that fade below that angle.
    """
    if kind == "l1":
        return torch.abs(pred - target)
    target = F.normalize(target, dim=1)
    if kind == "cosine":
        return 1.0 - (pred * target).sum(dim=1, keepdim=True)
    if kind == "geodesic":
        diff = torch.sqrt(((pred - target) ** 2).sum(dim=1, keepdim=True) + eps)
        total = torch.sqrt(((pred + target) ** 2).sum(dim=1, keepdim=True) + eps)
        return 2.0 * torch.atan2(diff, total)
    raise ValueError(f"unknown flow loss {kind!r}")


def build_model(config_id: str, seed: int):
    """The initial model of a fit. The random arm is seeded by ``seed`` alone, so C1 and C2 of one seed start from the
    same state; pretrained arms start from the checkpoint whatever the seed. The generators of the CPU and of every
    GPU are left as they were (``torch.manual_seed`` also reseeds the GPU generators)."""
    with torch.random.fork_rng():
        return _build_model(config_id, seed)


def _build_model(config_id: str, seed: int):
    from spotiflow.model import Spotiflow
    name, _ = parse_config(config_id)
    if name is not None:
        model = Spotiflow.from_pretrained(name, map_location="cpu", verbose=False)
    else:
        reference = Spotiflow.from_pretrained("general", map_location="cpu", verbose=False)
        generator_state = torch.random.get_rng_state()
        torch.manual_seed(1_000_003 + int(seed))        # initialization stream, separate from the sampling stream
        model = Spotiflow(copy.deepcopy(reference.config))
        torch.random.set_rng_state(generator_state)
    if backbone_of(config_id) == "hrformer":            # "C1h...": the U-Net and its heatmap heads replaced; flow head kept
        from . import hrformer
        hrformer.install(model, seed, variant=variant_of(config_id), norm=norm_of(config_id))
    if film_of(config_id) is not None:                  # "A1f", "A1x": the same model inside a FiLM wrapper
        from .film import FiLMSpotiflow
        model = FiLMSpotiflow(model, where="all", mode=film_of(config_id), seed=seed)
    return model


def state_hash(model) -> str:
    """SHA-256 over the names and values of every parameter and buffer."""
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of ``values`` over ``mask`` (broadcast over channels); 0 if the mask is empty."""
    mask = mask.to(values.dtype).expand_as(values)
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def level_masks(valid: torch.Tensor, levels: int) -> list[torch.Tensor]:
    """Supervision masks at every level from the finest ``(B, 1, H, W)`` Boolean mask.

    A coarse pixel is supervised if any of its fine pixels is: a valid centre is then supervised at every level
    (its coarse pixel contains its own valid fine pixel), and regions that are invalid as a whole (the direct beam)
    stay unsupervised.
    """
    fine = valid.float()
    return [valid] + [F.max_pool2d(fine, 2**lv).bool() for lv in range(1, levels)]


def spotiflow_loss(out: dict, batch: dict, *, pos_weight: float = 10.0, positive_threshold: float = 0.01,
                   dice_weight: float = 0.0, dice_eps: float = 1e-6, flow_loss: str = "l1",
                   flow_metrics: bool = False, sigma: float = 1.0) -> dict:
    """Masked Spotiflow loss, optionally plus ``dice_weight`` x Soft Dice. All terms are computed in float32.

    ``flow_loss`` selects the flow term (:func:`flow_error`): ``l1`` (default, the package's loss, unchanged),
    ``cosine`` or ``geodesic``. Every choice is multiplied by the same level-0 weight and averaged over the valid
    entries; ``l1`` has three entries per pixel, the angular errors one. ``flow_metrics`` adds, without gradients and
    whatever the training loss is, the three flow errors with that same weighting (``flow_l1``, ``flow_cosine``,
    ``flow_geodesic``) and the decoded displacement error in pixels at valid pixels whose target heatmap is at least
    0.5, that is within 1.18 px of a centre (``flow_px`` mean, ``flow_px_sq`` mean square). The decoded displacement
    ``sigma (y', x') / (1 + z')`` is unbounded when z' is near -1, so the decoder's rule is applied to the
    prediction: a displacement longer than sqrt(2) px is rejected and counts as no refinement (zero displacement);
    ``flow_px_rejected`` is the share of those pixels.

    Parameters
    ----------
    out : dict
        Model output: ``heatmaps`` (logits, finest first) and ``flow`` ``(B, 3, H, W)``.
    batch : dict
        ``heatmaps`` (list of targets ``(B, 1, h, w)``), ``flow`` ``(B, 3, H, W)`` and ``valid`` ``(B, 1, H, W)`` bool.

    Returns
    -------
    dict
        ``loss`` and the components ``heatmap_lv0..``, ``flow``, ``dice`` (0 when off), ``base`` (without Dice).
    """
    targets = [y.float() for y in batch["heatmaps"]]
    # The U-Net returns five heatmaps; like the package (loss levels = config.levels = 4), the loss uses the first
    # ``len(targets)`` and leaves the coarsest head unsupervised. An HRFormer backbone returns four, all supervised.
    logits = [z.float() for z in out["heatmaps"][:len(targets)]]
    masks = level_masks(batch["valid"], len(logits))
    # Level-0 weight of the package: target or raw logit at or above the threshold.
    positive = torch.max(targets[0] >= positive_threshold, logits[0] >= positive_threshold)
    weight = 1.0 + pos_weight * positive.float()
    terms = {}
    for lv, (z, y, v) in enumerate(zip(logits, targets, masks)):
        bce = F.binary_cross_entropy_with_logits(z, y, reduction="none") / 4**lv
        terms[f"heatmap_lv{lv}"] = masked_mean(bce * weight if lv == 0 else bce, v)
    pred_flow, target_flow = out["flow"].float(), batch["flow"].float()
    terms["flow"] = masked_mean(flow_error(pred_flow, target_flow, flow_loss) * weight, masks[0])
    base = sum(terms.values())
    terms["base"] = base
    if dice_weight:
        v = masks[0].float()
        p = torch.sigmoid(logits[0]) * v
        y = targets[0] * v
        inter = (p * y).sum(dim=(1, 2, 3))
        dice = 1.0 - (2.0 * inter + dice_eps) / (p.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3)) + dice_eps)
        has_valid = v.sum(dim=(1, 2, 3)) > 0
        terms["dice"] = (dice * has_valid).sum() / has_valid.sum().clamp_min(1)
        terms["loss"] = base + dice_weight * terms["dice"]
    else:
        terms["dice"] = torch.zeros((), device=base.device)
        terms["loss"] = base
    if flow_metrics:
        with torch.no_grad():
            p, t = pred_flow.detach(), target_flow
            for kind in ("l1", "cosine", "geodesic"):
                terms[f"flow_{kind}"] = masked_mean(flow_error(p, t, kind) * weight, masks[0])
            # Decoded displacement (row, col) in pixels, the package's flow_to_vector: sigma * (y', x') / (1 + z').
            decode = lambda f: sigma * f[:, 1:3] / (1.0 + f[:, 0:1] + 1e-20)        # noqa: E731
            near = masks[0] & (targets[0] >= 0.5)
            offset = decode(p)
            rejected = ~(offset.norm(dim=1, keepdim=True) <= 2.0 ** 0.5)           # also true for non-finite values
            offset = torch.where(rejected, torch.zeros_like(offset), offset)
            square = ((offset - decode(F.normalize(t, dim=1))) ** 2).sum(dim=1, keepdim=True)
            square = torch.where(near, square, torch.zeros_like(square))    # far from a centre 1 + z' is near 0
            terms["flow_px"] = masked_mean(torch.sqrt(square), near)
            terms["flow_px_sq"] = masked_mean(square, near)
            terms["flow_px_rejected"] = masked_mean(rejected.float(), near)
    return terms


def upstream_loss(model, batch: dict) -> dict:
    """The package's own unmasked loss on the same batch (for the equality check)."""
    from spotiflow.model.config import SpotiflowTrainingConfig
    from spotiflow.model.trainer import SpotiflowTrainingWrapper
    wrapper = SpotiflowTrainingWrapper(model, SpotiflowTrainingConfig(pos_weight=10.0))
    package_batch = {"img": batch["img"], "flow": batch["flow"],
                     **{f"heatmap_lv{lv}": y for lv, y in enumerate(batch["heatmaps"])}}
    return wrapper._common_step(package_batch)
