"""Models and the masked Spotiflow objective (plan, sections 1 and 4).

All ten configurations share one architecture: the Spotiflow 2-D U-Net of the four official checkpoints (identical
configurations, 11,826,115 parameters). A pretrained arm loads a checkpoint with ``Spotiflow.from_pretrained`` (strict
loading by the package); the random arm builds the same configuration without loading anything.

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


def parse_config(config_id: str) -> tuple[str | None, bool]:
    """``"D2"`` -> (``"fluo_live"``, Soft Dice on)."""
    return CONFIGS[config_id[0]], config_id[1] == "2"


def build_model(config_id: str, seed: int):
    """The initial model of a fit. The random arm is seeded by ``seed`` alone, so C1 and C2 of one seed start from the
    same state; pretrained arms start from the checkpoint whatever the seed."""
    from spotiflow.model import Spotiflow
    name, _ = parse_config(config_id)
    if name is not None:
        return Spotiflow.from_pretrained(name, map_location="cpu", verbose=False)
    reference = Spotiflow.from_pretrained("general", map_location="cpu", verbose=False)
    generator_state = torch.random.get_rng_state()
    torch.manual_seed(1_000_003 + int(seed))        # initialization stream, separate from the sampling stream
    model = Spotiflow(copy.deepcopy(reference.config))
    torch.random.set_rng_state(generator_state)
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
                   dice_weight: float = 0.0, dice_eps: float = 1e-6) -> dict:
    """Masked Spotiflow loss, optionally plus ``dice_weight`` x Soft Dice. All terms are computed in float32.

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
    # The network returns five heatmaps; like the package (loss levels = config.levels = 4), the loss uses the first
    # ``len(targets)`` and leaves the coarsest head unsupervised.
    logits = [z.float() for z in out["heatmaps"][:len(targets)]]
    masks = level_masks(batch["valid"], len(logits))
    # Level-0 weight of the package: target or raw logit at or above the threshold.
    positive = torch.max(targets[0] >= positive_threshold, logits[0] >= positive_threshold)
    weight = 1.0 + pos_weight * positive.float()
    terms = {}
    for lv, (z, y, v) in enumerate(zip(logits, targets, masks)):
        bce = F.binary_cross_entropy_with_logits(z, y, reduction="none") / 4**lv
        terms[f"heatmap_lv{lv}"] = masked_mean(bce * weight if lv == 0 else bce, v)
    terms["flow"] = masked_mean(torch.abs(out["flow"].float() - batch["flow"].float()) * weight, masks[0])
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
    return terms


def upstream_loss(model, batch: dict) -> dict:
    """The package's own unmasked loss on the same batch (for the equality check)."""
    from spotiflow.model.config import SpotiflowTrainingConfig
    from spotiflow.model.trainer import SpotiflowTrainingWrapper
    wrapper = SpotiflowTrainingWrapper(model, SpotiflowTrainingConfig(pos_weight=10.0))
    package_batch = {"img": batch["img"], "flow": batch["flow"],
                     **{f"heatmap_lv{lv}": y for lv, y in enumerate(batch["heatmaps"])}}
    return wrapper._common_step(package_batch)
