#!/usr/bin/env python
"""HRFormer-S in place of the Spotiflow U-Net, with FiLM, trained without rotation (Peyman, 31 December 2026).

    A8HRFS_FITS=C1hwf python launch/a8hrfs_fits.py

    C1hwf   A8_hrformer_s_film_s0           HRFormer-S at full resolution under the Spotiflow heads (hrformer.py, variant
                                            "small": branches of 32, 64, 128, 256 channels; 1, 4, 2 modules), random
                                            start, FiLM at its 88 sites with the frame's own radius, untransformed
                                            training frames; GroupNorm with at least 8 channels per group
    C1hwfi  A8_hrformer_s_film_channel_s0   the same with every channel normalized by itself (one channel per group)
    C1f     A8_unet_scratch_film_s0         control: the Spotiflow U-Net from a random start, FiLM at its 27 sites,
                                            untransformed training frames

``A8HRFS_FITS`` lists the fits of a start in their order (default ``C1hwf``). All fits use the A8 labels and loss
masks, the frame ids and batch order of seed 0, 16 frames per optimizer step, AdamW (weight decay 0.01), the complete
15-epoch cosine schedule from 1e-4 to 1e-6, validation after every epoch on the validation frames, a kept checkpoint
per epoch. No flips, no quarter turns, no rotation.

HRFormer-S needs about 9 GiB for one frame in float32, so the 16 frames of a step are passed one at a time and their
gradients are summed (train.split_parts): ``A8HRFS_PRECISION=float32`` (default) 16 parts of 1 frame,
``A8HRFS_PRECISION=float16`` (mixed precision, not validated) 8 parts of 2 frames. The control uses one part. Nothing
in the HRFormer models depends on how a step is passed: every normalization works frame by frame, the flow head
included (hrformer.per_frame_flow_head). Validation passes 8 frames at a time in all fits (``val_batch`` of the
budget; 32 elsewhere in the study); the scores do not depend on that number beyond rounding.

The existing fit without rotation, ``a8c15/fits/A1f_s0``, started from the pretrained `general` weights and is not a
controlled comparison for a backbone that starts from random weights; ``C1f`` is. Run folder ``<runs>/a8hrfs2``. The
run ``a8hrfs`` holds the first HRFormer-S fit, stopped after 3 epochs: it was trained with the code of commit c7055a0
(bottom-right window padding, BatchNorm in the flow head) and is not continued.

An HRFormer fit is not started before its pre-fit check has passed (``python launch/a8hrfs_check.py <fit>`` on a free
GPU, about 35 minutes; it writes ``<runs>/a8hrfs2/check_<fit>.json``). The launcher stops without that file, with exit
status 3 and the reason as the question of ``status.json``. Service::

    sudo systemd-run --unit=spotiflow-a8hrfs --uid=ubuntu --gid=ubuntu --working-directory=/mnt/data/spotiflow_bragg_hrfs \\
        -E A8HRFS_FITS=C1hwf -p Restart=on-failure -p RestartSec=60 -p KillSignal=SIGINT -p TimeoutStopSec=120 -p Nice=5 \\
        -p LimitNOFILE=65536 -p SuccessExitStatus=75 -p "RestartPreventExitStatus=75 3" \\
        /mnt/data/spotiflow_bragg_hrfs/launch/a8hrfs_service.sh
"""
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("TMPDIR", "/mnt/data/tmp")
os.environ.setdefault("MPLCONFIGDIR", "/mnt/data/tmp/mpl")

from bragg_spotiflow import a8, core  # noqa: E402

RUN = "a8hrfs2"
EPOCHS = 15
NAMES = {"C1hwf": "A8_hrformer_s_film_s0", "C1hwfi": "A8_hrformer_s_film_channel_s0", "C1f": "A8_unet_scratch_film_s0"}
PARTS = {"float32": 16, "float16": 8}         # parts of a 16-frame step for an HRFormer-S fit, by precision
VAL_BATCH = 8                                 # frames of one validation pass, all fits of this run (the study's default is 32)


def fits_of(text: str) -> tuple:
    """``"C1hwf"`` or ``"C1hwf,C1f"`` -> the fits of this start, in the given order, seed 0."""
    ids = tuple(part.strip() for part in text.split(",") if part.strip())
    if not ids or len(set(ids)) != len(ids) or any(config_id not in NAMES for config_id in ids):
        raise core.StopAndAsk(f"A8HRFS_FITS must list fits of {tuple(NAMES)}, each once; got {text!r}")
    return tuple((config_id, 0) for config_id in ids)


def budgets_of(frozen: dict, precision: str) -> dict:
    """The study's frozen budget with 15 epochs; an HRFormer-S fit passes each step in parts, the control whole."""
    if precision not in PARTS:
        raise core.StopAndAsk(f"A8HRFS_PRECISION must be one of {tuple(PARTS)}, not {precision!r}")
    base = dict(frozen, epochs=EPOCHS, updates_per_fit=int(frozen["updates_per_epoch"]) * EPOCHS, precision=precision, val_batch=VAL_BATCH)
    return {config_id: dict(base, accumulate=1 if config_id == "C1f" else PARTS[precision]) for config_id in NAMES}


def configuration():
    main_cfg = core.load_config("ec2")
    cfg = a8.config(main_cfg, run=RUN)
    cfg["train"]["validate_every"] = 1
    fits = fits_of(os.environ.get("A8HRFS_FITS", "C1hwf"))
    frozen = core.read_json(main_cfg["machine"]["runs"] / "benchmark" / "budget.json")
    return main_cfg, cfg, fits, budgets_of(frozen, os.environ.get("A8HRFS_PRECISION", "float32"))


def check_path(cfg: dict, config_id: str) -> Path:
    return cfg["machine"]["runs"] / f"check_{config_id}.json"


def check_passed(cfg: dict, config_id: str) -> bool:
    """True if the pre-fit check of this fit was recorded with every check passed, for the code revision in use."""
    path = check_path(cfg, config_id)
    if not path.exists():
        return False
    record = core.read_json(path)
    checks = record.get("checks", {})
    return bool(checks) and all(bool(v) for v in checks.values()) and record.get("commit") == core.git_commit()


def main() -> int:
    """0 when all fits are done; core.STOP_EXIT when the run stopped to ask (the service must not restart then)."""
    cfg = None
    try:
        main_cfg, cfg, fits, budgets = configuration()
        from bragg_spotiflow import model, train
        for config_id, seed in fits:
            # A fit that has started is resumed without a new check; its checkpoints record the code revisions.
            if (model.backbone_of(config_id) == "hrformer" and not check_passed(cfg, config_id)
                    and not (train.fit_dir(cfg, config_id, seed) / "init.json").exists()):
                raise core.StopAndAsk(f"The pre-fit check of {config_id} has not passed for this code revision ({check_path(cfg, config_id)}). "
                                      f"Run launch/a8hrfs_check.py {config_id} on a free GPU.")
        return run(main_cfg, cfg, fits, budgets)
    except core.StopAndAsk as stop:
        return core.stop_exit(stop, core.Status(cfg) if cfg is not None else None)


def run(main_cfg: dict, cfg: dict, fits: tuple, budgets: dict) -> int:
    with core.run_lock(main_cfg):
        from bragg_spotiflow import data, hrformer, model, train
        context = train.make_context(cfg)
        for config_id, _ in fits:
            per_epoch = len(data.epoch_batches(context["train_frames"], 0, 0, int(budgets[config_id]["batch"])))
            assert per_epoch == budgets[config_id]["updates_per_epoch"], (config_id, per_epoch, budgets[config_id])
        first = fits[0][0]
        core.write_json(cfg["machine"]["runs"] / "run.json", {
            "run": RUN, "fits": {config_id: NAMES[config_id] for config_id, _ in fits}, "budgets": {config_id: budgets[config_id] for config_id, _ in fits},
            "labels": a8.labels_info(cfg)["version"], "labels_digest": a8.labels_info(cfg)["digest"],
            "schedule": f"cosine from {cfg['train']['lr']} to {cfg['train']['lr_min']} over {EPOCHS} epochs ({budgets[first]['updates_per_fit']} updates)",
            "validate_every": 1, "suppression_px": cfg["decode"]["nms_radius_px"], "rotation": None, "augmentation": None,
            "backbones": {config_id: hrformer.info(model.variant_of(config_id), model.norm_of(config_id)) for config_id, _ in fits if model.backbone_of(config_id) == "hrformer"},
            "compared_with": ["a8c15/fits/A1f_s0 (pretrained start, not a controlled comparison)", "a8hrfs/fits/C1hwf_s0 (first HRFormer-S fit, code of commit c7055a0, stopped after 3 epochs)"],
            "commit": core.git_commit(), "time": core.utc_now()})
        status = core.Status(cfg).start()
        watchdog = train.Watchdog()
        try:
            for k, (config_id, seed) in enumerate(fits):
                folder = train.fit_dir(cfg, config_id, seed)
                if (folder / "done.json").exists():
                    continue
                status.set(state="running", stage=f"{RUN}: {NAMES[config_id]}, complete {EPOCHS}-epoch cosine schedule", fit=f"{config_id}_s{seed}", fits_done=f"{k} of {len(fits)}")
                done = train.run_fit(cfg, config_id, seed, budgets[config_id], status=status, watchdog=watchdog, context=context, fit_position=(k + 1, len(fits)))
                core.log(f"{NAMES[config_id]} ({config_id}_s{seed}): finished, final val IR-AP {done['final_val']['irap']:.4f}, best {done['best']['irap']:.4f} at epoch {done['best']['epoch']}")
            status.set(state="complete", stage=None, fit=None, fits_done=f"{len(fits)} of {len(fits)}", update=None, epoch=None, eta_fit=None, eta_run=None)
            return 0
        except core.StopAndAsk:                      # main() turns it into the question of the status file
            raise
        except Exception:
            status.set(state="failed", last_error=traceback.format_exc()[-1500:])
            raise
        finally:
            status.stop()


if __name__ == "__main__":
    sys.exit(main())
