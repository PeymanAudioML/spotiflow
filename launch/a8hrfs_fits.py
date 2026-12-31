#!/usr/bin/env python
"""HRFormer-S in place of the Spotiflow U-Net, with FiLM, trained without rotation (Peyman, 31 December 2026).

    python launch/a8hrfs_fits.py

    C1hwf  A8_hrformer_s_film_s0     HRFormer-S at full resolution under the Spotiflow heads (hrformer.py, variant
                                     "small": branches of 32, 64, 128, 256 channels; 1, 4, 2 modules), random start,
                                     FiLM at its 88 sites with the frame's own radius, untransformed training frames
    C1f    A8_unet_scratch_film_s0   optional control: the Spotiflow U-Net from a random start, FiLM at its 27 sites,
                                     untransformed training frames. Only with ``A8HRFS_FITS=C1hwf,C1f``.

Both fits use the A8 labels and loss masks, the frame ids and batch order of seed 0, 16 frames per optimizer step,
AdamW (weight decay 0.01), the complete 15-epoch cosine schedule from 1e-4 to 1e-6, validation after every epoch on
the validation frames, a kept checkpoint per epoch. No flips, no quarter turns, no rotation.

HRFormer-S needs about 9 GiB for one frame in float32, so the 16 frames of a step are passed one at a time and their
gradients are summed (train.split_parts): ``A8HRFS_PRECISION=float32`` (default) 16 parts of 1 frame,
``A8HRFS_PRECISION=float16`` (mixed precision, not validated) 8 parts of 2 frames. The control uses one part.
The flow head of HRFormer-S is normalized frame by frame (hrformer.per_frame_flow_head), so it computes the same in
training and in validation however a step is passed; the package's BatchNorm layers would see one frame at a time in
training and running averages of the last few frames in validation.
Validation passes 8 frames at a time in both fits (``val_batch`` of the budget; 32 elsewhere in the study), because
32 frames of HRFormer-S do not fit the GPU. The candidates and the scores do not depend on that number.

The existing fit without rotation, ``a8c15/fits/A1f_s0``, started from the pretrained `general` weights and is not a
controlled comparison for a backbone that starts from random weights; ``C1f`` is. Run folder ``<runs>/a8hrfs``.

Not to be started before the pre-fit check has passed (``python launch/a8hrfs_check.py`` on a free GPU, about 35
minutes; it writes ``<runs>/a8hrfs/check.json``). It measures the memory of a validation pass and training with one
frame per part. The launcher stops without that file, with exit status 3 and the reason as the question of
``status.json``. Service::

    sudo systemd-run --unit=spotiflow-a8hrfs --uid=ubuntu --gid=ubuntu --working-directory=/mnt/data/spotiflow_bragg_hrfs \
        -p Restart=on-failure -p RestartSec=60 -p KillSignal=SIGINT -p TimeoutStopSec=120 -p Nice=5 -p LimitNOFILE=65536 \
        -p SuccessExitStatus=75 -p "RestartPreventExitStatus=75 3" /mnt/data/spotiflow_bragg_hrfs/launch/a8hrfs_service.sh

A fit that was trained before 31 December 2026 has BatchNorm statistics in its checkpoints: launch/a8hrfs_migrate.py.
"""
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("TMPDIR", "/mnt/data/tmp")
os.environ.setdefault("MPLCONFIGDIR", "/mnt/data/tmp/mpl")

from bragg_spotiflow import a8, core  # noqa: E402

RUN = "a8hrfs"
EPOCHS = 15
NAMES = {"C1hwf": "A8_hrformer_s_film_s0", "C1f": "A8_unet_scratch_film_s0"}
PARTS = {"float32": 16, "float16": 8}         # parts of a 16-frame step for the HRFormer-S fit, by precision
VAL_BATCH = 8                                 # frames of one validation pass, both fits of this run (the study's default is 32)


def fits_of(text: str) -> tuple:
    """``"C1hwf"`` or ``"C1hwf,C1f"`` -> the fits of this start, in the given order, seed 0."""
    ids = tuple(part.strip() for part in text.split(",") if part.strip())
    if not ids or len(set(ids)) != len(ids) or any(config_id not in NAMES for config_id in ids):
        raise core.StopAndAsk(f"A8HRFS_FITS must list fits of {tuple(NAMES)}, each once; got {text!r}")
    return tuple((config_id, 0) for config_id in ids)


def budgets_of(frozen: dict, precision: str) -> dict:
    """The study's frozen budget with 15 epochs; the HRFormer-S fit passes each step in parts, the control whole."""
    if precision not in PARTS:
        raise core.StopAndAsk(f"A8HRFS_PRECISION must be one of {tuple(PARTS)}, not {precision!r}")
    base = dict(frozen, epochs=EPOCHS, updates_per_fit=int(frozen["updates_per_epoch"]) * EPOCHS, precision=precision, val_batch=VAL_BATCH)
    return {"C1hwf": dict(base, accumulate=PARTS[precision]), "C1f": dict(base, accumulate=1)}


def configuration():
    main_cfg = core.load_config("ec2")
    cfg = a8.config(main_cfg, run=RUN)
    cfg["train"]["validate_every"] = 1
    fits = fits_of(os.environ.get("A8HRFS_FITS", "C1hwf"))
    frozen = core.read_json(main_cfg["machine"]["runs"] / "benchmark" / "budget.json")
    return main_cfg, cfg, fits, budgets_of(frozen, os.environ.get("A8HRFS_PRECISION", "float32"))


def check_passed(cfg: dict) -> bool:
    """True if the pre-fit check of this run was recorded with every check passed."""
    path = cfg["machine"]["runs"] / "check.json"
    if not path.exists():
        return False
    checks = core.read_json(path).get("checks", {})
    return bool(checks) and all(bool(v) for v in checks.values())


def main() -> int:
    """0 when all fits are done; core.STOP_EXIT when the run stopped to ask (the service must not restart then: start
    it with ``-p RestartPreventExitStatus="75 3"``)."""
    cfg, status = None, None
    try:
        main_cfg, cfg, fits, budgets = configuration()
        if not check_passed(cfg):
            raise core.StopAndAsk(f"The pre-fit check of HRFormer-S has not passed ({cfg['machine']['runs'] / 'check.json'}). "
                                  "Run launch/a8hrfs_check.py on a free GPU.")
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
        core.write_json(cfg["machine"]["runs"] / "run.json", {"run": RUN, "fits": {config_id: NAMES[config_id] for config_id, _ in fits}, "budgets": {config_id: budgets[config_id] for config_id, _ in fits},
                                                              "labels": a8.labels_info(cfg)["version"], "labels_digest": a8.labels_info(cfg)["digest"],
                                                              "schedule": f"cosine from {cfg['train']['lr']} to {cfg['train']['lr_min']} over {EPOCHS} epochs ({budgets['C1hwf']['updates_per_fit']} updates)",
                                                              "validate_every": 1, "suppression_px": cfg["decode"]["nms_radius_px"], "rotation": None, "augmentation": None,
                                                              "backbone": hrformer.info(model.variant_of("C1hwf")),
                                                              "compared_with": ["a8c15/fits/A1f_s0 (pretrained start, not a controlled comparison)"], "commit": core.git_commit(), "time": core.utc_now()})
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
