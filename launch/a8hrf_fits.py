#!/usr/bin/env python
"""HRFormer-T in place of the Spotiflow U-Net, trained with turns of arbitrary angle (Peyman, 30 December 2026).

    python launch/a8hrf_check.py        # pre-fit checks (GPU, about 20 minutes)
    python launch/a8hrf_fits.py

    C1fr   A8_unet_scratch_film_rot_s0   control: the Spotiflow U-Net from a random start, FiLM at its 27 sites with the
                                         frame's own radius, rotation recipe of run a8rot (rotation.py)
    C1hfr  A8_hrformer_film_rot_s0       HRFormer-T at full resolution under the same heads (hrformer.py), random start,
                                         FiLM at its 76 sites, the same rotation recipe

The rotation recipe contains the mirror (probability 1/2) and exact quarter turns (probability 0.2), so one recipe
covers flips, quarter turns and arbitrary angles. Both fits use the A8 labels and loss masks, the frame ids and batch
order of seed 0, 16 frames per optimizer step, AdamW (weight decay 0.01), the complete 15-epoch cosine schedule from
1e-4 to 1e-6, validation after every epoch on the untransformed validation frames, a kept checkpoint per epoch.

The HRFormer fit does not hold 16 full frames in the GPU: the 16 frames of a step are passed in parts and their
gradients are summed (train.split_parts). ``A8HRF_PRECISION=float32`` (default): 8 parts of 2 frames;
``A8HRF_PRECISION=float16``: mixed precision, 4 parts of 4 frames. The control uses the same precision and one part.
The existing rotation fit ``a8rot/fits/A1fr_s0`` started from the pretrained `general` weights and is therefore not a
controlled comparison for a backbone that starts from random weights; ``C1fr`` is. Run folder ``<runs>/a8hrf``.
"""
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("TMPDIR", "/mnt/data/tmp")
os.environ.setdefault("MPLCONFIGDIR", "/mnt/data/tmp/mpl")

from bragg_spotiflow import a8, core  # noqa: E402

RUN = "a8hrf"
EPOCHS = 15
# Order of the fits: the control first unless A8HRF_FIRST=C1hfr (Peyman, 30 December 2026: HRFormer first). A fit that
# is done is skipped, so the order can be changed between starts; the fits themselves do not depend on it.
FIRST = os.environ.get("A8HRF_FIRST", "C1fr")
FITS = tuple(sorted((("C1fr", 0), ("C1hfr", 0)), key=lambda fit: fit[0] != FIRST))
NAMES = {"C1fr": "A8_unet_scratch_film_rot_s0", "C1hfr": "A8_hrformer_film_rot_s0"}
PARTS = {"float32": 8, "float16": 4}          # parts of a 16-frame step for the HRFormer fit, by precision


def configuration():
    """Main configuration, the configuration of this run, and the budget of every fit (the study's frozen budget with
    15 epochs; the HRFormer fit passes each step in parts)."""
    main_cfg = core.load_config("ec2")
    cfg = a8.config(main_cfg, run=RUN)
    cfg["train"]["validate_every"] = 1
    if FIRST not in NAMES:
        raise core.StopAndAsk(f"A8HRF_FIRST must be one of {tuple(NAMES)}, not {FIRST!r}")
    precision = os.environ.get("A8HRF_PRECISION", "float32")
    if precision not in PARTS:
        raise core.StopAndAsk(f"A8HRF_PRECISION must be one of {tuple(PARTS)}, not {precision!r}")
    frozen = core.read_json(main_cfg["machine"]["runs"] / "benchmark" / "budget.json")
    base = dict(frozen, epochs=EPOCHS, updates_per_fit=int(frozen["updates_per_epoch"]) * EPOCHS, precision=precision)
    budgets = {"C1fr": dict(base, accumulate=1), "C1hfr": dict(base, accumulate=PARTS[precision])}
    return main_cfg, cfg, budgets


def main() -> int:
    """0 when both fits are done; core.STOP_EXIT when the run stopped to ask (the service must not restart then: start
    it with ``-p RestartPreventExitStatus="75 3"``)."""
    cfg = None
    try:
        main_cfg, cfg, budgets = configuration()
        return run(main_cfg, cfg, budgets)
    except core.StopAndAsk as stop:
        return core.stop_exit(stop, core.Status(cfg) if cfg is not None else None)


def run(main_cfg: dict, cfg: dict, budgets: dict) -> int:
    with core.run_lock(main_cfg):
        from bragg_spotiflow import data, hrformer, rotation, train
        raw_path, _ = rotation.raw_cache_paths(cfg)
        if not raw_path.exists():
            raise core.StopAndAsk(f"The raw training frames are missing ({raw_path}). Run launch/a8rot_rawcache.py.")
        context = train.make_context(cfg)
        for config_id, budget in budgets.items():
            per_epoch = len(data.epoch_batches(context["train_frames"], 0, 0, int(budget["batch"])))
            assert per_epoch == budget["updates_per_epoch"], (config_id, per_epoch, budget)
        core.write_json(cfg["machine"]["runs"] / "run.json", {"run": RUN, "fits": NAMES, "budgets": budgets, "labels": a8.labels_info(cfg)["version"], "labels_digest": a8.labels_info(cfg)["digest"],
                                                              "schedule": f"cosine from {cfg['train']['lr']} to {cfg['train']['lr_min']} over {EPOCHS} epochs ({budgets['C1hfr']['updates_per_fit']} updates)",
                                                              "validate_every": 1, "suppression_px": cfg["decode"]["nms_radius_px"], "rotation": rotation.info(), "backbone": hrformer.info(),
                                                              "compared_with": ["a8rot/fits/A1fr_s0 (pretrained start, not a controlled comparison)"], "commit": core.git_commit(), "time": core.utc_now()})
        status = core.Status(cfg).start()
        watchdog = train.Watchdog()
        try:
            for k, (config_id, seed) in enumerate(FITS):
                folder = train.fit_dir(cfg, config_id, seed)
                if (folder / "done.json").exists():
                    continue
                status.set(state="running", stage=f"{RUN}: {NAMES[config_id]}, complete {EPOCHS}-epoch cosine schedule", fit=f"{config_id}_s{seed}", fits_done=f"{k} of {len(FITS)}")
                done = train.run_fit(cfg, config_id, seed, budgets[config_id], status=status, watchdog=watchdog, context=context, fit_position=(k + 1, len(FITS)))
                core.log(f"{NAMES[config_id]} ({config_id}_s{seed}): finished, final val IR-AP {done['final_val']['irap']:.4f}, best {done['best']['irap']:.4f} at epoch {done['best']['epoch']}")
            status.set(state="complete", stage=None, fit=None, fits_done=f"{len(FITS)} of {len(FITS)}", update=None, epoch=None, eta_fit=None, eta_run=None)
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
