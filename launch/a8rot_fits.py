#!/usr/bin/env python
"""FiLM with the true radius, trained with turns of arbitrary angle about the direct beam (Peyman, 27 December 2026).

    python launch/a8rot_rawcache.py     # once: raw training frames as a memory map
    python launch/a8rot_fits.py

    A1fr  A8_film_all_rot_s0   FiLM at the 27 backbone sites, the frame's own radius; every training frame mirrored with
                               probability 1/2 and turned about pixel (128, 128): a multiple of 90 degrees with probability
                               0.2, otherwise uniform in [0, 360) degrees (generator seeded by (20261228, seed, epoch, frame));
                               targets rebuilt from the turned A8 positions (rotation.py)

Everything else equals ``A8_film_all_s0`` of the conditioning study (run folder ``a8c15``): start from the `general`
checkpoint, A8 labels and loss masks, frame ids and batch order (seed 0), batch 16, AdamW (weight decay 0.01), float32,
loss weights, the complete 15-epoch cosine schedule from 1e-4 to 1e-6, validation after every epoch on the untransformed
validation frames with 2 px suppression and the three-class A8 scorer, a kept checkpoint per epoch. The comparison is
with ``a8c15/fits/A1f_s0`` and ``a8aug/fits/A1fa_s0``. Run folder ``<runs>/a8rot``. No fallback to A7.
"""
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("TMPDIR", "/mnt/data/tmp")
os.environ.setdefault("MPLCONFIGDIR", "/mnt/data/tmp/mpl")

from bragg_spotiflow import a8, core  # noqa: E402

RUN = "a8rot"
EPOCHS = 15
FITS = (("A1fr", 0),)
NAMES = {"A1fr": "A8_film_all_rot_s0"}


def configuration():
    """Main configuration, the configuration of this run, and its budget (the study's frozen budget with 15 epochs)."""
    main_cfg = core.load_config("ec2")
    cfg = a8.config(main_cfg, run=RUN)
    cfg["train"]["validate_every"] = 1
    frozen = core.read_json(main_cfg["machine"]["runs"] / "benchmark" / "budget.json")
    budget = dict(frozen, epochs=EPOCHS, updates_per_fit=int(frozen["updates_per_epoch"]) * EPOCHS)
    return main_cfg, cfg, budget


def main() -> int:
    main_cfg, cfg, budget = configuration()
    with core.run_lock(main_cfg):
        from bragg_spotiflow import data, rotation, train
        raw_path, _ = rotation.raw_cache_paths(cfg)
        if not raw_path.exists():
            raise core.StopAndAsk(f"The raw training frames are missing ({raw_path}). Run launch/a8rot_rawcache.py.")
        context = train.make_context(cfg)
        per_epoch = len(data.epoch_batches(context["train_frames"], 0, 0, int(budget["batch"])))
        assert per_epoch == budget["updates_per_epoch"], (per_epoch, budget)
        core.write_json(cfg["machine"]["runs"] / "run.json", {"run": RUN, "fits": NAMES, "budget": budget, "labels": a8.labels_info(cfg)["version"],
                                                              "labels_digest": a8.labels_info(cfg)["digest"], "schedule": f"cosine from {cfg['train']['lr']} to {cfg['train']['lr_min']} over {EPOCHS} epochs "
                                                              f"({budget['updates_per_fit']} updates)", "validate_every": 1, "suppression_px": cfg["decode"]["nms_radius_px"],
                                                              "rotation": rotation.info(), "compared_with": ["a8c15/fits/A1f_s0", "a8aug/fits/A1fa_s0"], "commit": core.git_commit(), "time": core.utc_now()})
        status = core.Status(cfg).start()
        watchdog = train.Watchdog()
        try:
            for k, (config_id, seed) in enumerate(FITS):
                folder = train.fit_dir(cfg, config_id, seed)
                if (folder / "done.json").exists():
                    continue
                status.set(state="running", stage=f"{RUN}: {NAMES[config_id]}, complete {EPOCHS}-epoch cosine schedule", fit=f"{config_id}_s{seed}", fits_done=f"{k} of {len(FITS)}")
                done = train.run_fit(cfg, config_id, seed, budget, status=status, watchdog=watchdog, context=context, fit_position=(k + 1, len(FITS)))
                core.log(f"{NAMES[config_id]} ({config_id}_s{seed}): finished, final val IR-AP {done['final_val']['irap']:.4f}, best {done['best']['irap']:.4f} at epoch {done['best']['epoch']}")
            status.set(state="complete", stage=None, fit=None, fits_done=f"{len(FITS)} of {len(FITS)}", update=None, epoch=None, eta_fit=None, eta_run=None)
            return 0
        except Exception:
            status.set(state="failed", last_error=traceback.format_exc()[-1500:])
            raise
        finally:
            status.stop()


if __name__ == "__main__":
    sys.exit(main())
