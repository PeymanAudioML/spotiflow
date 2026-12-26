#!/usr/bin/env python
"""Primary A8 conditioning study (Peyman, 26 December 2026): four fits on the A8 labels, each started independently
from the original `general` checkpoint, with a COMPLETE 15-epoch cosine learning-rate schedule (1e-4 to 1e-6).

    python launch/a8c15_fits.py                    # all four, in this order
    python launch/a8c15_fits.py --only A1f,A1p     # some of them

    A1    A8_general_s0        unconditioned baseline
    A1f   A8_film_all_s0       FiLM at the 27 backbone sites, the frame's own radius
    A1p   A8_film_shuffle_s0   the same, training radii permuted among the training frames anew every epoch
                               (generator seeded by (20261226, seed, epoch)); validation with the true radii
    A1k   A8_film_constant_s0  the same, one constant metadata value for every image in training and validation

Everything else is identical in the four fits and equal to the earlier A8 baseline: A8 labels and loss masks, frame
ids and batch order (seed 0), batch 16, AdamW (weight decay 0.01), float32, loss weights, no augmentation, 2 px
suppression and the three-class A8 scorer in validation. Different from the earlier runs: the learning rate reaches
1e-6 at the end of epoch 15 (they followed the first 15 epochs of a 50-epoch schedule), so results of this run folder
are not to be compared with those as a controlled comparison. Validation after every epoch (it does not touch the
training state), a kept checkpoint per epoch. Run folder ``<runs>/a8c15``. No fallback to A7.
"""
import argparse
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("TMPDIR", "/mnt/data/tmp")
os.environ.setdefault("MPLCONFIGDIR", "/mnt/data/tmp/mpl")

from bragg_spotiflow import a8, core  # noqa: E402

RUN = "a8c15"
EPOCHS = 15
FITS = (("A1", 0), ("A1f", 0), ("A1p", 0), ("A1k", 0))
NAMES = {"A1": "A8_general_s0", "A1f": "A8_film_all_s0", "A1p": "A8_film_shuffle_s0", "A1k": "A8_film_constant_s0"}


def configuration():
    """Main configuration, the configuration of this run, and its budget (the study's frozen budget with 15 epochs)."""
    main_cfg = core.load_config("ec2")
    cfg = a8.config(main_cfg, run=RUN)
    cfg["train"]["validate_every"] = 1
    frozen = core.read_json(main_cfg["machine"]["runs"] / "benchmark" / "budget.json")
    budget = dict(frozen, epochs=EPOCHS, updates_per_fit=int(frozen["updates_per_epoch"]) * EPOCHS)
    return main_cfg, cfg, budget


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", default=None, help="comma-separated fit identifiers, e.g. A1f,A1p")
    args = parser.parse_args()
    fits = [f for f in FITS if args.only is None or f[0] in args.only.split(",")]
    if not fits:
        parser.error(f"--only names none of {[f[0] for f in FITS]}")
    main_cfg, cfg, budget = configuration()
    with core.run_lock(main_cfg):
        from bragg_spotiflow import data, train
        context = train.make_context(cfg)
        per_epoch = len(data.epoch_batches(context["train_frames"], 0, 0, int(budget["batch"])))
        assert per_epoch == budget["updates_per_epoch"], (per_epoch, budget)
        core.write_json(cfg["machine"]["runs"] / "run.json", {"run": RUN, "fits": NAMES, "budget": budget, "labels": a8.labels_info(cfg)["version"],
                                                              "labels_digest": a8.labels_info(cfg)["digest"], "schedule": f"cosine from {cfg['train']['lr']} to {cfg['train']['lr_min']} over {EPOCHS} epochs "
                                                              f"({budget['updates_per_fit']} updates)", "validate_every": 1, "suppression_px": cfg["decode"]["nms_radius_px"],
                                                              "commit": core.git_commit(), "time": core.utc_now()})
        status = core.Status(cfg).start()
        watchdog = train.Watchdog()
        try:
            for k, (config_id, seed) in enumerate(fits):
                folder = train.fit_dir(cfg, config_id, seed)
                if (folder / "done.json").exists():
                    continue
                status.set(state="running", stage=f"{RUN}: {NAMES[config_id]}, complete {EPOCHS}-epoch cosine schedule", fit=f"{config_id}_s{seed}", fits_done=f"{k} of {len(fits)}")
                done = train.run_fit(cfg, config_id, seed, budget, status=status, watchdog=watchdog, context=context, fit_position=(k + 1, len(fits)))
                core.log(f"{NAMES[config_id]} ({config_id}_s{seed}): finished, final val IR-AP {done['final_val']['irap']:.4f}, best {done['best']['irap']:.4f} at epoch {done['best']['epoch']}")
            status.set(state="complete", stage=None, fit=None, fits_done=f"{len(fits)} of {len(fits)}", update=None, epoch=None, eta_fit=None, eta_run=None)
            return 0
        except Exception:
            status.set(state="failed", last_error=traceback.format_exc()[-1500:])
            raise
        finally:
            status.stop()


if __name__ == "__main__":
    sys.exit(main())
