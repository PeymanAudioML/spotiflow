#!/usr/bin/env python
"""Flow-loss comparison on the `general` start: cosine and geodesic flow loss against the study's L1 fit A1_s0.

    python launch/flow_loss_fits.py                 # the two fits, one after the other, each to epoch 25
    python launch/flow_loss_fits.py --only A1g      # only the named fit(s), comma separated
    python launch/flow_loss_fits.py --regression    # 200 updates of the L1 fit, compared with the record of A1_s0

Everything but the flow loss is the recipe of A1_s0: same initial weights, seed, batch order, optimizer, learning
rate at every update (the 50-epoch cosine schedule, stopped after 25 epochs), precision, data, labels, validation.
The fits live in ``<runs>/flow_loss/``; the main study's folders are only read (labels, cache, split are linked, as the
smoke test does). The main run lock is held, so the study's service cannot train at the same time.
"""

import argparse
import copy
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("TMPDIR", "/mnt/data/tmp")
os.environ.setdefault("MPLCONFIGDIR", "/mnt/data/tmp/mpl")

from bragg_spotiflow import core  # noqa: E402

RUN = "flow_loss"                         # sub-folder of <runs>; launch/film_fits.py reuses this launcher with its own
FITS = (("A1c", 0), ("A1g", 0))          # general start, Spotiflow loss with a cosine / geodesic flow term, seed 0
EPOCHS = 25


def sub_run(cfg: dict) -> dict:
    """A copy of the configuration whose run folder is ``<runs>/<RUN>`` with the data stages linked."""
    main, sub = cfg["machine"]["runs"], cfg["machine"]["runs"] / RUN
    (sub / "stages").mkdir(parents=True, exist_ok=True)
    for name in ("audit", "split", "labels", "cache", "vendor"):
        if not (sub / name).exists():
            (sub / name).symlink_to(main / name)
    out = copy.deepcopy(cfg)
    out["machine"]["runs"] = sub
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--regression", action="store_true")
    parser.add_argument("--only", default=None, help="comma-separated fit identifiers, e.g. A1g")
    args = parser.parse_args()
    fits = [f for f in FITS if args.only is None or f[0] in args.only.split(",")]
    if not fits:
        parser.error(f"--only names none of {[f[0] for f in FITS]}")
    main_cfg = core.load_config("ec2")
    budget = core.read_json(main_cfg["machine"]["runs"] / "benchmark" / "budget.json")      # the frozen budget of the study
    cfg = sub_run(main_cfg)
    with core.run_lock(main_cfg):
        from bragg_spotiflow import data, train
        context = train.make_context(cfg)
        per_epoch = len(data.epoch_batches(context["train_frames"], 0, 0, int(budget["batch"])))
        assert per_epoch == budget["updates_per_epoch"], (per_epoch, budget)
        if args.regression:
            import shutil
            folder = cfg["machine"]["runs"] / "regression_A1_s0"
            shutil.rmtree(folder, ignore_errors=True)
            train.run_fit(cfg, "A1", 0, budget, context=context, folder=folder, stop_after_update=200)
            new = core.read_json(folder / "history.json")["train"][0]
            old = core.read_json(main_cfg["machine"]["runs"] / "fits" / "A1_s0" / "history.json")["train"][0]
            keys = [k for k in old if k != "s_per_update"]
            diff = {k: abs(new[k] - old[k]) for k in keys}
            init_same = core.read_json(folder / "init.json")["init_state_sha256"] == \
                core.read_json(main_cfg["machine"]["runs"] / "fits" / "A1_s0" / "init.json")["init_state_sha256"]
            result = {"updates": 200, "new": {k: new[k] for k in keys}, "A1_s0": {k: old[k] for k in keys}, "largest_difference": max(diff.values()),
                      "identical": all(new[k] == old[k] for k in keys), "same_initial_state": init_same, "keys_equal": set(new) == set(old),
                      "commit": core.git_commit(), "time": core.utc_now()}
            core.write_json(cfg["machine"]["runs"] / "regression_l1.json", result)
            shutil.rmtree(folder, ignore_errors=True)
            core.log(f"L1 regression: identical {result['identical']}, largest difference {result['largest_difference']:.3g}, "
                     f"same initial state {init_same}")
            return 0 if result["identical"] and init_same else 1
        status = core.Status(cfg).start()
        watchdog = train.Watchdog()
        try:
            for k, (config_id, seed) in enumerate(fits):
                folder = train.fit_dir(cfg, config_id, seed)
                marker = folder / f"stopped_epoch_{EPOCHS}.json"
                if marker.exists():
                    continue
                status.set(state="running", stage=f"{RUN} fits, stop at epoch {EPOCHS}", fit=f"{config_id}_s{seed}",
                           fits_done=f"{k} of {len(fits)}")
                result = train.run_fit(cfg, config_id, seed, budget, status=status, watchdog=watchdog, context=context,
                                       stop_after_update=EPOCHS * per_epoch, fit_position=(k + 1, len(fits)))
                history = core.read_json(folder / "history.json")
                best = max(history["val"], key=lambda v: (v["irap"], -v["epoch"]))
                core.write_json(marker, {"fit": [config_id, seed], **result, "epochs_trained": EPOCHS,
                                         "schedule": f"cosine over {budget['epochs']} epochs, stopped after {EPOCHS}",
                                         "best": {"irap": best["irap"], "epoch": best["epoch"], "ap": best["ap"]},
                                         "final_val": history["val"][-1], "commit": core.git_commit(), "time": core.utc_now()})
                core.log(f"fit {config_id}_s{seed}: stopped after epoch {EPOCHS} as planned, best val IR-AP {best['irap']:.4f} at epoch {best['epoch']}")
            status.set(state="complete", stage=None, fit=None, fits_done=f"{len(fits)} of {len(fits)}", update=None, epoch=None,
                       eta_fit=None, eta_run=None)
            return 0
        except Exception:
            import traceback
            status.set(state="failed", last_error=traceback.format_exc()[-1500:])
            raise
        finally:
            status.stop()


if __name__ == "__main__":
    sys.exit(main())
