#!/usr/bin/env python
"""The matched A7 baseline of the A8 study plan: the `general` start trained on the A7 labels with the recipe of the
A8 baseline, 15 epochs, a kept checkpoint at epochs 5, 10 and 15.

    python launch/a7_matched_fits.py

This repeats the first 15 epochs of the archived fit A1_s0 (same initial weights, seed, frames, batch order, learning
rate, loss, A7 labels and masks; training is deterministic, so its validation scores at epochs 5, 10 and 15 must equal
those in the history of A1_s0). It exists because A1_s0 kept no checkpoint at epoch 15. Run folder ``<runs>/a7_matched``;
the A7 folders are linked, not written.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import flow_loss_fits as base  # noqa: E402

base.RUN = "a7_matched"
base.FITS = (("A1", 0),)
base.EPOCHS = 15
_sub_run = base.sub_run


def sub_run(cfg):
    out = _sub_run(cfg)
    out["keep_validation_checkpoints"] = True
    return out


base.sub_run = sub_run

if __name__ == "__main__":
    if "--regression" in sys.argv:
        sys.exit("use launch/flow_loss_fits.py --regression")
    sys.exit(base.main())
