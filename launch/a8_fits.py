#!/usr/bin/env python
"""Fits on the A8 labels (Peyman's study plan of 25 December 2026).

    python launch/a8_fits.py                 # A8_general_s0: the unconditioned `general` start on A8, 15 epochs

The recipe is the one of A1_s0 (launch/flow_loss_fits.py, whose launcher is reused): same initial weights, seed, frame
ids and batch order, optimizer, learning rate at every update (the study's 50-epoch cosine schedule, stopped after epoch
15), loss, no augmentation. Different: the labels (A8 peaks), the loss mask (2 px around unresolved sites), three-class
scoring in validation, 2 px suppression in the decoder, and a kept checkpoint at epochs 5, 10 and 15.
Fit identifier ``A1`` inside the run folder ``<runs>/a8`` = run ``A8_general_s0`` of the plan. No fallback to A7.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import flow_loss_fits as base  # noqa: E402

from bragg_spotiflow import a8  # noqa: E402

base.RUN = a8.RUN
base.FITS = (("A1", 0),)
base.EPOCHS = 15
base.sub_run = a8.config

if __name__ == "__main__":
    if "--regression" in sys.argv:
        sys.exit("--regression belongs to the A7 launchers")
    sys.exit(base.main())
