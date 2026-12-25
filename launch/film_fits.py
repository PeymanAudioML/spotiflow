#!/usr/bin/env python
"""FiLM conditioning on the `general` start, compared with the study's fit A1_s0 (no FiLM).

    python launch/film_fits.py                 # A1f_s0: FiLM at every backbone level, true metadata, to epoch 25
    python launch/film_fits.py --only A1x      # the shuffled-metadata control (not run unless asked)
    python launch/film_fits.py --regression    # 200 updates of the plain L1 fit, compared with the record of A1_s0

Everything but the FiLM wrapper is the recipe of A1_s0 (see launch/flow_loss_fits.py, whose launcher is reused): same
initial Spotiflow weights, seed, batch order, optimizer, learning rate at every update, L1 flow loss, data, labels.
The FiLM heads start at zero, so the model equals A1_s0's initial model at the first update. Outputs: ``<runs>/film/``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import flow_loss_fits as base  # noqa: E402

base.RUN = "film"
base.FITS = (("A1f", 0), ("A1x", 0))

if __name__ == "__main__":
    if "--only" not in sys.argv and "--regression" not in sys.argv:
        sys.argv += ["--only", "A1f"]          # the control runs only when named
    sys.exit(base.main())
