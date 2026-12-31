#!/usr/bin/env python
"""Is the slow overfit of HRFormer-S with one frame per part due to the one-frame parts or to the size of the network?

    python launch/a8hrfs_parts_diagnostic.py

The pre-fit check of 31 December 2026 recovered 46% of the peaks of 8 training frames after 200 updates with
HRFormer-S and 8 parts of 1 frame; HRFormer-T with 4 parts of 2 frames had recovered 91% (check of run a8hrf). This
script repeats the test of that check with HRFormer-T (``C1hf``) and 8 parts of 1 frame: the same 8 frames, the same
200 updates at the learning rate of the start of a fit. Near 91%: the parts are not the cause. Far below: they are.
Writes ``<runs>/a8hrfs/parts_diagnostic.json``. GPU, about 12 minutes; takes the run lock.
"""
import copy
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import a8hrfs_fits as launcher  # noqa: E402
from bragg_spotiflow import core, data, metrics, train  # noqa: E402
from bragg_spotiflow import film as F  # noqa: E402
from bragg_spotiflow import model as M  # noqa: E402

FIT = "C1hf"
main_cfg, cfg, _, budgets = launcher.configuration()
budget, runs, device = budgets["C1hwf"], cfg["machine"]["runs"], torch.device("cuda")
used = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).decode().split()[0])
if used > 500:
    print(f"the GPU is in use by another process ({used} MiB); not starting", file=sys.stderr)
    sys.exit(75)

with core.run_lock(main_cfg):
    ctx = train.make_context(cfg)
    dataset, train_frames = ctx["dataset"], np.asarray(ctx["train_frames"])
    kw = {"pos_weight": float(cfg["loss"]["pos_weight"]), "positive_threshold": float(cfg["loss"]["positive_threshold"])}
    alpha = dataset.alpha[train_frames]
    picks = np.sort(np.concatenate([train_frames[alpha == a][np.linspace(0, (alpha == a).sum() - 1, n).astype(int)] for a, n in ((1.0, 3), (2.0, 3), (4.0, 2))]))
    small = copy.deepcopy(cfg)
    small["train"]["validate_every"] = 25
    small["keep_validation_checkpoints"] = False
    folder = runs / "checks" / f"parts_diagnostic_{FIT}"
    shutil.rmtree(folder, ignore_errors=True)
    updates = int(budget["updates_per_fit"])
    b8 = dict(budget, batch=8, epochs=updates, accumulate=8, updates_per_epoch=1, updates_per_fit=updates)
    tick = time.time()
    train.run_fit(small, FIT, 0, b8, context=ctx, folder=folder, train_frames=picks, val_frames=picks, stop_after_update=200)
    hist = core.read_json(folder / "history.json")["val"]
    net = M.build_model(FIT, 0).to(device)
    net.load_state_dict(train.load_checkpoint(folder)["model"])
    pred, _ = train.predict(cfg, net, picks, dataset, device, batch=int(budget["val_batch"]))
    s = metrics.score(pred, picks, ctx["group_index"][picks], ctx["n_groups"], ctx["centres"], radius=float(cfg["decode"]["match_radius_px"]), unresolved=ctx["unresolved"])
    top = np.argsort(-s.pred["score"].astype(np.float64), kind="stable")[:len(s.ref_frame)]
    hit = s.pred_ref[top] >= 0
    bo = data.unpack(next(iter(data.loader(dataset, [picks], 0))), device)
    modes = {}
    with torch.no_grad():
        for mode in ("evaluation", "training"):
            net.train(mode == "training")
            modes[mode] = sum(float(train.part_terms(M.spotiflow_loss(F.forward(net, p["img"], dataset, p["frame"]), p, **kw), p, bo)["loss"]) for p in train.split_parts(bo, 8))
    out = {"fit": FIT, "parts": [1] * 8, "frames": picks.tolist(), "seconds": time.time() - tick, "irap_by_update": {str(h["update"]): h["irap"] for h in hist}, "loss_by_update": {str(h["update"]): h["loss_loss"] for h in hist},
           "labelled_peaks": int(len(s.ref_frame)), "recall_with_as_many_detections_as_peaks": float(hit.sum() / len(s.ref_frame)), "median_position_error_px": float(np.median(s.pred_distance[top][hit])) if hit.any() else None,
           "loss_evaluation_mode": modes["evaluation"], "loss_training_mode": modes["training"], "commit": core.git_commit(), "time": core.utc_now()}
    del net
    shutil.rmtree(folder, ignore_errors=True)
    core.write_json(runs / "parts_diagnostic.json", out)
    print(f"HRFormer-T, 8 parts of 1 frame: {100 * out['recall_with_as_many_detections_as_peaks']:.0f}% of {out['labelled_peaks']} peaks, median error {out['median_position_error_px']:.2f} px; "
          f"IR-AP by update {dict((k, round(v, 3)) for k, v in out['irap_by_update'].items())}; loss evaluation mode {modes['evaluation']:.3f}, training mode {modes['training']:.3f}")
