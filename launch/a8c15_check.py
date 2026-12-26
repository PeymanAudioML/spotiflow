#!/usr/bin/env python
"""Checks before the conditioned A8 fits (GPU, about 8 minutes; takes the run lock; training and validation frames).

    python launch/a8c15_check.py

1. Schedule: the learning rate is 1e-4 at the first and 1e-6 at the last update of the 15 epochs.
2. Identity at the start on the 16 frames of the first training batch, eval and train mode: each FiLM mode (true, permuted, constant)
   gives bitwise the output of the plain model; flow of unit length.
3. Metadata reaching the model: true mode = the frames' angles; permuted mode in training = a permutation with the
   same counts per angle, the true angles in validation; constant mode = one value.
4. Deterministic restart of the permuted-metadata fit: 240 updates in one go equal 120 updates, a stop, and a resumed
   120 updates (state hash); FiLM parameters are in the optimizer and move.
Writes ``<runs>/a8c15/check.json``; exit status 1 if a check fails.
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import a8c15_fits as launcher  # noqa: E402
from bragg_spotiflow import core, data, train  # noqa: E402
from bragg_spotiflow import film as F  # noqa: E402
from bragg_spotiflow import model as M  # noqa: E402

main_cfg, cfg, budget = launcher.configuration()
runs = cfg["machine"]["runs"]
device = torch.device("cuda")
ok, out = {}, {"budget": budget}


def check(name, condition, detail=""):
    ok[name] = bool(condition)
    print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f"  ({detail})" if detail != "" else ""), flush=True)


total = budget["updates_per_fit"]
lr0, lr1 = train.learning_rate(0, total, float(cfg["train"]["lr"]), float(cfg["train"]["lr_min"])), train.learning_rate(total - 1, total, float(cfg["train"]["lr"]), float(cfg["train"]["lr_min"]))
out["learning_rate"] = {"first": lr0, "last": lr1, "epoch_5": train.learning_rate(5 * 1683, total, 1e-4, 1e-6), "epoch_10": train.learning_rate(10 * 1683, total, 1e-4, 1e-6), "updates": total}
check("complete cosine schedule: 1e-4 at the first update, 1e-6 at the last of 25,245", abs(lr0 - 1e-4) < 1e-12 and abs(lr1 - 1e-6) < 1e-9 and total == 25245, f"{lr0:.3e} -> {lr1:.6e}")
with core.run_lock(main_cfg):
    ctx = train.make_context(cfg)
    dataset = ctx["dataset"]
    train_frames, val_frames = np.asarray(ctx["train_frames"]), np.asarray(ctx["val_frames"])
    sub = np.sort(data.epoch_batches(train_frames, 0, 0, 16)[0])       # training frames: the permuted mode has no entry for others in train mode
    b = data.unpack(next(iter(data.loader(dataset, [sub], 0))), device)
    ids = [int(f) for f in b["frame"]]
    for config_id in ("A1f", "A1p", "A1k"):
        plain = M.build_model("A1", 0).to(device)                # a fresh plain model each time: a train-mode pass moves its BatchNorm statistics
        net = M.build_model(config_id, 0).to(device)
        net.fit_normalization(dataset.alpha[train_frames])
        F.begin_epoch(net, dataset, train_frames, 0)
        same, norm = True, 0.0
        for mode in (False, True):
            plain.train(mode), net.train(mode)
            with torch.no_grad():
                want, got = plain(b["img"]), F.forward(net, b["img"], dataset, ids)
            same &= torch.equal(want["flow"], got["flow"]) and all(torch.equal(p, q) for p, q in zip(want["heatmaps"], got["heatmaps"]))
            norm = max(norm, float((got["flow"].norm(dim=1) - 1).abs().max()))
        check(f"{launcher.NAMES[config_id]}: identity at the start on the 16 frames of the first training batch (eval and train mode), unit flow", same and norm < 1e-5, f"flow norm error {norm:.1e}")
        del net, plain
    # metadata reaching the model
    batch = [int(f) for f in data.epoch_batches(train_frames, 0, 0, 16)[0]]
    true = [float(dataset.alpha[f]) for f in batch]
    net = M.build_model("A1p", 0)
    net.fit_normalization(dataset.alpha[train_frames])
    net.train()
    F.begin_epoch(net, dataset, train_frames, 0)
    epoch0 = np.array([net._epoch_alpha[int(f)] for f in train_frames])
    F.begin_epoch(net, dataset, train_frames, 1)
    epoch1 = np.array([net._epoch_alpha[int(f)] for f in train_frames])
    actual = dataset.alpha[train_frames]
    out["permuted"] = {"counts_true": {f"{a:g}": int((actual == a).sum()) for a in (1.0, 2.0, 4.0)}, "counts_epoch_0": {f"{a:g}": int((epoch0 == a).sum()) for a in (1.0, 2.0, 4.0)},
                       "share_equal_to_true_epoch_0": float((epoch0 == actual).mean()), "share_equal_to_true_epoch_1": float((epoch1 == actual).mean()),
                       "share_equal_between_epochs": float((epoch0 == epoch1).mean()), "first_batch_true": true, "first_batch_given": F.alpha_for(net, dataset, batch)}
    check("permuted mode: per-angle counts unchanged, about one third of the frames keep their angle by chance, a new pairing every epoch",
          out["permuted"]["counts_true"] == out["permuted"]["counts_epoch_0"] and 0.31 < out["permuted"]["share_equal_to_true_epoch_0"] < 0.36 and 0.31 < out["permuted"]["share_equal_between_epochs"] < 0.36,
          f"equal to true {out['permuted']['share_equal_to_true_epoch_0']:.3f}, between epochs {out['permuted']['share_equal_between_epochs']:.3f}")
    net.eval()
    vids = [int(f) for f in val_frames[:16]]
    check("permuted mode: validation gets the frames' own angles", F.alpha_for(net, dataset, vids) == [float(dataset.alpha[f]) for f in vids])
    const = M.build_model("A1k", 0)
    const.fit_normalization(dataset.alpha[train_frames])
    out["constant_alpha_mrad"] = const.constant_alpha()
    check("constant mode: one value (standardized 0, the 2 mrad radius) in training and validation",
          set(F.alpha_for(const, dataset, batch)) == {const.constant_alpha()} and abs(const.constant_alpha() - 2.0) < 1e-5 and float(const.encode([const.constant_alpha()]).abs().max()) < 1e-5,
          f"{const.constant_alpha():.6f} mrad")
    full = M.build_model("A1f", 0)
    full.fit_normalization(dataset.alpha[train_frames])
    full.train()
    check("true mode: the frames' own angles in training", F.alpha_for(full, dataset, batch) == true)

    # deterministic restart of the permuted fit
    folder_a, folder_b = runs / "checks" / "restart_a", runs / "checks" / "restart_b"
    for f in (folder_a, folder_b):
        shutil.rmtree(f, ignore_errors=True)
    train.run_fit(cfg, "A1p", 0, budget, context=ctx, folder=folder_a, stop_after_update=120)
    resumed = train.run_fit(cfg, "A1p", 0, budget, context=ctx, folder=folder_a, stop_after_update=240)
    straight = train.run_fit(cfg, "A1p", 0, budget, context=ctx, folder=folder_b, stop_after_update=240)
    ck = torch.load(folder_b / "resume_0000240.pt", map_location="cpu", weights_only=False)
    heads = max(float(v.abs().max()) for k, v in ck["model"].items() if k.startswith("heads."))
    n_film = sum(1 for k in ck["model"] if k.startswith(("encoder.", "heads.")))
    states = len(ck["optimizer"]["state"])
    init = core.read_json(folder_b / "init.json")
    hist = core.read_json(folder_b / "history.json")["train"][0]
    out["restart"] = {"resumed_sha256": resumed["state_sha256"], "uninterrupted_sha256": straight["state_sha256"], "largest_head_value_after_240_updates": heads, "film_tensors": n_film,
                      "optimizer_states": states, "film_info": init.get("film"), "first_200_updates": {k: hist[k] for k in ("loss", "heatmap_lv0", "flow", "lr")}}
    check("permuted-metadata fit: resumed at update 120 equals uninterrupted at update 240 (state hash)", resumed["state_sha256"] == straight["state_sha256"], straight["state_sha256"][:12])
    check("FiLM parameters are in the checkpoint and the optimizer and have moved from zero", n_film == 58 and heads > 0 and states >= 175 + 0, f"largest head value {heads:.4f}, {states} optimizer states")
    check("permutation seed recorded in init.json", init["film"]["mode"] == "permuted" and init["film"]["permutation_stream"] == F.PERMUTATION_STREAM)
    for f in (folder_a, folder_b):
        shutil.rmtree(f, ignore_errors=True)

out["checks"], out["commit"], out["time"] = ok, core.git_commit(), core.utc_now()
core.write_json(runs / "check.json", out)
failed = [k for k, v in ok.items() if not v]
print(f"\n{sum(ok.values())} of {len(ok)} checks passed; failed: {failed}")
sys.exit(1 if failed else 0)
