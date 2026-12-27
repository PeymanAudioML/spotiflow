#!/usr/bin/env python
"""Checks before the FiLM fit with flips and quarter turns in training (GPU, about 7 minutes; takes the run lock;
training frames only).

    python launch/a8aug_check.py

1. Targets: for 24 training frames (8 per angle) and each of the 8 operations, the transformed cached heatmaps of all
   four levels equal the targets built from the transformed A8 centres, and the transformed flow equals theirs within
   1.18 px of a centre (where the flow is decoded).
2. Supervision: every transformed centre lies on a supervised pixel of the transformed mask at every level.
3. Batch: the first training batch after augmentation gives a finite loss at the start, of the size of the loss
   without augmentation; the frames keep their own radius.
4. Deterministic restart: 240 updates in one go equal 120 updates, a stop, and a resumed 120 updates (state hash); the
   augmentation is recorded in init.json.
Writes ``<runs>/a8aug/check.json``; exit status 1 if a check fails.
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

import a8aug_fits as launcher  # noqa: E402
from bragg_spotiflow import augment as A  # noqa: E402
from bragg_spotiflow import cache, core, data, labels, train  # noqa: E402
from bragg_spotiflow import film as F  # noqa: E402
from bragg_spotiflow import model as M  # noqa: E402

main_cfg, cfg, budget = launcher.configuration()
runs = cfg["machine"]["runs"]
device = torch.device("cuda")
ok, out = {}, {"budget": budget}


def check(name, condition, detail=""):
    ok[name] = bool(condition)
    print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f"  ({detail})" if detail != "" else ""), flush=True)


with core.run_lock(main_cfg):
    ctx = train.make_context(cfg)
    dataset, centres = ctx["dataset"], ctx["centres"]
    train_frames = np.asarray(ctx["train_frames"])
    sigma = float(cfg["targets"]["sigma"])
    alpha = dataset.alpha[train_frames]
    picks = np.concatenate([train_frames[alpha == a][np.linspace(0, (alpha == a).sum() - 1, 8).astype(int)] for a in (1.0, 2.0, 4.0)])
    worst_heat, worst_flow, tie_share, lost, n_centres = [0.0] * cache.LEVELS, 0.0, 0.0, 0, 0
    for frame in picks:
        item = dataset[int(frame)]
        b = data.unpack({"rec": item["rec"][None], "valid": item["valid"][None], "frame": [int(frame)]}, "cpu")
        pts = labels.frame_centres(centres, int(frame))[:, :2]
        for op in range(len(A.OPS)):
            moved = A.transform_points(pts, op)
            ref = cache.build_targets(moved.astype(np.float32), sigma)
            for lv in range(cache.LEVELS):
                want = torch.from_numpy(np.asarray(ref[f"hm{lv}"]).astype(np.float16).astype(np.float32))
                worst_heat[lv] = max(worst_heat[lv], float((A.transform_map(b["heatmaps"][lv][0, 0], op) - want).abs().max()))
            want_flow = torch.from_numpy(np.asarray(ref["flow"]).astype(np.float16).astype(np.float32))
            diff = (A.transform_flow(b["flow"][0], op) - want_flow).abs().amax(0)
            near = torch.from_numpy(np.asarray(ref["hm0"]) >= 0.5)
            worst_flow = max(worst_flow, float(diff[near].max()) if near.any() else 0.0)
            tie_share = max(tie_share, float((diff > 2e-3).float().mean()))
            valid = A.transform_map(b["valid"][0, 0], op)
            r, c = np.rint(moved[:, 0]).astype(int), np.rint(moved[:, 1]).astype(int)
            for lv in range(cache.LEVELS):
                level = Fn.max_pool2d(valid[None, None].float(), 2**lv)[0, 0].bool().numpy()
                lost += int((~level[r // 2**lv, c // 2**lv]).sum())
            n_centres += len(moved)
    out["targets"] = {"frames": [int(f) for f in picks], "operations": len(A.OPS), "max_abs_heatmap_difference_by_level": worst_heat, "max_abs_flow_difference_near_centres": worst_flow,
                      "largest_share_of_pixels_with_another_nearest_centre": tie_share, "centres_checked": n_centres, "centres_on_unsupervised_pixel": lost}
    # float16 storage: values near 1 are spaced 4.9e-4 (heatmaps) and flow components 2.4e-4 to 4.9e-4, so one step is the tolerance
    check("cached heatmaps of all four levels, transformed, equal the targets of the transformed centres (24 frames x 8 operations)", max(worst_heat) <= 5e-4, f"largest difference {max(worst_heat):.1e}")
    check("cached flow, transformed, equals the flow of the transformed centres within 1.18 px of a centre", worst_flow <= 1e-3, f"largest difference {worst_flow:.1e}; pixels choosing another centre at most {tie_share:.1e}")
    check("every transformed centre is supervised at every level", lost == 0, f"{n_centres} centres")

    first = data.epoch_batches(train_frames, 0, 0, 16)[0]
    b = data.unpack(next(iter(data.loader(dataset, [first], 0))), device)
    ops = A.ops_for(0, 0, len(b["img"]))
    ba = A.apply(b, ops)
    net = M.build_model("A1fa", 0).to(device)
    net.fit_normalization(dataset.alpha[train_frames])
    net.eval()
    kw = {"pos_weight": float(cfg["loss"]["pos_weight"]), "positive_threshold": float(cfg["loss"]["positive_threshold"])}
    with torch.no_grad():
        plain = M.spotiflow_loss(F.forward(net, b["img"], dataset, b["frame"]), b, **kw)
        turned = M.spotiflow_loss(F.forward(net, ba["img"], dataset, ba["frame"]), ba, **kw)
    net.train()
    given = F.alpha_for(net, dataset, [int(f) for f in ba["frame"]])
    out["first_batch"] = {"operations": [int(o) for o in ops], "loss_plain": {k: float(plain[k]) for k in ("loss", "heatmap_lv0", "flow")}, "loss_augmented": {k: float(turned[k]) for k in ("loss", "heatmap_lv0", "flow")},
                          "valid_pixels_plain": int(b["valid"].sum()), "valid_pixels_augmented": int(ba["valid"].sum()), "target_mass_plain": float(b["heatmaps"][0].sum()), "target_mass_augmented": float(ba["heatmaps"][0].sum())}
    ratio = float(turned["loss"] / plain["loss"])
    check("first training batch, augmented: finite loss at the start, within 15% of the loss without augmentation", bool(torch.isfinite(turned["loss"])) and 0.85 < ratio < 1.15,
          f"{float(turned['loss']):.4f} against {float(plain['loss']):.4f}")
    check("augmentation keeps the number of supervised pixels and the target mass of the batch", int(b["valid"].sum()) == int(ba["valid"].sum()) and abs(float(b["heatmaps"][0].sum()) - float(ba["heatmaps"][0].sum())) < 1e-2 * float(b["heatmaps"][0].sum()))
    check("the frames keep their own radius", given == [float(dataset.alpha[int(f)]) for f in b["frame"]] and len(set(int(o) for o in ops)) > 1, f"{len(set(int(o) for o in ops))} different operations in the batch")
    del net

    folder_a, folder_b = runs / "checks" / "restart_a", runs / "checks" / "restart_b"
    for f in (folder_a, folder_b):
        shutil.rmtree(f, ignore_errors=True)
    train.run_fit(cfg, "A1fa", 0, budget, context=ctx, folder=folder_a, stop_after_update=120)
    resumed = train.run_fit(cfg, "A1fa", 0, budget, context=ctx, folder=folder_a, stop_after_update=240)
    straight = train.run_fit(cfg, "A1fa", 0, budget, context=ctx, folder=folder_b, stop_after_update=240)
    init = core.read_json(folder_b / "init.json")
    hist = core.read_json(folder_b / "history.json")["train"][0]
    reference = core.read_json(main_cfg["machine"]["runs"] / "a8c15" / "fits" / "A1f_s0" / "history.json")["train"][0]
    out["restart"] = {"resumed_sha256": resumed["state_sha256"], "uninterrupted_sha256": straight["state_sha256"], "init": {k: init.get(k) for k in ("augmentation", "init_state_sha256", "parameters")},
                      "first_200_updates": {k: hist[k] for k in ("loss", "heatmap_lv0", "flow", "lr", "s_per_update")}, "first_200_updates_of_A1f_s0_without_augmentation": {k: reference[k] for k in ("loss", "heatmap_lv0", "flow", "lr", "s_per_update")}}
    check("augmented fit: resumed at update 120 equals uninterrupted at update 240 (state hash)", resumed["state_sha256"] == straight["state_sha256"], straight["state_sha256"][:12])
    check("augmentation recorded in init.json; same initial state as A8_film_all_s0", init.get("augmentation", {}).get("stream") == [A.AUG_STREAM, "seed", "update"]
          and init["init_state_sha256"] == core.read_json(main_cfg["machine"]["runs"] / "a8c15" / "fits" / "A1f_s0" / "init.json")["init_state_sha256"], init["init_state_sha256"][:12])
    check("first 200 updates: loss finite and below 1.5 times the loss of A8_film_all_s0 over its first 200 updates", np.isfinite(hist["loss"]) and hist["loss"] < 1.5 * reference["loss"], f"{hist['loss']:.4f} against {reference['loss']:.4f}; {hist['s_per_update']:.3f} s per update")
    for f in (folder_a, folder_b):
        shutil.rmtree(f, ignore_errors=True)

out["checks"], out["commit"], out["time"] = ok, core.git_commit(), core.utc_now()
core.write_json(runs / "check.json", out)
failed = [k for k, v in ok.items() if not v]
print(f"\n{sum(ok.values())} of {len(ok)} checks passed; failed: {failed}")
sys.exit(1 if failed else 0)
