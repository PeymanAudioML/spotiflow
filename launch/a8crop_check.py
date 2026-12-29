#!/usr/bin/env python
"""Checks before the two FiLM fits trained on crops (GPU, about 15 minutes; takes the run lock; training frames only).

    python launch/a8crop_check.py

1. Crops of real batches: image, targets of the four levels, flow and loss mask of every crop equal the same window of
   the cached frame; the coarse loss masks built from a cropped mask equal the crops of the whole-frame coarse masks;
   every A8 centre inside a crop that is supervised in the whole frame is supervised in the crop at every level.
2. Loss weighting: with the outputs of one whole-frame pass cut into the crops that tile the frame, the loss over the
   crops equals the loss of the whole frames.
3. First training batch as crops: finite loss at the start; the crops keep the radius of their frame; an update has the
   pixel count of a whole-frame update. The start loss on crops against the start loss on whole frames is recorded.
4. Deterministic restart, for each of the two fits: 240 updates in one go equal 120 updates, a stop, and a resumed 120
   updates (state hash); the crop draw is recorded in init.json; the initial state is that of A8_film_all_s0.
5. Cost: seconds per update over the first 200 updates against A8_film_all_s0, and the peak GPU memory.
Writes ``<runs>/a8crop/check.json``; exit status 1 if a check fails.
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import a8crop_fits as launcher  # noqa: E402
from bragg_spotiflow import cache, core, data, labels, train  # noqa: E402
from bragg_spotiflow import crop as C  # noqa: E402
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
    alpha = dataset.alpha[train_frames]
    picks = np.concatenate([train_frames[alpha == a][np.linspace(0, (alpha == a).sum() - 1, 8).astype(int)] for a in (1.0, 2.0, 4.0)])
    kw = {"pos_weight": float(cfg["loss"]["pos_weight"]), "positive_threshold": float(cfg["loss"]["positive_threshold"])}
    reference_init = core.read_json(main_cfg["machine"]["runs"] / "a8c15" / "fits" / "A1f_s0" / "init.json")
    reference_hist = core.read_json(main_cfg["machine"]["runs"] / "a8c15" / "fits" / "A1f_s0" / "history.json")["train"][0]

    b_cpu = data.unpack(next(iter(data.loader(dataset, [picks], 0))), "cpu")
    full_masks = M.level_masks(b_cpu["valid"], cache.LEVELS)
    for size in sorted(C.SIZES.values(), reverse=True):
        k = C.per_frame(size)
        off = C.offsets_for(0, 0, len(picks), size)
        cut = C.apply(b_cpu, off, size)
        crop_masks = M.level_masks(cut["valid"], cache.LEVELS)
        same, masks_same, lost, n_centres = True, True, 0, 0
        for i, frame in enumerate(picks):
            pts = labels.frame_centres(centres, int(frame))[:, :2]
            pr, pc = np.rint(pts[:, 0]).astype(int), np.rint(pts[:, 1]).astype(int)
            for j, (r, c) in enumerate(off[i].tolist()):
                n = i * k + j
                same &= torch.equal(cut["img"][n], b_cpu["img"][i][:, r:r + size, c:c + size]) and torch.equal(cut["flow"][n], b_cpu["flow"][i][:, r:r + size, c:c + size])
                inside = (pr >= r) & (pr < r + size) & (pc >= c) & (pc < c + size)
                n_centres += int(inside.sum())
                for lv in range(cache.LEVELS):
                    f = 2**lv
                    win = (slice(None), slice(r // f, (r + size) // f), slice(c // f, (c + size) // f))
                    same &= torch.equal(cut["heatmaps"][lv][n], b_cpu["heatmaps"][lv][i][win])
                    masks_same &= torch.equal(crop_masks[lv][n], full_masks[lv][i][win])
                    whole = full_masks[lv][i][0].numpy()[pr[inside] // f, pc[inside] // f]
                    here = crop_masks[lv][n][0].numpy()[(pr[inside] - r) // f, (pc[inside] - c) // f]
                    lost += int((whole & ~here).sum())
        out[f"crops_{size}"] = {"frames": [int(f) for f in picks], "crops": int(len(cut["img"])), "centres_inside_crops": n_centres, "supervised_in_frame_but_not_in_crop": lost,
                                "share_of_crops_touching_the_frame_edge": float(((off == 0) | (off == 256 - size)).any(-1).mean()), "info": C.info(size)}
        check(f"{size} px: image, targets of the four levels and flow of every crop equal the window of the cached frame (24 frames, {len(cut['img'])} crops)", same)
        check(f"{size} px: coarse loss masks of the crops equal the crops of the whole-frame coarse masks", masks_same)
        check(f"{size} px: every centre supervised in the frame is supervised in its crops at every level", lost == 0 and n_centres > 0, f"{n_centres} centres")

    first = data.epoch_batches(train_frames, 0, 0, int(budget["batch"]))[0]
    b = data.unpack(next(iter(data.loader(dataset, [first], 0))), device)
    net = M.build_model("A1fm", 0).to(device)
    net.fit_normalization(dataset.alpha[train_frames])
    net.eval()
    with torch.no_grad():
        whole_out = F.forward(net, b["img"], dataset, b["frame"])
        whole = M.spotiflow_loss(whole_out, b, **kw)
    out["first_batch"] = {"loss_whole_frames": {k: float(whole[k]) for k in ("loss", "heatmap_lv0", "flow")}}
    for size in sorted(C.SIZES.values(), reverse=True):
        grid = np.array([[(r, c) for r in range(0, 256, size) for c in range(0, 256, size)]] * len(b["img"]))
        pasted = C.apply({"img": b["img"], "heatmaps": whole_out["heatmaps"][:cache.LEVELS], "flow": whole_out["flow"], "valid": b["valid"], "frame": b["frame"]}, grid, size)
        tiled = M.spotiflow_loss({"heatmaps": pasted["heatmaps"], "flow": pasted["flow"]}, C.apply(b, grid, size), **kw)
        worst = max(abs(float(tiled[key]) - float(whole[key])) / max(1e-12, abs(float(whole[key]))) for key in ("loss", "heatmap_lv0", "heatmap_lv1", "heatmap_lv2", "heatmap_lv3", "flow"))
        check(f"{size} px: loss over the crops that tile the frames, with the whole-frame outputs, equals the whole-frame loss", worst < 1e-5, f"largest relative difference {worst:.1e}")
        bc = C.apply(b, C.offsets_for(0, 0, len(b["img"]), size), size)
        with torch.no_grad():
            cropped = M.spotiflow_loss(F.forward(net, bc["img"], dataset, bc["frame"]), bc, **kw)
        given = F.alpha_for(net, dataset, bc["frame"])
        out["first_batch"][f"crops_{size}"] = {"crops": int(len(bc["img"])), "pixels": int(bc["img"].numel()), "loss": {k: float(cropped[k]) for k in ("loss", "heatmap_lv0", "flow")},
                                               "valid_pixels": int(bc["valid"].sum()), "target_mass": float(bc["heatmaps"][0].sum())}
        check(f"{size} px: first training batch as crops gives a finite loss at the start, below 1.5 times the whole-frame loss", bool(torch.isfinite(cropped["loss"])) and float(cropped["loss"]) < 1.5 * float(whole["loss"]),
              f"{float(cropped['loss']):.4f} against {float(whole['loss']):.4f} on whole frames")
        check(f"{size} px: an update has the pixel count of a whole-frame update and every crop keeps the radius of its frame", bc["img"].numel() == b["img"].numel()
              and given == [float(dataset.alpha[int(f)]) for f in b["frame"] for _ in range(C.per_frame(size))], f"{len(bc['img'])} crops")
    out["first_batch"] |= {"valid_pixels_whole_frames": int(b["valid"].sum()), "target_mass_whole_frames": float(b["heatmaps"][0].sum())}
    del net, whole_out

    for config_id in ("A1fm", "A1fs"):
        size = M.crop_of(config_id)
        folder_a, folder_b = runs / "checks" / f"restart_{config_id}_a", runs / "checks" / f"restart_{config_id}_b"
        for f in (folder_a, folder_b):
            shutil.rmtree(f, ignore_errors=True)
        torch.cuda.reset_peak_memory_stats()
        train.run_fit(cfg, config_id, 0, budget, context=ctx, folder=folder_a, stop_after_update=120)
        resumed = train.run_fit(cfg, config_id, 0, budget, context=ctx, folder=folder_a, stop_after_update=240)
        straight = train.run_fit(cfg, config_id, 0, budget, context=ctx, folder=folder_b, stop_after_update=240)
        peak = torch.cuda.max_memory_allocated() / 2**30
        init = core.read_json(folder_b / "init.json")
        hist = core.read_json(folder_b / "history.json")["train"][0]
        hours = hist["s_per_update"] * budget["updates_per_fit"] / 3600
        out[f"restart_{config_id}"] = {"resumed_sha256": resumed["state_sha256"], "uninterrupted_sha256": straight["state_sha256"], "init": {k: init.get(k) for k in ("crop", "init_state_sha256", "parameters")},
                                       "first_200_updates": {k: hist[k] for k in ("loss", "heatmap_lv0", "flow", "lr", "s_per_update")},
                                       "first_200_updates_of_A1f_s0_on_whole_frames": {k: reference_hist[k] for k in ("loss", "heatmap_lv0", "flow", "lr", "s_per_update")},
                                       "peak_gpu_memory_GiB": peak, "projected_training_hours": hours}
        check(f"{config_id}: resumed at update 120 equals uninterrupted at update 240 (state hash)", resumed["state_sha256"] == straight["state_sha256"], straight["state_sha256"][:12])
        check(f"{config_id}: crop draw recorded in init.json; same initial state as A8_film_all_s0", (init.get("crop") or {}).get("crop_px") == size and init["crop"]["stream"] == [C.CROP_STREAM, "seed", "update"]
              and init["init_state_sha256"] == reference_init["init_state_sha256"], init["init_state_sha256"][:12])
        check(f"{config_id}: first 200 updates: loss finite and below 1.5 times the loss of A8_film_all_s0 over its first 200 updates", np.isfinite(hist["loss"]) and hist["loss"] < 1.5 * reference_hist["loss"],
              f"{hist['loss']:.4f} against {reference_hist['loss']:.4f}")
        check(f"{config_id}: cost within reach: under 2.5 times the seconds per update of A8_film_all_s0 and under 13 GiB of GPU memory", hist["s_per_update"] < 2.5 * reference_hist["s_per_update"] and peak < 13.0,
              f"{hist['s_per_update']:.3f} s per update against {reference_hist['s_per_update']:.3f}; about {hours:.1f} h for the fit; peak {peak:.1f} GiB")
        for f in (folder_a, folder_b):
            shutil.rmtree(f, ignore_errors=True)

out["checks"], out["commit"], out["time"] = ok, core.git_commit(), core.utc_now()
core.write_json(runs / "check.json", out)
failed = [k for k, v in ok.items() if not v]
print(f"\n{sum(ok.values())} of {len(ok)} checks passed; failed: {failed}")
sys.exit(1 if failed else 0)
