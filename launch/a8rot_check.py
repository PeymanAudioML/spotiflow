#!/usr/bin/env python
"""Checks before the FiLM fit with arbitrary-angle rotation in training (GPU, about 8 minutes; takes the run lock;
training frames only).

    python launch/a8rot_check.py

1. A turn of 0 degrees without mirror reproduces the cached record (image, four heatmap levels, flow) and the cached
   supervision mask exactly, on 60 training frames.
2. A turn of 90 degrees: the finest heatmap and the flow equal the cached ones turned about pixel (128, 128).
3. Registration for arbitrary turns and mirrors: the cached finest heatmap, transformed as an image, has its maxima
   at the transformed label positions (isolated peaks, centroid within 0.2 px).
4. Supervision under random draws: share of supervised pixels, and of in-frame centres on an unsupervised pixel.
5. Draws: reproducible, 20% exact quarter turns, half mirrored, angles uniform.
6. First training batch through the rotated dataset: finite loss at the start; frames keep their radius.
7. Deterministic restart: 240 updates in one go equal 120 updates, a stop, and a resumed 120 updates (state hash);
   rotation recorded in init.json; same initial state as A8_film_all_s0; speed of the first 200 updates.
Writes ``<runs>/a8rot/check.json``; exit status 1 if a check fails.
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import a8rot_fits as launcher  # noqa: E402
from bragg_spotiflow import cache, core, data, train  # noqa: E402
from bragg_spotiflow import film as F  # noqa: E402
from bragg_spotiflow import model as M  # noqa: E402
from bragg_spotiflow import rotation as R  # noqa: E402

main_cfg, cfg, budget = launcher.configuration()
runs = cfg["machine"]["runs"]
device = torch.device("cuda")
ok, out = {}, {"budget": budget}


def check(name, condition, detail=""):
    ok[name] = bool(condition)
    print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f"  ({detail})" if detail != "" else ""), flush=True)


with core.run_lock(main_cfg):
    ctx = train.make_context(cfg)
    dataset = ctx["dataset"]
    train_frames = np.asarray(ctx["train_frames"])
    rot = R.RotatedFrameDataset(cfg, ctx["manifest"], ctx["centres"], ctx["unresolved"], 0)
    alpha = dataset.alpha[train_frames]
    picks = np.concatenate([train_frames[alpha == a][np.linspace(0, (alpha == a).sum() - 1, 20).astype(int)] for a in (1.0, 2.0, 4.0)])
    part = lambda rec, name: rec[cache.SLICES[name][0]].reshape(cache.SLICES[name][1])                     # noqa: E731

    same_rec = same_valid = True
    for f in picks:
        item = dataset[int(f)]
        rec, valid = rot.sample(int(f), 0.0, False)
        same_rec &= bool(np.array_equal(rec, item["rec"].numpy()))
        same_valid &= bool(np.array_equal(valid, item["valid"].numpy().astype(bool)))
    check("a turn of 0 degrees reproduces the cached record and the cached supervision mask exactly (60 training frames)", same_rec and same_valid, f"records {same_rec}, masks {same_valid}")

    rr, cc = np.mgrid[1:256, 0:256]
    worst_h = worst_f = 0.0
    for f in picks[::3]:
        old = dataset[int(f)]["rec"].numpy()
        rec, _ = rot.sample(int(f), 90.0, False)
        h_old, f_old = part(old, "hm0").astype(np.float32), part(old, "flow").astype(np.float32)
        h_new, f_new = part(rec, "hm0").astype(np.float32), part(rec, "flow").astype(np.float32)
        worst_h = max(worst_h, float(np.abs(h_new[rr, cc] - h_old[cc, 256 - rr]).max()))                    # new[r', c'] = old[c', 256 - r']
        want = np.stack([f_old[0][cc, 256 - rr], -f_old[2][cc, 256 - rr], f_old[1][cc, 256 - rr]])           # vector (y, x) -> (-x, y)
        near = h_new[rr, cc] >= 0.5
        worst_f = max(worst_f, float(np.abs(f_new[:, rr, cc] - want)[:, near].max()))
    out["quarter_turn"] = {"max_abs_heatmap_difference": worst_h, "max_abs_flow_difference_near_centres": worst_f}
    check("a turn of 90 degrees: finest heatmap and flow equal the cached ones turned about pixel (128, 128)", worst_h <= 5e-4 and worst_f <= 1e-3, f"heatmap {worst_h:.1e}, flow {worst_f:.1e}")

    reg = {}
    for degrees, mirror in ((17.0, False), (143.0, True), (301.5, False), (45.0, True)):
        off = []
        for f in picks[::4]:
            peaks, _ = rot.positions(int(f))
            iso = (cKDTree(peaks).query(peaks, k=2)[0][:, 1] > 8.0) & (np.hypot(peaks[:, 0] - 128, peaks[:, 1] - 128) <= 115)
            if iso.sum() < 3:
                continue
            hm = R.transform_image(part(dataset[int(f)]["rec"].numpy(), "hm0").astype(np.float64), degrees, mirror)
            for q in R.transform_points(peaks[iso], degrees, mirror):
                r0, c0 = int(round(q[0])), int(round(q[1]))
                w = hm[r0 - 3:r0 + 4, c0 - 3:c0 + 4]
                yy, xx = np.mgrid[r0 - 3:r0 + 4, c0 - 3:c0 + 4]
                off.append(np.hypot((w * yy).sum() / w.sum() - q[0], (w * xx).sum() / w.sum() - q[1]))
        off = np.array(off)
        reg[f"{degrees:g} deg{', mirrored' if mirror else ''}"] = {"peaks": int(len(off)), "median_px": float(np.median(off)), "p95_px": float(np.percentile(off, 95))}
    out["registration"] = reg
    check("arbitrary turns and mirrors: the turned heatmap has its maxima at the turned label positions (within 0.2 px)", all(v["p95_px"] < 0.2 for v in reg.values()),
          "; ".join(f"{k}: 95th percentile {v['p95_px']:.3f} px ({v['peaks']} peaks)" for k, v in reg.items()))

    sup, lost, total, kept_share = [], 0, 0, []
    for k, f in enumerate(picks):
        degrees, mirror = R.draw(0, k % 5, int(f))
        rec, valid = rot.sample(int(f), degrees, mirror)
        peaks, _ = rot.positions(int(f))
        q = R.transform_points(peaks, degrees, mirror)
        inside = (q.min(1) >= 2) & (q.max(1) <= 253)
        r, c = np.rint(q[inside, 0]).astype(int), np.rint(q[inside, 1]).astype(int)
        v = torch.from_numpy(valid)
        for lv in range(cache.LEVELS):
            level = Fn.max_pool2d(v[None, None].float(), 2**lv)[0, 0].bool().numpy()
            lost += int((~level[r // 2**lv, c // 2**lv]).sum()) if lv == 0 else 0
        total += int(inside.sum())
        sup.append(float(valid.mean()) / float(dataset[int(f)]["valid"].numpy().mean()))
        kept_share.append(float(inside.mean()))
    out["supervision"] = {"supervised_pixels_relative_to_unturned_mean": float(np.mean(sup)), "supervised_pixels_relative_min": float(np.min(sup)), "labelled_peaks_kept_in_frame_mean": float(np.mean(kept_share)),
                          "in_frame_centres": total, "in_frame_centres_on_unsupervised_pixel": lost}
    check("random draws: under 1% of the in-frame centres lie on an unsupervised pixel", lost <= 0.01 * total, f"{lost} of {total}; supervised area {100 * np.mean(sup):.0f}% of the unturned frame on average, {100 * np.mean(kept_share):.0f}% of the peaks stay in the frame")

    draws = [R.draw(0, e, int(f)) for e in range(2) for f in train_frames[:10000]]
    ang, mir = np.array([a for a, _ in draws]), np.array([m for _, m in draws])
    exact = np.isin(ang, (0.0, 90.0, 180.0, 270.0))
    counts = np.histogram(ang[~exact], bins=12, range=(0, 360))[0]
    out["draws"] = {"exact_share": float(exact.mean()), "mirror_share": float(mir.mean()), "identity_share": float(((ang == 0.0) & ~mir).mean()), "angle_bin_counts": counts.tolist()}
    check("draws: reproducible, 20% exact quarter turns, half mirrored, angles uniform", R.draw(0, 1, 77) == R.draw(0, 1, 77) and 0.19 < exact.mean() < 0.21 and 0.49 < mir.mean() < 0.51 and counts.min() > 0.93 * counts.mean(),
          f"exact {exact.mean():.3f}, mirrored {mir.mean():.3f}, unturned and unmirrored {((ang == 0.0) & ~mir).mean():.3f}")

    first = data.epoch_batches(train_frames, 0, 0, 16)[0]
    rot.epoch = 0
    b = data.unpack(next(iter(data.loader(dataset, [first], 0))), device)
    br = data.unpack(next(iter(data.loader(rot, [first], 0))), device)
    net = M.build_model("A1fr", 0).to(device)
    net.fit_normalization(dataset.alpha[train_frames])
    net.eval()
    kw = {"pos_weight": float(cfg["loss"]["pos_weight"]), "positive_threshold": float(cfg["loss"]["positive_threshold"])}
    with torch.no_grad():
        plain = M.spotiflow_loss(F.forward(net, b["img"], dataset, b["frame"]), b, **kw)
        turned = M.spotiflow_loss(F.forward(net, br["img"], dataset, br["frame"]), br, **kw)
    net.train()
    out["first_batch"] = {"draws": [list(R.draw(0, 0, int(f))) for f in first], "loss_plain": {k: float(plain[k]) for k in ("loss", "heatmap_lv0", "flow")}, "loss_rotated": {k: float(turned[k]) for k in ("loss", "heatmap_lv0", "flow")},
                          "valid_pixels_plain": int(b["valid"].sum()), "valid_pixels_rotated": int(br["valid"].sum())}
    check("first training batch, rotated: finite loss at the start, between half and twice the loss without rotation; frames in the same order with their own radius",
          bool(torch.isfinite(turned["loss"])) and 0.5 < float(turned["loss"] / plain["loss"]) < 2.0 and list(map(int, br["frame"])) == list(map(int, b["frame"]))
          and F.alpha_for(net, dataset, [int(f) for f in br["frame"]]) == [float(dataset.alpha[int(f)]) for f in first], f"{float(turned['loss']):.4f} against {float(plain['loss']):.4f}")
    del net

    folder_a, folder_b = runs / "checks" / "restart_a", runs / "checks" / "restart_b"
    for f in (folder_a, folder_b):
        shutil.rmtree(f, ignore_errors=True)
    train.run_fit(cfg, "A1fr", 0, budget, context=ctx, folder=folder_a, stop_after_update=120)
    resumed = train.run_fit(cfg, "A1fr", 0, budget, context=ctx, folder=folder_a, stop_after_update=240)
    straight = train.run_fit(cfg, "A1fr", 0, budget, context=ctx, folder=folder_b, stop_after_update=240)
    init = core.read_json(folder_b / "init.json")
    hist = core.read_json(folder_b / "history.json")["train"][0]
    reference = core.read_json(main_cfg["machine"]["runs"] / "a8c15" / "fits" / "A1f_s0" / "history.json")["train"][0]
    out["restart"] = {"resumed_sha256": resumed["state_sha256"], "uninterrupted_sha256": straight["state_sha256"], "init": {k: init.get(k) for k in ("rotation", "init_state_sha256", "parameters")},
                      "first_200_updates": {k: hist[k] for k in ("loss", "heatmap_lv0", "flow", "lr", "s_per_update")}, "first_200_updates_of_A1f_s0": {k: reference[k] for k in ("loss", "heatmap_lv0", "flow", "lr", "s_per_update")},
                      "projected_hours_for_25245_updates": hist["s_per_update"] * 25245 / 3600}
    check("rotated fit: resumed at update 120 equals uninterrupted at update 240 (state hash)", resumed["state_sha256"] == straight["state_sha256"], straight["state_sha256"][:12])
    check("rotation recorded in init.json; same initial state as A8_film_all_s0", init.get("rotation", {}).get("stream") == [R.ROT_STREAM, "seed", "epoch", "frame"]
          and init["init_state_sha256"] == core.read_json(main_cfg["machine"]["runs"] / "a8c15" / "fits" / "A1f_s0" / "init.json")["init_state_sha256"], init["init_state_sha256"][:12])
    check("first 200 updates: loss finite; speed under 0.9 s per update", np.isfinite(hist["loss"]) and hist["s_per_update"] < 0.9,
          f"loss {hist['loss']:.4f} (A8_film_all_s0: {reference['loss']:.4f}); {hist['s_per_update']:.3f} s per update, {hist['s_per_update'] * 25245 / 3600:.1f} h for the fit without validation")
    for f in (folder_a, folder_b):
        shutil.rmtree(f, ignore_errors=True)

out["checks"], out["commit"], out["time"] = ok, core.git_commit(), core.utc_now()
core.write_json(runs / "check.json", out)
failed = [k for k, v in ok.items() if not v]
print(f"\n{sum(ok.values())} of {len(ok)} checks passed; failed: {failed}")
sys.exit(1 if failed else 0)
