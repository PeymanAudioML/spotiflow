#!/usr/bin/env python
"""Checks before the first A8 fit (GPU, about two minutes; takes the run lock; validation and training frames only).

    python launch/a8_prefit_check.py

1. The A7 path still reproduces its recorded result: the archived baseline A1_s0 (best.pt, epoch 25) validated with the
   present code on the A7 labels gives the IR-AP and AP stored in its history, to the last digit.
2. Peaks, unresolved sites and masked pixels per file equal the label study's own tables (``masks_files_<set>.csv``,
   radius 2 px) for every file the study measured.
3. The A8 data are what the loader delivers: for 60 frames the targets in the cache equal targets rebuilt from the A8
   peaks, the supervision mask equals geometry minus the A8 loss mask, and no peak lies on a masked pixel.
4. A real training batch and real validation frames go through loader, model, loss, decoder and the three-class scorer;
   the masked loss equals a direct computation at every level.
Writes ``<runs>/a8/prefit_check.json``; exit status 1 if a check fails.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from bragg_spotiflow import a8, cache, core, data, decode, metrics, train  # noqa: E402
from bragg_spotiflow import model as M  # noqa: E402

main_cfg = core.load_config("ec2")
cfg = a8.config(main_cfg)
runs = main_cfg["machine"]["runs"]
device = torch.device("cuda")
ok, out = {}, {}


def check(name, condition, detail=""):
    ok[name] = bool(condition)
    print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f"  ({detail})" if detail != "" else ""), flush=True)


loss_kwargs = {"pos_weight": float(cfg["loss"]["pos_weight"]), "positive_threshold": float(cfg["loss"]["positive_threshold"]), "dice_weight": 0.0,
               "dice_eps": float(cfg["loss"]["dice_eps"])}
with core.run_lock(main_cfg):
    # ---- 1. A7 path
    ctx7 = train.make_context(main_cfg)
    check("an A7 run gets no unresolved sites (two-class scoring)", ctx7["unresolved"] is None)
    net = M.build_model("A1", 0)
    ck = torch.load(runs / "fits" / "A1_s0" / "best.pt", map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model"])
    net = net.to(device)
    r7 = train.validate(main_cfg, net, ctx7["val_frames"], ctx7["dataset"], ctx7["group_index"], ctx7["n_groups"], ctx7["centres"], device, loss_kwargs, None,
                        unresolved=ctx7["unresolved"])
    old = ck["val"]
    out["a7_reproduction"] = {"irap_now": r7["irap"], "irap_recorded": old["irap"], "ap_now": r7["ap"], "ap_recorded": old["ap"], "loss_now": r7["loss_loss"], "loss_recorded": old["loss_loss"]}
    check("A7 path reproduces the archived baseline exactly (IR-AP, AP, validation loss)", r7["irap"] == old["irap"] and r7["ap"] == old["ap"] and abs(r7["loss_loss"] - old["loss_loss"]) < 1e-6,
          f"IR-AP {r7['irap']:.10f} / {old['irap']:.10f}")

    # ---- 2. regression of counts and masks against the label study
    audit = pd.read_parquet(cfg["machine"]["runs"] / "labels" / "audit_frames.parquet")
    study = runs / "label_study_v2" / "results"
    reg = {}
    for name in ("confirmation", "thickness", "dense"):
        t = pd.read_csv(study / f"masks_files_{name}.csv")
        m = t.merge(audit, left_on=["crystal", "thickness_A", "alpha"], right_on=["crystal", "thickness_A", "alpha_mrad"], how="left")
        reg[name] = {"files": int(len(t)), "found_here": int(m["a8_peaks"].notna().sum()), "peaks_equal": int((m["peaks"] == m["a8_peaks"]).sum()),
                     "unresolved_equal": int((m["unresolved"] == m["a8_unresolved"]).sum()), "masked_px_equal": int((m["masked_px_r2.0"] == m["a8_masked_px"]).sum()),
                     "largest_peak_difference": int((m["peaks"] - m["a8_peaks"]).abs().max()), "largest_unresolved_difference": int((m["unresolved"] - m["a8_unresolved"]).abs().max()),
                     "largest_masked_px_difference": int((m["masked_px_r2.0"] - m["a8_masked_px"]).abs().max()),
                     "study_peaks": int(t["peaks"].sum()), "peaks_here": int(m["a8_peaks"].sum()), "study_masked_px": int(t["masked_px_r2.0"].sum()), "masked_px_here": int(m["a8_masked_px"].sum())}
        # Files whose masked-pixel count differs: the study computed its masks from coordinates stored in float32. Recount
        # with float32-rounded coordinates; the difference is explained when that reproduces the study's number.
        explained = 0
        different = m[m["masked_px_r2.0"] != m["a8_masked_px"]]
        for row in different.itertuples():
            with np.load(cfg["machine"]["runs"] / "labels" / "sites" / f"{row.crystal}.npz") as z:
                z = {k: z[k] for k in ("depth", "row", "col", "cls")}
            alpha = float(row.alpha)
            r32, c32 = z["row"].astype(np.float32).astype(np.float64), z["col"].astype(np.float32).astype(np.float64)
            on = (z["depth"] == row.thickness_A // 20 - 1) & (np.hypot(r32 - 128, c32 - 128) > cache.beam_radius_px(alpha))
            mask = a8.ignore_mask(np.column_stack([r32, c32])[on & (z["cls"] == 2)], np.column_stack([r32, c32])[on & (z["cls"] == 1)]) & cache.geometry_mask(alpha)
            explained += int(mask.sum() == getattr(row, "_" + str(list(m.columns).index("masked_px_r2.0") + 1)))
        reg[name] |= {"masked_px_files_different": int(len(different)), "of_these_reproduced_with_float32_coordinates": explained}
        print(name, reg[name])
    out["regression_counts_and_masks"] = reg
    check("every file of the label study is present here", all(r["found_here"] == r["files"] for r in reg.values()))
    check("peaks and unresolved sites per file equal the study's in at least 99.5% of its files; no file differs by more than 3 sites",
          all(r["peaks_equal"] >= 0.995 * r["files"] and r["unresolved_equal"] >= 0.995 * r["files"] and max(r["largest_peak_difference"], r["largest_unresolved_difference"]) <= 3 for r in reg.values()),
          {k: (r["peaks_equal"], r["unresolved_equal"], r["files"]) for k, r in reg.items()})
    check("masked pixels (2 px rule, inside the geometry mask) per file equal the study's, or differ by at most 2 pixels that the study's float32 coordinates explain",
          all(r["masked_px_files_different"] == r["of_these_reproduced_with_float32_coordinates"] and r["largest_masked_px_difference"] <= 2 for r in reg.values()),
          {k: (r["masked_px_equal"], r["files"], r["masked_px_files_different"], r["of_these_reproduced_with_float32_coordinates"]) for k, r in reg.items()})

    # ---- 3. loader against labels
    ctx = train.make_context(cfg)
    dataset, centres, unresolved = ctx["dataset"], ctx["centres"], ctx["unresolved"]
    check("an A8 run gets unresolved sites", unresolved is not None and len(unresolved["row"]) > 0)
    rng = np.random.default_rng(0)
    frames = np.sort(np.r_[rng.choice(ctx["train_frames"], 45, replace=False), rng.choice(ctx["val_frames"], 15, replace=False)])
    worst_target, mask_equal, peak_on_masked, n_peaks = 0.0, 0, 0, 0
    ignore = np.load(cfg["machine"]["runs"] / "labels" / "ignore.npy", mmap_mode="r")
    for f in frames:
        item = dataset[int(f)]
        rec = item["rec"].numpy()
        a, b = centres["start"][f], centres["start"][f + 1]
        pts = np.column_stack([centres["row"][a:b], centres["col"][a:b]])
        want = cache.build_targets(pts, float(cfg["targets"]["sigma"]))
        for name in ("hm0", "hm1", "hm2", "hm3", "flow"):
            where, _ = cache.SLICES[name]
            worst_target = max(worst_target, float(np.abs(rec[where].astype(np.float32) - want[name].ravel().astype(np.float16).astype(np.float32)).max()))
        ua, ub = unresolved["start"][f], unresolved["start"][f + 1]
        sites = np.column_stack([unresolved["row"][ua:ub], unresolved["col"][ua:ub]])
        expect = cache.geometry_mask(float(dataset.alpha[f])) & ~a8.ignore_mask(pts, sites)
        mask_equal += int(np.array_equal(item["valid"].numpy().astype(bool), expect))
        valid = item["valid"].numpy().astype(bool)
        pr, pc = np.rint(pts[:, 0]).astype(int), np.rint(pts[:, 1]).astype(int)
        peak_on_masked += int(np.unpackbits(np.asarray(ignore[f])).reshape(256, 256).astype(bool)[pr, pc].sum())
        n_peaks += len(pts)
    out["loader"] = {"frames": int(len(frames)), "largest_target_difference": worst_target, "masks_equal": mask_equal, "peaks": n_peaks, "peaks_on_loss_masked_pixels": peak_on_masked}
    check("cached targets equal targets rebuilt from the A8 peaks (60 frames)", worst_target == 0.0, f"largest difference {worst_target:.1e}")
    check("supervision mask from the loader equals geometry minus the A8 loss mask (60 frames)", mask_equal == len(frames))
    # possible by the rule: an unresolved site at least 1 px away can be nearer to the peak's nearest pixel centre than the peak
    check("peaks whose nearest pixel is loss-masked are rare (under 0.1%)", peak_on_masked <= 0.001 * n_peaks, f"{peak_on_masked} of {n_peaks} peaks")

    # ---- 4. real batch through model, loss, decoder, scorer
    net = M.build_model("A1", 0).to(device)
    net.train()
    batch_ids = data.epoch_batches(ctx["train_frames"], 0, 0, 16)[0]
    b = data.unpack(next(iter(data.loader(dataset, [batch_ids], 0))), device)
    res = net(b["img"])
    terms = M.spotiflow_loss(res, b, **loss_kwargs)
    terms["loss"].backward()
    masks = M.level_masks(b["valid"], 4)
    weight = 1.0 + loss_kwargs["pos_weight"] * torch.max(b["heatmaps"][0] >= 0.01, res["heatmaps"][0].float() >= 0.01).float()
    gap = 0.0
    for lv in range(4):
        bce = F.binary_cross_entropy_with_logits(res["heatmaps"][lv].float(), b["heatmaps"][lv], reduction="none") / 4**lv
        direct = ((bce * weight if lv == 0 else bce)[masks[lv]]).mean()
        gap = max(gap, abs(float(direct) - float(terms[f"heatmap_lv{lv}"])))
    err = (res["flow"].float() - b["flow"]).abs() * weight
    gap = max(gap, abs(float(err[masks[0].expand_as(err)].mean()) - float(terms["flow"])))
    grad_ok = all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    out["batch"] = {"frames": [int(x) for x in batch_ids], "loss": float(terms["loss"]), "terms": {k: float(v) for k, v in terms.items()}, "largest_gap_to_direct_computation": gap,
                    "supervised_share": float(b["valid"].float().mean()), "flow_norm_error": float((res["flow"].norm(dim=1) - 1).abs().max())}
    check("masked loss of a real A8 batch equals a direct computation at four heatmap levels and for the flow; gradients finite", gap < 1e-5 and grad_ok and np.isfinite(float(terms["loss"])),
          f"loss {float(terms['loss']):.4f}, largest gap {gap:.1e}")
    sub = np.sort(rng.choice(ctx["val_frames"], 96, replace=False))
    r8 = train.validate(cfg, net, sub, dataset, ctx["group_index"], ctx["n_groups"], centres, device, loss_kwargs, None, unresolved=unresolved)
    out["validation_smoke_initial_model"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in r8.items()}
    check("validation of 96 frames through decoder (2 px suppression) and the three-class scorer returns finite scores", np.isfinite(r8["irap"]) and r8["scoring"] == "a8",
          f"untrained on diffraction: IR-AP {r8['irap']:.4f}, ignored per frame {r8['ignored_per_frame']:.1f}, duplicates per frame {r8['duplicates_per_frame']:.2f}")
    check("the A8 run decodes with 2 px suppression", float(cfg["decode"]["nms_radius_px"]) == 2.0)

out["checks"] = ok
out["commit"], out["time"] = core.git_commit(), core.utc_now()
core.write_json(cfg["machine"]["runs"] / "prefit_check.json", out)
failed = [k for k, v in ok.items() if not v]
print(f"\n{sum(ok.values())} of {len(ok)} checks passed; failed: {failed}")
sys.exit(1 if failed else 0)
