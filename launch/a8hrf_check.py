#!/usr/bin/env python
"""Checks before the HRFormer fit (GPU, about 25 minutes; takes the run lock; training frames, and the validation
frames only to reproduce recorded numbers of two existing U-Net models).

    python launch/a8hrf_check.py

1. The U-Net path is unchanged: the FiLM model of the conditioning study (``a8c15/fits/A1f_s0``) and the rotation model
   (``a8rot/fits/A1fr_s0``), both at epoch 15, validated with this code, give every number recorded when they were
   trained (IR-AP, AP, loss, ignored detections per frame).
2. HRFormer at 256 x 256 on the GPU: four heatmaps, fine to coarse, and a unit-length flow; FiLM is the identity at
   the start; 76 conditioned layers.
3. Random state: building a model leaves the generators of the CPU and of the GPU as they were; the frame order and
   the rotation draws are functions of (seed, epoch, frame) and the same for both fits (hashes recorded).
4. First rotated training batch: finite loss at the start for the HRFormer model and for the U-Net control; each
   frame gets its own radius, also when the batch is passed in parts.
5. Parts: the loss of the 16-frame batch passed in 8 parts equals the loss of the whole batch (term by term), and the
   gradients of 8 parts of 2 equal those of 16 parts of 1 (evaluation mode, so the BatchNorm layers of the flow head
   are fixed). In training mode the two partitions differ only through those BatchNorm layers; that size is recorded.
6. Deterministic restart of the HRFormer fit: 12 updates in one go equal 6, a stop, and a resumed 6 (state hash);
   backbone, rotation and FiLM recorded in init.json and in the checkpoint; memory and speed of a full 16-frame step.
7. A checkpoint is read in a fresh process, the model rebuilt from what the checkpoint records and loaded strictly;
   its predictions equal those of this process.
8. Overfit: 8 fixed training frames (all three angles), no augmentation, 200 updates at the learning rate of the
   start of a fit: the loss falls and the labelled peaks of those frames are recovered at their positions. The
   U-Net from a random start runs the same test for scale.
Writes ``<runs>/a8hrf/check.json``; exit status 1 if a check fails.
"""
import copy
import hashlib
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import a8hrf_fits as launcher  # noqa: E402
from bragg_spotiflow import core, data, metrics, train  # noqa: E402
from bragg_spotiflow import film as F  # noqa: E402
from bragg_spotiflow import hrformer as H  # noqa: E402
from bragg_spotiflow import model as M  # noqa: E402
from bragg_spotiflow import rotation as R  # noqa: E402

main_cfg, cfg, budgets = launcher.configuration()
budget = budgets["C1hfr"]
runs = cfg["machine"]["runs"]
device = torch.device("cuda")
ok, out = {}, {"budgets": budgets}
import importlib.metadata  # noqa: E402
out["environment"] = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0),
                      "gpu_memory_GiB": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2), "spotiflow": importlib.metadata.version("spotiflow"), "commit": core.git_commit(),
                      "uncommitted_changes": subprocess.check_output(["git", "status", "--short"], cwd=Path(__file__).resolve().parents[1]).decode().split("\n")[:-1]}


def check(name, condition, detail=""):
    ok[name] = bool(condition)
    print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f"  ({detail})" if detail != "" else ""), flush=True)


used = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).decode().split()[0])
if used > 500:
    print(f"the GPU is in use by another process ({used} MiB); not starting", file=sys.stderr)
    sys.exit(75)

with core.run_lock(main_cfg):
    ctx = train.make_context(cfg)
    dataset, train_frames, val_frames = ctx["dataset"], np.asarray(ctx["train_frames"]), np.asarray(ctx["val_frames"])
    kw = {"pos_weight": float(cfg["loss"]["pos_weight"]), "positive_threshold": float(cfg["loss"]["positive_threshold"])}
    loss_kw = kw | {"dice_weight": 0.0, "dice_eps": float(cfg["loss"]["dice_eps"])}

    # 1. the U-Net path
    out["unet_path"] = {}
    for label, config_id, folder in (("A8_film_all_s0", "A1f", main_cfg["machine"]["runs"] / "a8c15" / "fits" / "A1f_s0"), ("A8_film_all_rot_s0", "A1fr", main_cfg["machine"]["runs"] / "a8rot" / "fits" / "A1fr_s0")):
        recorded = core.read_json(folder / "done.json")["final_val"]
        net = M.build_model(config_id, 0).to(device)
        net.load_state_dict(torch.load(folder / "epoch_15.pt", map_location="cpu", weights_only=False)["model"])
        again = train.validate(cfg, net, val_frames, dataset, ctx["group_index"], ctx["n_groups"], ctx["centres"], device, loss_kw, lambda: None, unresolved=ctx["unresolved"])
        keys = [k for k in ("irap", "ap", "loss_loss", "loss_heatmap_lv0", "loss_flow", "ignored_per_frame", "unresolved_per_frame", "duplicates_per_frame") if k in recorded and k in again]
        worst = max(abs(float(again[k]) - float(recorded[k])) for k in keys)
        out["unet_path"][label] = {"checkpoint": str(folder / "epoch_15.pt"), "checkpoint_sha256": core.sha256_file(folder / "epoch_15.pt"), "recorded": {k: recorded[k] for k in keys},
                                   "this_code": {k: again[k] for k in keys}, "largest_absolute_difference": worst}
        check(f"U-Net path unchanged: {label} at epoch 15 validates to its recorded numbers", worst < 1e-5,
              f"IR-AP {again['irap']:.6f} against {recorded['irap']:.6f}, AP {again['ap']:.6f} against {recorded['ap']:.6f}; largest difference over {len(keys)} numbers {worst:.1e}")
        del net

    # 2. HRFormer on the GPU
    torch.cuda.reset_peak_memory_stats()
    plain, film = M.build_model("C1h", 0).to(device).eval(), M.build_model("C1hf", 0).to(device).eval()
    film.fit_normalization(dataset.alpha[train_frames])
    first = data.epoch_batches(train_frames, 0, 0, 16)[0]
    b = data.unpack(next(iter(data.loader(dataset, [first], 0))), device)
    with torch.no_grad():
        a = plain(b["img"][:2])
        c = F.forward(film, b["img"][:2], dataset, b["frame"][:2])
    shapes = [tuple(z.shape) for z in a["heatmaps"]] + [tuple(a["flow"].shape)]
    same = max(float((p - q).abs().max()) for p, q in zip(list(a["heatmaps"]) + [a["flow"]], list(c["heatmaps"]) + [c["flow"]]))
    out["hrformer"] = {"shapes": shapes, "parameters": sum(p.numel() for p in film.parameters()), "backbone_parameters": sum(p.numel() for p in film.net._backbone.parameters()),
                       "film_sites": len(film.channels), "film_parameters": film.n_film_parameters, "max_abs_difference_film_at_start": same, "info": H.info()}
    check("HRFormer at 256 x 256: four heatmaps fine to coarse, unit flow, finite values",
          shapes == [(2, 1, 256, 256), (2, 1, 128, 128), (2, 1, 64, 64), (2, 1, 32, 32), (2, 3, 256, 256)] and all(bool(torch.isfinite(z).all()) for z in a["heatmaps"])
          and float((a["flow"].norm(dim=1) - 1).abs().max()) < 1e-4, f"{out['hrformer']['parameters']:,} parameters, {out['hrformer']['backbone_parameters']:,} in the backbone")
    check("FiLM is the identity at the start; 76 conditioned layers", same == 0.0 and len(film.channels) == 76, f"largest difference {same:.1e}; {film.n_film_parameters:,} FiLM parameters")
    del plain

    # 3. random state
    torch.manual_seed(77)
    cpu_expected, gpu_expected = torch.rand(5), torch.rand(5, device=device)
    torch.manual_seed(77)
    M.build_model("C1hfr", 0)
    cpu_after, gpu_after = torch.rand(5), torch.rand(5, device=device)
    order = hashlib.sha256(np.concatenate([np.concatenate(data.epoch_batches(train_frames, 0, e, 16)) for e in range(2)]).astype(np.int64).tobytes()).hexdigest()
    draws = hashlib.sha256(np.array([[d, float(m)] for e in range(2) for d, m in (R.draw(0, e, int(f)) for f in train_frames[:5000])]).tobytes()).hexdigest()
    out["random_state"] = {"frame_order_epochs_0_1_sha256": order, "rotation_draws_epochs_0_1_first_5000_frames_sha256": draws,
                           "note": "data.epoch_batches(frames, seed, epoch, batch) and rotation.draw(seed, epoch, frame) take no model argument; both fits use seed 0"}
    check("building a model leaves the CPU and GPU generators as they were", torch.equal(cpu_after, cpu_expected) and torch.equal(gpu_after, gpu_expected))

    # 4. first rotated batch, 5. parts
    rot = R.RotatedFrameDataset(cfg, ctx["manifest"], ctx["centres"], ctx["unresolved"], 0)
    rot.epoch = 0
    br = data.unpack(next(iter(data.loader(rot, [first], 0))), device)
    unet = M.build_model("C1fr", 0).to(device)
    unet.fit_normalization(dataset.alpha[train_frames])
    unet.eval()
    with torch.no_grad():
        whole_unet = M.spotiflow_loss(F.forward(unet, br["img"], dataset, br["frame"]), br, **kw)
        parts = train.split_parts(br, 8)
        whole = M.spotiflow_loss(F.forward(film, br["img"], dataset, br["frame"]), br, **kw)          # 16 frames fit without gradients
        summed = {}
        for p in parts:
            for k, v in train.part_terms(M.spotiflow_loss(F.forward(film, p["img"], dataset, p["frame"]), p, **kw), p, br).items():
                summed[k] = summed.get(k, 0.0) + float(v)
    alphas_ok = all(F.alpha_for(film, dataset, [int(f) for f in p["frame"]]) == [float(dataset.alpha[int(f)]) for f in p["frame"]] for p in parts)
    valid_px = [int(v) for v in br["valid"].flatten(1).sum(1)]
    out["first_batch"] = {"loss_hrformer_whole": {k: float(whole[k]) for k in summed}, "loss_hrformer_sum_of_8_parts": summed, "loss_unet_scratch": float(whole_unet["loss"]),
                          "part_sizes": [len(p["img"]) for p in parts], "supervised_pixels_per_frame_min_max": [min(valid_px), max(valid_px)]}
    check("first rotated training batch: finite loss at the start for HRFormer and for the U-Net control; every part carries its own frames and radii",
          np.isfinite(summed["loss"]) and bool(torch.isfinite(whole_unet["loss"])) and alphas_ok and [len(p["img"]) for p in parts] == [2] * 8,
          f"HRFormer {summed['loss']:.4f}, U-Net from scratch {float(whole_unet['loss']):.4f}")
    worst = max(abs(summed[k] - float(whole[k])) / max(abs(float(whole[k])), 1e-6) for k in summed)
    check("parts add up to the loss of the whole 16-frame batch, term by term (frames with different supervised areas)", worst < 2e-5,
          f"largest relative difference {worst:.1e}; supervised pixels per frame {min(valid_px)} to {max(valid_px)}")

    def gradient(n_parts, training):
        film.train(training)
        film.zero_grad(set_to_none=True)
        for p in train.split_parts(br, n_parts):
            train.part_terms(M.spotiflow_loss(F.forward(film, p["img"], dataset, p["frame"]), p, **kw), p, br)["loss"].backward()
        g = torch.cat([q.grad.flatten() for q in film.parameters() if q.grad is not None]).double()
        film.eval()
        return g
    stats = {k: v.clone() for k, v in film.state_dict().items() if "running" in k or "num_batches" in k}
    g8, g16 = gradient(8, False), gradient(16, False)
    t8 = gradient(8, True)
    film.load_state_dict(stats, strict=False)                 # the training-mode pass moved the running statistics
    t16 = gradient(16, True)
    film.load_state_dict(stats, strict=False)
    rel = lambda a, b: float((a - b).norm() / b.norm())      # noqa: E731
    out["parts_gradient"] = {"evaluation_mode_8x2_against_16x1_relative": rel(g8, g16), "training_mode_8x2_against_16x1_relative": rel(t8, t16),
                             "cosine_training_mode": float((t8 * t16).sum() / (t8.norm() * t16.norm())), "gradient_norm": float(g16.norm())}
    check("the gradient does not depend on how the batch is split (8 parts of 2 against 16 parts of 1, BatchNorm fixed)", rel(g8, g16) < 1e-3,
          f"relative difference {rel(g8, g16):.1e}; in training mode, where the BatchNorm layers of the flow head see 2 frames or 1, {rel(t8, t16):.1e}")
    film.zero_grad(set_to_none=True)
    del unet, film
    torch.cuda.empty_cache()

    # 6. deterministic restart, memory, speed
    folder_a, folder_b = runs / "checks" / "restart_a", runs / "checks" / "restart_b"
    for f in (folder_a, folder_b):
        shutil.rmtree(f, ignore_errors=True)
    train.run_fit(cfg, "C1hfr", 0, budget, context=ctx, folder=folder_a, stop_after_update=6)
    resumed = train.run_fit(cfg, "C1hfr", 0, budget, context=ctx, folder=folder_a, stop_after_update=12)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tick = time.time()
    straight = train.run_fit(cfg, "C1hfr", 0, budget, context=ctx, folder=folder_b, stop_after_update=12)
    torch.cuda.synchronize()
    seconds = (time.time() - tick) / 12
    init = core.read_json(folder_b / "init.json")
    peak = torch.cuda.max_memory_allocated() / 2**30
    out["restart"] = {"resumed_sha256": resumed["state_sha256"], "uninterrupted_sha256": straight["state_sha256"], "init": {k: init.get(k) for k in ("backbone", "rotation", "film", "init_state_sha256", "parameters")},
                      "seconds_per_update_including_start": seconds, "peak_allocated_GiB": peak, "projected_hours_for_25245_updates": seconds * 25245 / 3600}
    check("HRFormer fit: resumed at update 6 equals uninterrupted at update 12 (state hash)", resumed["state_sha256"] == straight["state_sha256"], straight["state_sha256"][:12])
    check("backbone, rotation and FiLM recorded in init.json", init.get("backbone", {}).get("backbone") == "HRFormer-tiny" and init.get("rotation", {}).get("stream") == [R.ROT_STREAM, "seed", "epoch", "frame"]
          and init.get("film", {}).get("conditioned_layers") == 76, f"{init['parameters']:,} parameters, init {init['init_state_sha256'][:12]}")
    check("a 16-frame step fits the GPU", peak < 13.0, f"peak {peak:.1f} GiB allocated with {budget['accumulate']} parts in {budget['precision']}; {seconds:.1f} s per update including the start of the fit, "
          f"{seconds * 25245 / 3600:.0f} h for 25,245 updates at that rate")
    saved = train.load_checkpoint(folder_b)
    arch = saved.get("architecture", {})
    check("the checkpoint records backbone, FiLM sites and code revision", arch.get("backbone") == H.info() and len(arch.get("film_site_channels", [])) == 76 and bool(arch.get("commit")), str(arch.get("commit"))[:12])

    # 7. a fresh process rebuilds the model from the checkpoint
    net = M.build_model(*saved["fit"]).to(device)
    net.load_state_dict(saved["model"])
    here, _ = train.predict(cfg, net, val_frames[:4], dataset, device)
    del net
    probe = runs / "checks" / "fresh_process.npy"
    code = ("import sys; sys.path.insert(0, 'launch'); sys.path.insert(0, 'src'); import numpy as np, torch; import a8hrf_fits as L; from bragg_spotiflow import train, model as M; "
            f"main_cfg, cfg, _ = L.configuration(); ctx = train.make_context(cfg); ck = train.load_checkpoint(__import__('pathlib').Path({str(folder_b)!r})); "
            "net = M.build_model(*ck['fit']).to('cuda'); net.load_state_dict(ck['model'], strict=True); "
            f"pred, _ = train.predict(cfg, net, np.asarray(ctx['val_frames'])[:4], ctx['dataset'], torch.device('cuda')); np.save({str(probe)!r}, pred)")
    done = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    there = np.load(probe) if done.returncode == 0 and probe.exists() else None
    same_pred = there is not None and len(there) == len(here) and all(np.array_equal(there[k], here[k]) for k in here.dtype.names)
    out["fresh_process"] = {"candidates": int(len(here)), "identical": bool(same_pred), "stderr_tail": done.stderr[-400:] if done.returncode else ""}
    check("a fresh process rebuilds the model from the checkpoint, loads it strictly and predicts the same candidates", same_pred, f"{len(here)} candidates on 4 validation frames")
    probe.unlink(missing_ok=True)
    for f in (folder_a, folder_b):
        shutil.rmtree(f, ignore_errors=True)

    # 8. overfit on 8 fixed training frames
    alpha = dataset.alpha[train_frames]
    picks = np.sort(np.concatenate([train_frames[alpha == a][np.linspace(0, (alpha == a).sum() - 1, n).astype(int)] for a, n in ((1.0, 3), (2.0, 3), (4.0, 2))]))
    small = copy.deepcopy(cfg)
    small["train"]["validate_every"] = 25
    small["keep_validation_checkpoints"] = False
    over = {}
    for config_id, parts_n in (("C1hf", 4), ("C1f", 1)):
        folder = runs / "checks" / f"overfit_{config_id}"
        shutil.rmtree(folder, ignore_errors=True)
        # 25,245 scheduled updates, stopped at 200: the learning rate stays at the value of the start of a fit (1e-4)
        b8 = dict(budget, batch=8, epochs=25245, accumulate=parts_n, updates_per_epoch=1, updates_per_fit=25245)
        tick = time.time()
        train.run_fit(small, config_id, 0, b8, context=ctx, folder=folder, train_frames=picks, val_frames=picks, stop_after_update=200)
        hist = core.read_json(folder / "history.json")["val"]
        net = M.build_model(config_id, 0).to(device)
        net.load_state_dict(train.load_checkpoint(folder)["model"])
        pred, _ = train.predict(cfg, net, picks, dataset, device)
        s = metrics.score(pred, picks, ctx["group_index"][picks], ctx["n_groups"], ctx["centres"], radius=float(cfg["decode"]["match_radius_px"]), unresolved=ctx["unresolved"])
        top = np.argsort(-s.pred["score"].astype(np.float64), kind="stable")[:len(s.ref_frame)]          # as many detections as labelled peaks
        hit = s.pred_ref[top] >= 0
        over[config_id] = {"frames": picks.tolist(), "seconds": time.time() - tick, "loss_by_update": {str(h["update"]): h["loss_loss"] for h in hist}, "irap_by_update": {str(h["update"]): h["irap"] for h in hist},
                           "ap_by_update": {str(h["update"]): h["ap"] for h in hist}, "labelled_peaks": int(len(s.ref_frame)), "recall_with_as_many_detections_as_peaks": float(hit.sum() / len(s.ref_frame)),
                           "median_position_error_px": float(np.median(s.pred_distance[top][hit])) if hit.any() else None}
        del net
        shutil.rmtree(folder, ignore_errors=True)
    out["overfit"] = over
    h, u = over["C1hf"], over["C1f"]
    first_loss, last_loss = list(h["loss_by_update"].values())[0], list(h["loss_by_update"].values())[-1]
    check("overfit on 8 training frames: the HRFormer loss falls", np.isfinite(last_loss) and last_loss < 0.8 * first_loss, f"{first_loss:.3f} at update 25, {last_loss:.3f} at update 200 (U-Net from scratch: "
          f"{list(u['loss_by_update'].values())[0]:.3f} and {list(u['loss_by_update'].values())[-1]:.3f})")
    check("overfit on 8 training frames: labelled peaks are recovered at their positions", h["recall_with_as_many_detections_as_peaks"] > 0.3 and h["median_position_error_px"] is not None and h["median_position_error_px"] < 0.6,
          f"HRFormer: {100 * h['recall_with_as_many_detections_as_peaks']:.0f}% of {h['labelled_peaks']} peaks, median error {h['median_position_error_px']} px; U-Net from scratch: "
          f"{100 * u['recall_with_as_many_detections_as_peaks']:.0f}%, median error {u['median_position_error_px']} px")

out["checks"], out["commit"], out["time"] = ok, core.git_commit(), core.utc_now()
core.write_json(runs / "check.json", out)
failed = [k for k, v in ok.items() if not v]
print(f"\n{sum(ok.values())} of {len(ok)} checks passed; failed: {failed}")
sys.exit(1 if failed else 0)
