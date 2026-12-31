#!/usr/bin/env python
"""Checks before an HRFormer-S fit without rotation (GPU, about 35 minutes; takes the run lock; training frames, and
validation frames only for memory, speed and to reproduce the recorded numbers of one existing U-Net model).

    python launch/a8hrfs_check.py [C1hwf | C1hwfi]

The loss is the study's loss, unchanged. The checks cover what differs from the U-Net fits: the backbone, one frame
per part of a step, and 8 instead of 32 frames per validation pass.

1. The model at 256 x 256 on the GPU: four heatmaps, fine to coarse, and a unit-length flow; FiLM is the identity at
   the start; 88 conditioned layers; 7,934,442 parameters in the backbone, 9,582,477 in all; no BatchNorm layer
   anywhere (every normalization works frame by frame, the flow head included).
2. Validation memory: peak memory of an inference pass of 4, 8, 16 and 32 frames; the pass of the launcher (8) must
   fit with room to spare. The outputs of a frame do not depend on how many frames share its pass. An existing U-Net
   model (``a8c15/fits/A1f_s0``, epoch 15) validated 8 frames at a time gives its recorded IR-AP and AP (counts per
   frame may differ by single detections).
3. First training batch (untransformed frames): finite loss at the start; the loss of the 16 frames passed one at a
   time equals the loss of the whole batch, term by term; each part carries its own frame and radius; the gradient
   of the 16 one-frame parts is the same in training mode and in evaluation mode.
4. The fit itself, with the launcher's budget: 12 updates in one go equal 6, a stop, and a resumed 6 (state hash);
   peak memory and speed of a 16-frame step; backbone, FiLM and budget recorded in init.json and in the checkpoint;
   no rotation recorded. A validation of 64 frames through ``train.validate`` gives the time of a full validation.
5. A checkpoint is read in a fresh process, the model rebuilt from what the checkpoint records and loaded strictly;
   its predictions equal those of this process.
6. Training with one frame per part: 8 fixed training frames (all three angles), 200 updates at the learning rate of
   the start of a fit, each step passed as 8 parts of 1 frame. The loss falls and the labelled peaks of those frames
   are recovered at their positions, with the model in evaluation mode. The loss of the 8 frames in evaluation mode
   equals the loss in training mode.
Writes ``<runs>/a8hrfs2/check_<fit>.json``; exit status 1 if a check fails, 75 if the GPU is in use.

For scale, the same overfit test with earlier code: HRFormer-S with BatchNorm in the flow head 46% of the peaks
(evaluation-mode loss 2.276 against 2.104 in training mode), HRFormer-T with 4 parts of 2 frames 91%, U-Net 97%.
"""
import copy
import gc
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

import a8hrfs_fits as launcher  # noqa: E402
from bragg_spotiflow import core, data, metrics, train  # noqa: E402
from bragg_spotiflow import film as F  # noqa: E402
from bragg_spotiflow import hrformer as H  # noqa: E402
from bragg_spotiflow import model as M  # noqa: E402

FIT = sys.argv[1] if len(sys.argv) > 1 else "C1hwf"
if FIT not in launcher.NAMES or M.backbone_of(FIT) != "hrformer" or M.variant_of(FIT) != "small" or M.film_of(FIT) != "true":
    sys.exit(f"{FIT} is not an HRFormer-S fit with FiLM of this run")
PLAIN = FIT.replace("f", "")                       # the same network without FiLM
main_cfg, cfg, _, budgets = launcher.configuration()
budget = budgets[FIT]
runs = cfg["machine"]["runs"]
device = torch.device("cuda")
ok, out = {}, {"fit": FIT, "budget": budget}
import importlib.metadata  # noqa: E402
out["environment"] = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0),
                      "gpu_memory_GiB": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2), "spotiflow": importlib.metadata.version("spotiflow"), "commit": core.git_commit(),
                      "uncommitted_changes": subprocess.check_output(["git", "status", "--short"], cwd=Path(__file__).resolve().parents[1]).decode().split("\n")[:-1]}
GIB = 2**30


def check(name, condition, detail=""):
    ok[name] = bool(condition)
    print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f"  ({detail})" if detail != "" else ""), flush=True)


def release():
    gc.collect()
    torch.cuda.empty_cache()


used = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).decode().split()[0])
if used > 500:
    print(f"the GPU is in use by another process ({used} MiB); not starting", file=sys.stderr)
    sys.exit(75)

with core.run_lock(main_cfg):
    ctx = train.make_context(cfg)
    dataset, train_frames, val_frames = ctx["dataset"], np.asarray(ctx["train_frames"]), np.asarray(ctx["val_frames"])
    kw = {"pos_weight": float(cfg["loss"]["pos_weight"]), "positive_threshold": float(cfg["loss"]["positive_threshold"])}
    loss_kw = kw | {"dice_weight": 0.0, "dice_eps": float(cfg["loss"]["dice_eps"])}
    val_batch = int(budget["val_batch"])

    # 1. HRFormer-S on the GPU
    plain, film = M.build_model(PLAIN, 0).to(device).eval(), M.build_model(FIT, 0).to(device).eval()
    film.fit_normalization(dataset.alpha[train_frames])
    first = data.epoch_batches(train_frames, 0, 0, 16)[0]
    b = data.unpack(next(iter(data.loader(dataset, [first], 0))), device)
    with torch.no_grad():
        a = plain(b["img"][:2])
        c = F.forward(film, b["img"][:2], dataset, b["frame"][:2])
    shapes = [tuple(z.shape) for z in a["heatmaps"]] + [tuple(a["flow"].shape)]
    same = max(float((p - q).abs().max()) for p, q in zip(list(a["heatmaps"]) + [a["flow"]], list(c["heatmaps"]) + [c["flow"]]))
    n_all, n_backbone = sum(p.numel() for p in film.parameters()), sum(p.numel() for p in film.net._backbone.parameters())
    out["hrformer_s"] = {"shapes": shapes, "parameters": n_all, "backbone_parameters": n_backbone, "film_sites": len(film.channels), "film_parameters": film.n_film_parameters,
                         "max_abs_difference_film_at_start": same, "info": H.info(M.variant_of(FIT), M.norm_of(FIT))}
    check("HRFormer-S at 256 x 256: four heatmaps fine to coarse, unit flow, finite values",
          shapes == [(2, 1, 256, 256), (2, 1, 128, 128), (2, 1, 64, 64), (2, 1, 32, 32), (2, 3, 256, 256)] and all(bool(torch.isfinite(z).all()) for z in a["heatmaps"])
          and float((a["flow"].norm(dim=1) - 1).abs().max()) < 1e-4, f"{n_all:,} parameters, {n_backbone:,} in the backbone")
    check("FiLM is the identity at the start; 88 conditioned layers; the expected sizes and normalization", same == 0.0 and len(film.channels) == 88 and n_all == 9_582_477 and n_backbone == 7_934_442
          and film.net._backbone.variant == "small" and film.net._backbone.norm == M.norm_of(FIT), f"largest difference {same:.1e}; {film.n_film_parameters:,} FiLM parameters; normalization {M.norm_of(FIT)!r}")
    flow_norms = [type(m).__name__ + (f"({m.num_groups} groups, {m.num_channels} channels)" if isinstance(m, torch.nn.GroupNorm) else "") for m in film.net._flow if not isinstance(m, (torch.nn.Conv2d, torch.nn.ReLU))]
    out["hrformer_s"]["flow_head_normalization"] = flow_norms
    check("no BatchNorm layer in the model; the flow head is normalized per frame and channel", not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in film.modules())
          and len(flow_norms) == 2 and all(isinstance(m, torch.nn.GroupNorm) and m.num_groups == m.num_channels for m in film.net._flow if isinstance(m, torch.nn.GroupNorm)), ", ".join(flow_norms))
    del plain, a, c
    release()

    # 2. validation memory
    probe_frames, peaks = val_frames[:32], {}
    for n in (4, val_batch, 16, 32):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tick, fits = time.time(), True
        try:
            train.predict(cfg, film, probe_frames, dataset, device, batch=n, with_loss=loss_kw)
        except torch.OutOfMemoryError:
            fits = False
        release()
        peaks[str(n)] = {"fits": fits, "peak_allocated_GiB": torch.cuda.max_memory_allocated() / GIB if fits else None, "seconds_per_frame": (time.time() - tick) / len(probe_frames) if fits else None}
        print(f"    inference pass of {n} frames: " + (f"peak {peaks[str(n)]['peak_allocated_GiB']:.2f} GiB, {1000 * peaks[str(n)]['seconds_per_frame']:.0f} ms per frame" if fits else "out of memory"), flush=True)
    out["validation_memory"] = {"frames_per_pass": peaks, "frames_per_pass_of_the_fit": val_batch}
    at = peaks[str(val_batch)]
    check(f"a validation pass of {val_batch} frames fits the GPU with room to spare (below 8 GiB)", at["fits"] and at["peak_allocated_GiB"] < 8.0,
          (f"peak {at['peak_allocated_GiB']:.2f} GiB; " if at["fits"] else "out of memory; ") + "; ".join(f"{n} frames: " + (f"{p['peak_allocated_GiB']:.2f} GiB" if p["fits"] else "out of memory") for n, p in peaks.items()))
    with torch.no_grad():
        x, ids = b["img"][:8], b["frame"][:8]
        together = F.forward(film, x, dataset, ids)
        halves = [F.forward(film, x[i:i + 4], dataset, ids[i:i + 4]) for i in (0, 4)]
        singles = [F.forward(film, x[i:i + 1], dataset, ids[i:i + 1]) for i in range(8)]
    def differ(passes):
        """Largest difference of the finest heatmap and of the flow between one pass of 8 frames and ``passes``."""
        return max(float((together["heatmaps"][0] - torch.cat([o["heatmaps"][0] for o in passes])).abs().max()),
                   float((together["flow"] - torch.cat([o["flow"] for o in passes])).abs().max()))
    d4, d1 = differ(halves), differ(singles)
    out["validation_memory"]["max_abs_output_difference_8_together_against_2x4"] = d4
    out["validation_memory"]["max_abs_output_difference_8_together_against_8x1"] = d1
    check("the outputs of a frame do not depend on how many frames share its pass (evaluation mode)", d4 < 1e-3 and d1 < 1e-3, f"largest difference of the finest heatmap and the flow: {d4:.1e} (2 passes of 4), {d1:.1e} (8 passes of 1)")
    del together, halves, singles
    folder = main_cfg["machine"]["runs"] / "a8c15" / "fits" / "A1f_s0"
    recorded = core.read_json(folder / "done.json")["final_val"]
    net = M.build_model("A1f", 0).to(device)
    net.load_state_dict(torch.load(folder / "epoch_15.pt", map_location="cpu", weights_only=False)["model"])
    again = train.validate(cfg, net, val_frames, dataset, ctx["group_index"], ctx["n_groups"], ctx["centres"], device, loss_kw, lambda: None, unresolved=ctx["unresolved"], batch=val_batch)
    keys = [k for k in ("irap", "ap", "ignored_per_frame", "unresolved_per_frame", "duplicates_per_frame") if k in recorded and k in again]
    # The scores must agree to 1e-5. The counts per frame may differ by single detections: a pass of 8 and a pass of 32
    # frames do not round alike, and one detection in 1,500 frames is 0.00067 per frame (first run of this check, 31
    # December 2026: IR-AP differed by 3e-7, AP by 1e-6, ignored detections by exactly one). Limit: 0.01 per frame.
    worst = max(abs(float(again[k]) - float(recorded[k])) for k in ("irap", "ap"))
    worst_count = max(abs(float(again[k]) - float(recorded[k])) for k in keys if k not in ("irap", "ap"))
    loss_shift = (float(again["loss_loss"]) - float(recorded["loss_loss"])) / float(recorded["loss_loss"])
    out["unet_validated_8_at_a_time"] = {"checkpoint": str(folder / "epoch_15.pt"), "recorded_32_at_a_time": {k: recorded[k] for k in keys + ["loss_loss"]}, "this_code_8_at_a_time": {k: again[k] for k in keys + ["loss_loss"]},
                                         "largest_absolute_difference_of_scores": worst, "largest_absolute_difference_of_counts_per_frame": worst_count,
                                         "relative_difference_of_mean_loss": loss_shift}
    check(f"an existing U-Net model validated {val_batch} frames at a time gives its recorded IR-AP and AP", worst < 1e-5 and worst_count < 0.01,
          f"counts per frame differ by at most {worst_count:.5f}; IR-AP {again['irap']:.6f} against {recorded['irap']:.6f}, AP {again['ap']:.6f} against {recorded['ap']:.6f}; mean loss {again['loss_loss']:.6f} against {recorded['loss_loss']:.6f} ({100 * loss_shift:+.3f}%)")
    del net
    release()

    # 3. first training batch, one frame per part
    parts = train.split_parts(b, budget["accumulate"])
    with torch.no_grad():
        whole = M.spotiflow_loss(F.forward(film, b["img"], dataset, b["frame"]), b, **kw)               # 16 frames fit without gradients
        summed = {}
        for p in parts:
            for k, v in train.part_terms(M.spotiflow_loss(F.forward(film, p["img"], dataset, p["frame"]), p, **kw), p, b).items():
                summed[k] = summed.get(k, 0.0) + float(v)
    alphas_ok = all(F.alpha_for(film, dataset, [int(f) for f in p["frame"]]) == [float(dataset.alpha[int(f)]) for f in p["frame"]] for p in parts)
    valid_px = [int(v) for v in b["valid"].flatten(1).sum(1)]
    out["first_batch"] = {"loss_whole": {k: float(whole[k]) for k in summed}, "loss_sum_of_parts": summed, "part_sizes": [len(p["img"]) for p in parts], "supervised_pixels_per_frame_min_max": [min(valid_px), max(valid_px)],
                          "radii_mrad": sorted({float(dataset.alpha[int(f)]) for f in b["frame"]})}
    check("first training batch: finite loss at the start; 16 parts of 1 frame, each with its own frame and radius",
          np.isfinite(summed["loss"]) and alphas_ok and [len(p["img"]) for p in parts] == [1] * 16, f"loss {summed['loss']:.4f}; convergence angles in the batch {out['first_batch']['radii_mrad']} mrad")
    worst = max(abs(summed[k] - float(whole[k])) / max(abs(float(whole[k])), 1e-6) for k in summed)
    check("the 16 one-frame parts add up to the loss of the whole batch, term by term", worst < 2e-5, f"largest relative difference {worst:.1e}; supervised pixels per frame {min(valid_px)} to {max(valid_px)}")

    def gradient(training):
        film.train(training)
        film.zero_grad(set_to_none=True)
        for p in parts:
            train.part_terms(M.spotiflow_loss(F.forward(film, p["img"], dataset, p["frame"]), p, **kw), p, b)["loss"].backward()
        g = torch.cat([q.grad.flatten() for q in film.parameters() if q.grad is not None]).double()
        film.eval()
        return g
    release()
    fixed = gradient(False)
    live = gradient(True)
    mode_difference = float((live - fixed).norm() / fixed.norm())
    out["one_frame_parts_gradient"] = {"relative_difference_training_mode_against_evaluation_mode": mode_difference, "gradient_norm": float(fixed.norm())}
    check("the gradient of 16 one-frame parts is the same in training mode and in evaluation mode", mode_difference < 1e-4, f"relative difference {mode_difference:.1e}")
    film.zero_grad(set_to_none=True)
    del film, fixed, live, whole
    release()

    # 4. the fit itself: deterministic restart, memory, speed, records
    folder_a, folder_b = runs / "checks" / "restart_a", runs / "checks" / "restart_b"
    for f in (folder_a, folder_b):
        shutil.rmtree(f, ignore_errors=True)
    train.run_fit(cfg, FIT, 0, budget, context=ctx, folder=folder_a, stop_after_update=6)
    resumed = train.run_fit(cfg, FIT, 0, budget, context=ctx, folder=folder_a, stop_after_update=12)
    release()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tick = time.time()
    straight = train.run_fit(cfg, FIT, 0, budget, context=ctx, folder=folder_b, stop_after_update=12)
    torch.cuda.synchronize()
    seconds = (time.time() - tick) / 12
    init = core.read_json(folder_b / "init.json")
    peak = torch.cuda.max_memory_allocated() / GIB
    updates = int(budget["updates_per_fit"])
    out["restart"] = {"resumed_sha256": resumed["state_sha256"], "uninterrupted_sha256": straight["state_sha256"], "init": {k: init.get(k) for k in ("backbone", "rotation", "augmentation", "film", "init_state_sha256", "parameters", "budget")},
                      "seconds_per_update_including_start": seconds, "peak_allocated_GiB": peak, f"projected_hours_for_{updates}_updates": seconds * updates / 3600}
    check("HRFormer-S fit: resumed at update 6 equals uninterrupted at update 12 (state hash)", resumed["state_sha256"] == straight["state_sha256"], straight["state_sha256"][:12])
    check("init.json records the backbone of this fit, FiLM at 88 layers, 16 parts, 8 frames per validation pass, and no rotation or flips",
          init.get("backbone") == H.info("small", M.norm_of(FIT)) and init.get("film", {}).get("conditioned_layers") == 88 and "rotation" not in init and "augmentation" not in init
          and init["budget"]["accumulate"] == 16 and init["budget"]["val_batch"] == val_batch and init["parameters"] == 9_582_477, f"{init['parameters']:,} parameters, init {init['init_state_sha256'][:12]}")
    check("a 16-frame step fits the GPU (below 13 GiB)", peak < 13.0, f"peak {peak:.1f} GiB allocated with {budget['accumulate']} parts in {budget['precision']}; {seconds:.1f} s per update including the start of the fit, "
          f"{seconds * updates / 3600:.0f} h for {updates:,} updates at that rate")
    saved = train.load_checkpoint(folder_b)
    arch = saved.get("architecture", {})
    check("the checkpoint records backbone, FiLM sites and code revision", arch.get("backbone") == H.info("small", M.norm_of(FIT)) and len(arch.get("film_site_channels", [])) == 88 and bool(arch.get("commit")), str(arch.get("commit"))[:12])
    net = M.build_model(*saved["fit"]).to(device)
    net.load_state_dict(saved["model"])
    tick = time.time()
    quick = train.validate(cfg, net, val_frames[:64], dataset, ctx["group_index"], ctx["n_groups"], ctx["centres"], device, loss_kw, lambda: None, unresolved=ctx["unresolved"], batch=val_batch)
    per_frame = (time.time() - tick) / 64
    out["validation_speed"] = {"seconds_per_frame_with_decoding_and_scoring": per_frame, "projected_minutes_for_the_validation_frames": per_frame * len(val_frames) / 60, "validation_frames": int(len(val_frames)),
                               "projected_hours_of_15_validations": 15 * per_frame * len(val_frames) / 3600}
    check("a validation through the fit's own path runs and gives finite numbers", all(np.isfinite(float(quick[k])) for k in ("irap", "ap", "loss_loss")),
          f"{1000 * per_frame:.0f} ms per frame; {per_frame * len(val_frames) / 60:.0f} minutes for the {len(val_frames)} validation frames, {15 * per_frame * len(val_frames) / 3600:.1f} h for 15 validations")

    # 5. a fresh process rebuilds the model from the checkpoint
    here, _ = train.predict(cfg, net, val_frames[:4], dataset, device, batch=val_batch)
    del net
    release()
    probe = runs / "checks" / "fresh_process.npy"
    code = ("import sys; sys.path.insert(0, 'launch'); sys.path.insert(0, 'src'); import numpy as np, torch; import a8hrfs_fits as L; from bragg_spotiflow import train, model as M; "
            f"main_cfg, cfg, _, _ = L.configuration(); ctx = train.make_context(cfg); ck = train.load_checkpoint(__import__('pathlib').Path({str(folder_b)!r})); "
            f"net = M.build_model(*ck['fit']).to('cuda'); net.load_state_dict(ck['model'], strict=True); assert net.net._backbone.variant == 'small' and net.net._backbone.norm == {M.norm_of(FIT)!r}; "
            f"pred, _ = train.predict(cfg, net, np.asarray(ctx['val_frames'])[:4], ctx['dataset'], torch.device('cuda'), batch={val_batch}); np.save({str(probe)!r}, pred)")
    done = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    there = np.load(probe) if done.returncode == 0 and probe.exists() else None
    same_pred = there is not None and len(there) == len(here) and all(np.array_equal(there[k], here[k]) for k in here.dtype.names)
    out["fresh_process"] = {"candidates": int(len(here)), "identical": bool(same_pred), "stderr_tail": done.stderr[-400:] if done.returncode else ""}
    check("a fresh process rebuilds HRFormer-S from the checkpoint, loads it strictly and predicts the same candidates", same_pred, f"{len(here)} candidates on 4 validation frames")
    probe.unlink(missing_ok=True)
    for f in (folder_a, folder_b):
        shutil.rmtree(f, ignore_errors=True)

    # 6. training with one frame per part: overfit on 8 fixed training frames
    alpha = dataset.alpha[train_frames]
    picks = np.sort(np.concatenate([train_frames[alpha == a][np.linspace(0, (alpha == a).sum() - 1, n).astype(int)] for a, n in ((1.0, 3), (2.0, 3), (4.0, 2))]))
    small = copy.deepcopy(cfg)
    small["train"]["validate_every"] = 25
    small["keep_validation_checkpoints"] = False
    folder = runs / "checks" / f"overfit_{FIT}"
    shutil.rmtree(folder, ignore_errors=True)
    # the scheduled updates of a fit, stopped at 200: the learning rate stays at the value of the start of a fit (1e-4)
    b8 = dict(budget, batch=8, epochs=updates, accumulate=8, updates_per_epoch=1, updates_per_fit=updates)
    tick = time.time()
    train.run_fit(small, FIT, 0, b8, context=ctx, folder=folder, train_frames=picks, val_frames=picks, stop_after_update=200)
    hist = core.read_json(folder / "history.json")["val"]
    net = M.build_model(FIT, 0).to(device)
    net.load_state_dict(train.load_checkpoint(folder)["model"])
    pred, _ = train.predict(cfg, net, picks, dataset, device, batch=val_batch)
    s = metrics.score(pred, picks, ctx["group_index"][picks], ctx["n_groups"], ctx["centres"], radius=float(cfg["decode"]["match_radius_px"]), unresolved=ctx["unresolved"])
    top = np.argsort(-s.pred["score"].astype(np.float64), kind="stable")[:len(s.ref_frame)]          # as many detections as labelled peaks
    hit = s.pred_ref[top] >= 0
    # the same 8 frames, one per pass: evaluation mode (running averages) against training mode (the frame at hand)
    bo = data.unpack(next(iter(data.loader(dataset, [picks], 0))), device)
    modes = {}
    with torch.no_grad():
        for mode in ("evaluation", "training"):
            net.train(mode == "training")
            total = 0.0
            for p in train.split_parts(bo, 8):
                total += float(train.part_terms(M.spotiflow_loss(F.forward(net, p["img"], dataset, p["frame"]), p, **kw), p, bo)["loss"])
            modes[mode] = total
    net.eval()
    over = {"frames": picks.tolist(), "parts": [1] * 8, "seconds": time.time() - tick, "loss_by_update": {str(h["update"]): h["loss_loss"] for h in hist}, "irap_by_update": {str(h["update"]): h["irap"] for h in hist},
            "ap_by_update": {str(h["update"]): h["ap"] for h in hist}, "labelled_peaks": int(len(s.ref_frame)), "recall_with_as_many_detections_as_peaks": float(hit.sum() / len(s.ref_frame)),
            "median_position_error_px": float(np.median(s.pred_distance[top][hit])) if hit.any() else None, "loss_evaluation_mode": modes["evaluation"], "loss_training_mode": modes["training"]}
    del net
    shutil.rmtree(folder, ignore_errors=True)
    earlier = main_cfg["machine"]["runs"] / "a8hrf" / "check.json"
    scale = core.read_json(earlier).get("overfit", {}) if earlier.exists() else {}
    beside = "; ".join(f"{label}: {100 * scale[k]['recall_with_as_many_detections_as_peaks']:.0f}%, median error {scale[k]['median_position_error_px']:.2f} px" for k, label in (("C1hf", "HRFormer-T, 4 parts of 2"), ("C1f", "U-Net from scratch")) if k in scale)
    beside = "earlier code: HRFormer-S with BatchNorm in the flow head 46%, median error 0.38 px; " + beside
    out["overfit"] = {FIT: over, "check_of_run_a8hrf": {k: {m: scale[k][m] for m in ("recall_with_as_many_detections_as_peaks", "median_position_error_px", "labelled_peaks")} for k in scale}}
    first_loss, last_loss = list(over["loss_by_update"].values())[0], list(over["loss_by_update"].values())[-1]
    check("one frame per part, 8 training frames: the loss falls", np.isfinite(last_loss) and last_loss < 0.8 * first_loss, f"{first_loss:.3f} at update 25, {last_loss:.3f} at update 200")
    check("one frame per part, 8 training frames: labelled peaks are recovered at their positions in evaluation mode", over["recall_with_as_many_detections_as_peaks"] > 0.3 and over["median_position_error_px"] is not None
          and over["median_position_error_px"] < 0.6, f"{FIT}: {100 * over['recall_with_as_many_detections_as_peaks']:.0f}% of {over['labelled_peaks']} peaks, median error {over['median_position_error_px']} px" + (f"; {beside}" if beside else ""))
    check("one frame per part: the loss in evaluation mode equals the loss in training mode", np.isfinite(modes["evaluation"]) and abs(modes["evaluation"] - modes["training"]) < 1e-4 * abs(modes["training"]),
          f"evaluation mode {modes['evaluation']:.5f}, training mode {modes['training']:.5f} on the 8 frames")

out["checks"], out["commit"], out["time"] = ok, core.git_commit(), core.utc_now()
core.write_json(launcher.check_path(cfg, FIT), out)
failed = [k for k, v in ok.items() if not v]
print(f"\n{sum(ok.values())} of {len(ok)} checks passed; failed: {failed}")
sys.exit(1 if failed else 0)
