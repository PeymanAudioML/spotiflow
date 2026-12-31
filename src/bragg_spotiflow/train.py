"""Stage ``train``: the 22 fits, one at a time, each exactly resumable (run prompt, section 3.3).

A fit is a deterministic function of (configuration, seed, frozen budget): the batch order depends only on (seed,
epoch), the initial state on (configuration, seed), the learning rate on the update counter. A resume checkpoint is
written at least every ``checkpoint_minutes`` and at every validation; a restarted fit continues from the newest
checkpoint that loads, at the exact position in the batch order. A fit is finished when ``done.json`` exists.
"""

import os
import random
import threading
import time
import traceback
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from . import augment as augment_mod  # noqa: E402
from . import core, data, decode, metrics, split  # noqa: E402
from . import crop as crop_mod  # noqa: E402
from . import film as film_mod  # noqa: E402
from . import model as model_mod  # noqa: E402
from . import rotation as rotation_mod  # noqa: E402


def fit_dir(cfg: dict, config_id: str, seed: int) -> Path:
    return cfg["machine"]["runs"] / "fits" / f"{config_id}_s{seed}"


def load_budget(cfg: dict) -> dict:
    """The budget frozen by the benchmark stage (epochs, batch, accumulation, precision)."""
    return core.read_json(cfg["machine"]["runs"] / "benchmark" / "budget.json")


def learning_rate(update: int, total: int, lr: float, lr_min: float) -> float:
    """Cosine decay from ``lr`` at update 0 to ``lr_min`` at the last update."""
    return lr_min + 0.5 * (lr - lr_min) * (1.0 + np.cos(np.pi * min(update, total) / total))


def set_determinism() -> None:
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


class Watchdog:
    """Exit the process with an error if :meth:`beat` is not called for ``limit`` seconds (systemd then restarts)."""

    def __init__(self, limit: float = 1800.0):
        self.limit, self.last, self.active = limit, time.time(), False
        threading.Thread(target=self._loop, daemon=True).start()

    def beat(self):
        self.last = time.time()

    def _loop(self):
        while True:
            time.sleep(30)
            if self.active and time.time() - self.last > self.limit:
                core.log(f"WATCHDOG: no progress for {self.limit:.0f} s; exiting so that the service restarts")
                os._exit(42)


@torch.no_grad()
def predict(cfg: dict, net, frames: np.ndarray, dataset: data.FrameDataset, device, *, batch: int = 32,
            images_fn=None, beat=None, with_loss: dict | None = None) -> tuple[np.ndarray, dict]:
    """Candidates of ``frames`` (float32 inference, eval mode) and, if ``with_loss`` gives loss settings, mean losses.

    ``images_fn(frame_ids) -> (B, 1, H, W) float32 tensor`` replaces the cached clean input (counted-noise test).
    """
    was_training = net.training
    net.eval()
    batches = [frames[i:i + batch] for i in range(0, len(frames), batch)]
    found, sums, n = [], {}, 0
    for raw in data.loader(dataset, batches, cfg["machine"]["workers"]):
        b = data.unpack(raw, device)
        ids = [int(f) for f in b["frame"]]
        img = b["img"] if images_fn is None else images_fn(ids).to(device)
        out = film_mod.forward(net, img, dataset, ids)        # a FiLM model gets the angles of the frames
        geometry = data.geometry_tensor(cfg, dataset.alpha[ids], device)
        found.append(decode.decode_batch(out["heatmaps"][0][:, 0], out["flow"], geometry, ids,
                                         radius=float(cfg["decode"]["nms_radius_px"]),
                                         sigma=float(cfg["targets"]["sigma"])))
        if with_loss is not None:
            terms = model_mod.spotiflow_loss(out, b, **with_loss)
            for key, value in terms.items():
                sums[key] = sums.get(key, 0.0) + float(value) * len(ids)
            n += len(ids)
        if beat:
            beat()
    net.train(was_training)
    return np.concatenate(found), {k: v / max(n, 1) for k, v in sums.items()}


def validate(cfg: dict, net, val_frames, dataset, group_index, n_groups, centres, device, loss_kwargs, beat,
             unresolved=None, batch: int = 32) -> dict:
    """Scores and mean losses of ``val_frames``. ``batch`` is the number of frames of one inference pass (32 unless
    the fit's budget gives ``val_batch``; a backbone that needs more memory per frame takes fewer). The scores do
    not depend on it beyond rounding: for the U-Net of ``a8c15/fits/A1f_s0`` passes of 32, 16, 8 and 4 frames gave
    IR-AP and AP equal to six decimals and moved one or two of about two million candidates (31 December 2026). The
    mean loss depends on it slightly (+0.08% at 8), because each pass is a mean over its own pixels."""
    start = time.time()
    pred, losses = predict(cfg, net, val_frames, dataset, device, batch=batch, beat=beat, with_loss=loss_kwargs)
    scored = metrics.score(pred, val_frames, group_index[val_frames], n_groups, centres,
                           radius=float(cfg["decode"]["match_radius_px"]), unresolved=unresolved)
    out = metrics.point_scores(scored)
    if unresolved is not None:                           # A8: three-class scoring
        out |= {"ignored_per_frame": float(scored.ignored_per_frame.mean()), "unresolved_per_frame": float(scored.unresolved_per_frame.mean()),
                "duplicates_per_frame": float(scored.duplicate.sum() / max(1, len(val_frames))), "scoring": "a8"}
    out |= {f"loss_{k}": v for k, v in losses.items()}
    out["seconds"] = time.time() - start
    return out


def split_parts(b: dict, accumulate: int) -> list[dict]:
    """The frames of a batch in ``accumulate`` interleaved parts whose gradients are summed before one optimizer step
    (image ``i`` goes to part ``i % accumulate``). With ``accumulate = 1`` the batch itself. A batch with fewer frames
    than parts gives fewer parts."""
    if accumulate == 1:
        return [b]
    parts = [{k: ([x[i::accumulate] for x in v] if isinstance(v, list) else v[i::accumulate]) for k, v in b.items()}
             for i in range(accumulate)]
    return [p for p in parts if len(p["img"])]


def part_terms(terms: dict, part: dict, whole: dict) -> dict:
    """The loss terms of one part of a step, rescaled so that the parts add up to the loss of the whole step.

    Every term of :func:`model.spotiflow_loss` is a mean over the supervised entries of its level. For a part, that
    mean times (supervised entries of the part / supervised entries of the whole step, at that level) is the part's
    sum divided by the step's denominator. Summed over the parts this is the mean over the whole step, whatever the
    masks of the frames are; the gradients add up the same way. Soft Dice is not a mean over entries and is refused."""
    levels = sum(key.startswith("heatmap_lv") for key in terms)
    if float(terms.get("dice", 0.0)) != 0.0:
        raise core.StopAndAsk("A step cannot be passed in parts with the Soft Dice term.")
    ratios = [p.sum() / w.sum().clamp_min(1) for p, w in zip(model_mod.level_masks(part["valid"], levels), model_mod.level_masks(whole["valid"], levels))]
    out = {f"heatmap_lv{lv}": terms[f"heatmap_lv{lv}"] * ratios[lv] for lv in range(levels)}
    out["flow"] = terms["flow"] * ratios[0]
    out["loss"] = sum(out.values())
    # The same keys as the loss of a whole step, so the records of both kinds of fit read alike (launch/progress.py).
    out["base"], out["dice"] = out["loss"], out["loss"].new_zeros(())
    return out


def _rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.random.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(folder: Path, payload: dict, keep: int = 2) -> Path:
    path = folder / f"resume_{payload['state']['update']:07d}.pt"
    with core.atomic_path(path) as tmp:
        torch.save(payload, tmp)
    for old in sorted(folder.glob("resume_*.pt"))[:-keep]:
        old.unlink()
    return path


def load_checkpoint(folder: Path):
    """Newest resume checkpoint that loads cleanly, or None."""
    for path in sorted(folder.glob("resume_*.pt"), reverse=True):
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except Exception as error:   # noqa: BLE001 - a torn file falls back to the previous checkpoint
            core.log(f"checkpoint {path.name} does not load ({error!r}); trying the previous one")
    return None


def restore_window(state: dict) -> tuple[dict, int, float]:
    """Sums of the loss terms, number of updates and training seconds since the last record of the history, as saved
    with the checkpoint; empty for a new fit or a checkpoint written before these were saved."""
    saved = state.get("window") or {}
    return dict(saved.get("terms", {})), int(saved.get("n", 0)), float(saved.get("seconds", 0.0))


def validations_left(update: int, per_epoch: int, epochs: int, validate_every: int) -> int:
    """Validations that a fit at ``update`` still has to run: after every ``validate_every``-th epoch and the last."""
    done = update // per_epoch
    return sum(1 for e in range(done + 1, epochs + 1) if e % validate_every == 0 or e == epochs)


def best_text(best: dict) -> str | None:
    """``"0.7992 (epoch 3)"`` for the status file; None before the first validation."""
    return f"{best['irap']:.4f} (epoch {best['epoch']})" if best.get("epoch") else None


def run_fit(cfg: dict, config_id: str, seed: int, budget: dict, *, status=None, watchdog=None, context=None,
            folder: Path | None = None, train_frames=None, val_frames=None, stop_after_update: int | None = None,
            fit_position: tuple[int, int] = (1, 1)) -> dict:
    """Train one fit to completion (or to ``stop_after_update``, for the interruption test). Returns ``done.json``."""
    folder = fit_dir(cfg, config_id, seed) if folder is None else folder
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "done.json").exists():
        return core.read_json(folder / "done.json")
    device = torch.device("cuda")
    set_determinism()
    t, loss_cfg = cfg["train"], cfg["loss"]
    _, dice = model_mod.parse_config(config_id)
    loss_kwargs = {"pos_weight": float(loss_cfg["pos_weight"]),
                   "positive_threshold": float(loss_cfg["positive_threshold"]),
                   "dice_weight": float(loss_cfg["dice_weight"]) if dice else 0.0,
                   "dice_eps": float(loss_cfg["dice_eps"])}
    if model_mod.flow_loss_of(config_id) != "l1":       # "A1c", "A1g": another flow loss, common flow errors logged
        loss_kwargs |= {"flow_loss": model_mod.flow_loss_of(config_id), "flow_metrics": True,
                        "sigma": float(cfg["targets"]["sigma"])}
    aug = model_mod.augment_of(config_id)               # "A1fa": flips and quarter turns of the training frames
    crop = model_mod.crop_of(config_id)                 # "A1fm", "A1fs": 128 or 64 px crops instead of whole frames
    context = context or make_context(cfg)
    manifest, dataset, centres = context["manifest"], context["dataset"], context["centres"]
    train_frames = context["train_frames"] if train_frames is None else train_frames
    rot = model_mod.rotation_of(config_id)              # "A1fr": every training frame turned by its draw of the epoch
    train_dataset = rotation_mod.RotatedFrameDataset(cfg, manifest, centres, context["unresolved"], seed) if rot else dataset
    val_frames = context["val_frames"] if val_frames is None else val_frames
    batch, epochs, accumulate = int(budget["batch"]), int(budget["epochs"]), int(budget.get("accumulate", 1))
    amp = budget["precision"] == "float16"
    per_epoch = len(data.epoch_batches(train_frames, seed, 0, batch))
    total = per_epoch * epochs
    validate_every = int(t["validate_every"])

    net = model_mod.build_model(config_id, seed).to(device)
    net.train()
    film_info = None
    if isinstance(net, film_mod.FiLMSpotiflow):         # metadata statistics from the training frames only
        film_info = net.fit_normalization(dataset.alpha[np.asarray(train_frames)]) | {
            "where": net.where, "shuffled": net.shuffled, "mode": net.mode, "permutation_stream": film_mod.PERMUTATION_STREAM,
            "permutation_seed": [film_mod.PERMUTATION_STREAM, int(seed), "epoch"], "conditioned_layers": len(net.channels),
            "film_parameters": net.n_film_parameters, "mrad_per_pixel": film_mod.MRAD_PER_PIXEL}
    init_hash = model_mod.state_hash(net)
    optimizer = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=float(t["lr"]),
                                  weight_decay=float(t["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    state = {"update": 0, "best": {"irap": -1.0, "epoch": None}, "history": {"train": [], "val": []},
             "train_seconds": 0.0, "init_hash": init_hash}
    # A fit with another backbone than the U-Net stores what is needed to rebuild it: the description of the backbone,
    # its FiLM sites and the code revision. ``build_model(*checkpoint["fit"])`` rebuilds the model for strict loading.
    architecture = {}
    if model_mod.backbone_of(config_id) == "hrformer":
        architecture = {"architecture": {"backbone": _hrformer_info(config_id), "film_site_channels": list(getattr(net, "channels", [])), "commit": core.git_commit()}}
    checkpoint = load_checkpoint(folder)
    if checkpoint is not None:
        if checkpoint["fit"] != [config_id, seed] or checkpoint["budget"] != budget:
            raise core.StopAndAsk(f"{folder} holds a checkpoint of another fit or budget; not overwriting it.")
        if architecture and checkpoint.get("architecture", {}).get("backbone") != architecture["architecture"]["backbone"]:
            raise core.StopAndAsk(f"{folder} holds a checkpoint of another backbone description than this code builds. "
                                  "For an HRFormer-S fit trained before 31 December 2026 (BatchNorm in the flow head): "
                                  "launch/a8hrfs_migrate.py.")
        net.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        _set_rng_state(checkpoint["rng"])
        state = checkpoint["state"]
        written_by = checkpoint.get("architecture", {}).get("commit") or (state.get("revisions") or [{}])[-1].get("commit")
        core.log(f"fit {config_id}_s{seed}: resumed at update {state['update']} / {total}" + (
            f"; the checkpoint was written by code revision {str(written_by)[:8]}, this is {core.git_commit()[:8]}"
            if written_by and written_by != core.git_commit() else ""))
        # A crash between the checkpoint after a validation and its link would leave the epoch without its file.
        kept = folder / f"epoch_{state['update'] // per_epoch:02d}.pt"
        source = folder / f"resume_{state['update']:07d}.pt"
        if (cfg.get("keep_validation_checkpoints") and state["update"] and state["update"] % per_epoch == 0 and source.exists()
                and not kept.exists() and state["history"]["val"] and state["history"]["val"][-1]["update"] == state["update"]):
            os.link(source, kept)
    else:
        torch.manual_seed(ORDER_SEED_BASE + seed)
        core.write_json(folder / "init.json", {"fit": [config_id, seed], "init_state_sha256": init_hash,
                                               "budget": budget, "loss": loss_kwargs, "time": core.utc_now(),
                                               **({"film": film_info} if film_info else {}),
                                               **({"augmentation": augment_mod.info()} if aug else {}),
                                               **({"rotation": rotation_mod.info()} if rot else {}),
                                               **({"crop": crop_mod.info(crop)} if crop else {}),
                                               **({"backbone": _hrformer_info(config_id)} if model_mod.backbone_of(config_id) == "hrformer" else {}),
                                               "parameters": sum(p.numel() for p in net.parameters()),
                                               "trainable": sum(p.numel() for p in net.parameters()
                                                                if p.requires_grad)})
        core.log(f"fit {config_id}_s{seed}: start, {total} updates ({epochs} epochs x {per_epoch}), "
                 f"precision {budget['precision']}, init {init_hash[:12]}")
    state.setdefault("revisions", []).append({"update": state["update"], "commit": core.git_commit(), "time": core.utc_now()})

    # Attempts at the same update: three failures stop the run (run prompt, section 3.3). A start that was ended on
    # purpose (the service stopped with SIGINT) is not a failure; a start that ended without a trace counts as one.
    attempts_path = folder / "attempts.json"
    attempts = core.read_json(attempts_path) if attempts_path.exists() else []
    same = [a for a in attempts if a["start_update"] == state["update"] and not a.get("stopped")]
    if len(same) >= 3 and stop_after_update is None:
        core.write_json(folder / "failed.json", {"fit": [config_id, seed], "update": state["update"],
                                                 "attempts": same, "time": core.utc_now()})
        raise core.StopAndAsk(f"Fit {config_id}_s{seed} failed 3 times at update {state['update']}; see "
                              f"{folder / 'failed.json'}. After fixing the cause, delete attempts.json and "
                              "failed.json in that folder and start the service again.")
    attempts.append({"start_update": state["update"], "time": core.utc_now(), "error": None})
    core.write_json(attempts_path, attempts)

    saved = {"update": None}

    def checkpoint_now():
        # The unfinished window of the history goes with the state, so the next record after a resume covers all of
        # its updates and their time.
        state["window"] = {"terms": dict(window), "n": window_n, "seconds": window_s}
        saved["update"] = state["update"]
        save_checkpoint(folder, {"fit": [config_id, seed], "budget": budget, "model": net.state_dict(),
                                 "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                                 "rng": _rng_state(), "state": state, "time": core.utc_now(), **architecture})
        core.write_json(folder / "history.json", state["history"])

    beat = watchdog.beat if watchdog else (lambda: None)
    if watchdog:
        watchdog.active = True
        beat()
    last_save = time.time()
    (window, window_n, window_s), tick, speed = restore_window(state), time.time(), None
    try:
        while state["update"] < total:
            epoch, step = divmod(state["update"], per_epoch)
            film_mod.begin_epoch(net, dataset, train_frames, epoch)       # permuted-metadata control: a new pairing every epoch
            batches = data.epoch_batches(train_frames, seed, epoch, batch)[step:]
            if rot:
                train_dataset.epoch = epoch                 # the draws are a pure function of (seed, epoch, frame)
            for raw in data.loader(train_dataset, batches, cfg["machine"]["workers"]):
                b = data.unpack(raw, device)
                if aug:                                     # a pure function of (seed, update): the same after a restart
                    b = augment_mod.apply(b, augment_mod.ops_for(seed, state["update"], len(b["img"])))
                if crop:                                    # every frame replaced by its crops; also a pure function of (seed, update)
                    b = crop_mod.apply(b, crop_mod.offsets_for(seed, state["update"], len(b["img"]), crop), crop)
                lr = learning_rate(state["update"], total, float(t["lr"]), float(t["lr_min"]))
                for group in optimizer.param_groups:
                    group["lr"] = lr
                parts = split_parts(b, accumulate)          # each part keeps its own frame ids (FiLM metadata)
                optimizer.zero_grad(set_to_none=True)
                terms_sum = {}
                for part in parts:
                    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                        out = film_mod.forward(net, part["img"], dataset, part["frame"]) if film_info else net(part["img"])
                    terms = model_mod.spotiflow_loss(out, part, **loss_kwargs)
                    if accumulate != 1:                     # each term: sum over the part / entries of the whole step
                        terms = part_terms(terms, part, b)
                    scaler.scale(terms["loss"]).backward()
                    for key, value in terms.items():
                        terms_sum[key] = terms_sum.get(key, 0.0) + float(value.detach())
                if not np.isfinite(terms_sum["loss"]):
                    raise FloatingPointError(f"non-finite loss at update {state['update']}: {terms_sum}")
                scaler.step(optimizer)
                scaler.update()
                state["update"] += 1
                beat()
                now = time.time()                           # training time is counted update by update; a validation
                window_s += now - tick                      # and the checkpoint after it are not part of it
                tick = now
                for key, value in terms_sum.items():
                    window[key] = window.get(key, 0.0) + value
                window_n += 1
                if state["update"] % 200 == 0 or state["update"] == total:
                    rate = window_s / window_n
                    speed = rate if speed is None else 0.7 * speed + 0.3 * rate
                    state["train_seconds"] += window_s
                    state["history"]["train"].append({"update": state["update"], "lr": lr, "s_per_update": rate,
                                                      **{k: v / window_n for k, v in window.items()}})
                    window, window_n, window_s = {}, 0, 0.0
                    if status:
                        target = stop_after_update or total      # a fit stopped early on purpose reports that end
                        remaining = (target - state["update"]) * speed
                        if stop_after_update is None and state["history"]["val"]:      # the validations still to run
                            remaining += (validations_left(state["update"], per_epoch, epochs, validate_every)
                                          * float(state["history"]["val"][-1]["seconds"]))
                        fits_left = fit_position[1] - fit_position[0]
                        status.set(fit=f"{config_id}_s{seed}", fit_index=f"{fit_position[0]} of {fit_position[1]}",
                                   update=f"{state['update']} / {target}",
                                   epoch=f"{state['update'] / per_epoch:.2f} / {target / per_epoch:g}",
                                   s_per_update=round(speed, 4), eta_fit=_eta(remaining),
                                   eta_run=_eta(remaining + fits_left * target * speed),
                                   best_val_irap=best_text(state["best"]))
                at_epoch_end = state["update"] % per_epoch == 0
                epoch_done = state["update"] // per_epoch
                if at_epoch_end and (epoch_done % validate_every == 0 or state["update"] == total):
                    result = validate(cfg, net, val_frames, dataset, context["group_index"], context["n_groups"],
                                      centres, device, loss_kwargs, beat, unresolved=context.get("unresolved"),
                                      batch=int(budget.get("val_batch", 32)))
                    result |= {"epoch": epoch_done, "update": state["update"]}
                    state["history"]["val"].append(result)
                    if result["irap"] > state["best"]["irap"]:      # ties keep the earlier epoch
                        state["best"] = {"irap": result["irap"], "epoch": epoch_done, "ap": result["ap"]}
                        with core.atomic_path(folder / "best.pt") as tmp:
                            torch.save({"model": net.state_dict(), "epoch": epoch_done, "update": state["update"],
                                        "val": result, "fit": [config_id, seed]}, tmp)
                    core.log(f"fit {config_id}_s{seed}: epoch {epoch_done} val IR-AP {result['irap']:.4f} "
                             f"AP {result['ap']:.4f} (best {state['best']['irap']:.4f} at epoch "
                             f"{state['best']['epoch']}), {result['seconds']:.0f} s")
                    if status:
                        status.set(last_val_irap=f"{result['irap']:.4f} (epoch {epoch_done})",
                                   best_val_irap=best_text(state["best"]))
                    checkpoint_now()
                    if cfg.get("keep_validation_checkpoints"):      # a hard link per validated epoch (A8 study)
                        kept = folder / f"epoch_{epoch_done:02d}.pt"
                        if not kept.exists():
                            os.link(folder / f"resume_{state['update']:07d}.pt", kept)
                    last_save = tick = time.time()
                elif time.time() - last_save > 60.0 * float(t["checkpoint_minutes"]):
                    checkpoint_now()
                    last_save = time.time()
                if stop_after_update is not None and state["update"] >= stop_after_update:
                    checkpoint_now()
                    return {"stopped_at": state["update"], "state_sha256": model_mod.state_hash(net)}
    except core.StopAndAsk:
        raise
    except KeyboardInterrupt:                               # the service was stopped on purpose (KillSignal=SIGINT)
        attempts[-1]["stopped"] = True
        core.write_json(attempts_path, attempts)
        raise
    except Exception:
        attempts[-1]["error"] = traceback.format_exc()[-2000:]
        core.write_json(attempts_path, attempts)
        raise
    finally:
        if watchdog:
            watchdog.active = False

    if saved["update"] != state["update"]:                  # the checkpoint after the last validation is the final one
        checkpoint_now()
    done = {"fit": [config_id, seed], "updates": state["update"], "epochs": epochs, "budget": budget,
            "best": state["best"], "final_val": state["history"]["val"][-1], "init_state_sha256": state["init_hash"],
            "final_state_sha256": model_mod.state_hash(net), "best_checkpoint_sha256": core.sha256_file(
                folder / "best.pt"), "train_seconds": state["train_seconds"], "loss": loss_kwargs,
            "commit": core.git_commit(), "split_sha256": context["split_sha256"], "time": core.utc_now()}
    core.write_json(folder / "done.json", done)
    core.log(f"fit {config_id}_s{seed}: DONE, best val IR-AP {state['best']['irap']:.4f} at epoch "
             f"{state['best']['epoch']}")
    return done


ORDER_SEED_BASE = 2_000_003


def _hrformer_info(config_id: str) -> dict:
    """The description of the fit's own backbone (HRFormer-T or HRFormer-S), as stored in ``init.json`` and in every
    checkpoint. For HRFormer-T it is the description the fits of run a8hrf stored, so their checkpoints still resume."""
    from . import hrformer
    return hrformer.info(model_mod.variant_of(config_id))


def _eta(seconds: float) -> str:
    finish = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(time.time() + seconds))
    return f"{seconds / 3600:.1f} h ({finish})"


def make_context(cfg: dict) -> dict:
    """Everything the fits share: manifest, dataset, references, frames and group indices."""
    manifest = split.load_manifest(cfg)
    groups = {g: i for i, g in enumerate(sorted(manifest["group"].unique()))}
    summary = core.read_json(cfg["machine"]["runs"] / "split" / "split.json")
    frames = {name: data.frames_of(manifest, name) for name in ("train", "val", "test")}
    if cfg.get("smoke"):
        # Smoke test: two training crystals, every 30th validation and test frame (all groups, all angles).
        frames = {"train": frames["train"][:160], "val": frames["val"][::30],
                  "test": np.union1d(frames["test"][::30], data.example_frames(manifest))}
    from . import a8
    return {"manifest": manifest, "dataset": data.FrameDataset(cfg, manifest), "unresolved": a8.load_unresolved(cfg),
            "centres": data.load_references(cfg), "train_frames": frames["train"],
            "val_frames": frames["val"], "test_frames": frames["test"],
            "group_index": manifest["group"].map(groups).to_numpy(), "n_groups": len(groups),
            "split_sha256": summary["split_sha256"]}


def run(cfg: dict, status=None, force: bool = False) -> None:
    if not cfg.get("smoke") and not core.marker_valid(cfg, "gate", verify_hashes=False):
        raise core.StopAndAsk("Training needs the review gate first: run `python run.py gate` (or `all`).")
    budget = load_budget(cfg)
    fits = [(str(c), int(s)) for c, s in cfg["fits"]]
    context = make_context(cfg)
    per_epoch = len(data.epoch_batches(context["train_frames"], 0, 0, int(budget["batch"])))
    if "updates_per_epoch" in budget and budget["updates_per_epoch"] != per_epoch:
        raise core.StopAndAsk(f"The frozen budget was made for {budget['updates_per_epoch']} updates per epoch, the "
                              f"training frames now give {per_epoch}. Run `python run.py gate` again.")
    watchdog = Watchdog()
    for k, (config_id, seed) in enumerate(fits):
        folder = fit_dir(cfg, config_id, seed)
        if (folder / "done.json").exists():
            continue
        if status:
            status.set(fits_done=f"{sum((fit_dir(cfg, c, s) / 'done.json').exists() for c, s in fits)} of "
                                 f"{len(fits)}", fit=f"{config_id}_s{seed}")
        run_fit(cfg, config_id, seed, budget, status=status, watchdog=watchdog, context=context,
                fit_position=(k + 1, len(fits)))
    done = [core.read_json(fit_dir(cfg, c, s) / "done.json") for c, s in fits]
    if status:
        status.set(fits_done=f"{len(done)} of {len(fits)}", fit=None, update=None, epoch=None, eta_fit=None,
                   eta_run=None)
    core.write_marker(cfg, "train", inputs={"budget": budget, "split_sha256": context["split_sha256"]},
                      settings={"fits": cfg["fits"], "train": cfg["train"], "loss": cfg["loss"]},
                      outputs=[fit_dir(cfg, c, s) / "done.json" for c, s in fits],
                      extra={"best_val_irap": {f"{d['fit'][0]}_s{d['fit'][1]}": d["best"]["irap"] for d in done}})
