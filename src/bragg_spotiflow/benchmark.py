"""Stage ``benchmark``: resource benchmark on real cached data, then the frozen training budget.

It runs the real training code (:func:`train.run_fit`: data loading with workers, masked loss, checkpointing) for a
few hundred updates of the random arm with and without Soft Dice, and one full validation pass, and measures seconds
per update, GPU memory, checkpoint size and validation time, in float16 mixed precision and in float32. Training-only:
no model is kept and nothing is scored on test. The gate then freezes the predeclared budget (batch 16, 50 epochs)
with the chosen precision in ``budget.json``; cutting the budget is Peyman's decision.
"""

import shutil
import time

import numpy as np
import torch

from . import core, train
from . import model as model_mod

UPDATES = 800


def _measure(cfg: dict, context: dict, config_id: str, budget: dict, folder) -> dict:
    shutil.rmtree(folder, ignore_errors=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    try:
        train.run_fit(cfg, config_id, 0, budget, context=context, folder=folder, stop_after_update=UPDATES)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        shutil.rmtree(folder, ignore_errors=True)
        return {"out_of_memory": True}
    history = core.read_json(folder / "history.json")["train"]
    rates = [h["s_per_update"] for h in history[1:]]            # the first 200 updates include start-up
    checkpoint = sorted(folder.glob("resume_*.pt"))[-1]
    return {"out_of_memory": False, "updates": UPDATES, "s_per_update": float(np.median(rates)),
            "s_per_update_windows": [round(h["s_per_update"], 4) for h in history],
            "wall_seconds": time.time() - start, "loss_first_window": history[0]["loss"],
            "loss_last_window": history[-1]["loss"],
            "peak_allocated_GB": torch.cuda.max_memory_allocated() / 1e9,
            "peak_reserved_GB": torch.cuda.max_memory_reserved() / 1e9,
            "resume_checkpoint_MB": checkpoint.stat().st_size / 1e6}


def run(cfg: dict, status=None, force: bool = False) -> None:
    m, t = cfg["machine"], cfg["train"]
    out_dir = m["runs"] / "benchmark"
    inputs = {"split": core.read_json(m["runs"] / "split" / "split.json")["split_sha256"]}
    settings = {"train": {k: v for k, v in t.items() if k != "precision"}, "loss": cfg["loss"], "fits": cfg["fits"],
                "updates": UPDATES}
    if not force and core.marker_valid(cfg, "benchmark", inputs=inputs, settings=settings):
        core.log("benchmark: marker valid, skipped")
        return
    context = train.make_context(cfg)
    device = torch.device("cuda")
    tmp = out_dir / "tmp"
    accumulate, runs = 1, {}
    while True:
        runs, oom = {}, False
        for precision in ("float16", "float32"):
            for config_id in ("C1", "C2"):
                if status:
                    status.set(progress=f"benchmark: {config_id} in {precision}, {UPDATES} updates")
                budget = {"batch": int(t["batch"]), "epochs": int(t["epochs"]), "accumulate": accumulate,
                          "precision": precision}
                result = _measure(cfg, context, config_id, budget, tmp / f"{config_id}_{precision}")
                oom |= result["out_of_memory"]
                if oom:
                    break
                runs[f"{config_id}/{precision}"] = result
                core.log(f"benchmark: {config_id} {precision}: {result['s_per_update']:.4f} s per update, peak "
                         f"{result['peak_allocated_GB']:.2f} GB allocated")
            if oom:
                break
        if not oom:
            break
        if accumulate == 2:
            raise core.StopAndAsk("Out of GPU memory even with 2 x 8 gradient accumulation.")
        core.log("benchmark: batch 16 does not fit; falling back to 2 x 8 with gradient accumulation")
        accumulate = 2
    # One full validation pass with a benchmark model (decode and IR-AP on the CPU side included).
    # Both precisions saw the same batches from the same initial state, so their validation scores after the
    # benchmark updates show whether float16 changes early training in practice.
    loss_kwargs = {"pos_weight": float(cfg["loss"]["pos_weight"]),
                   "positive_threshold": float(cfg["loss"]["positive_threshold"]), "dice_weight": 0.0,
                   "dice_eps": float(cfg["loss"]["dice_eps"])}
    after = {}
    for precision in ("float16", "float32"):
        net = model_mod.build_model("C1", 0).to(device)
        net.load_state_dict(train.load_checkpoint(tmp / f"C1_{precision}")["model"])
        val = train.validate(cfg, net, context["val_frames"], context["dataset"], context["group_index"],
                             context["n_groups"], context["centres"], device, loss_kwargs, None)
        after[precision] = {"val_irap": val["irap"], "val_ap": val["ap"], "val_loss": val["loss_loss"],
                            "train_loss_windows": {c: [runs[f"{c}/{precision}"]["loss_first_window"],
                                                      runs[f"{c}/{precision}"]["loss_last_window"]]
                                                   for c in ("C1", "C2")}}
        del net
    shutil.rmtree(tmp, ignore_errors=True)

    per_epoch = int(np.ceil(len(context["train_frames"]) / int(t["batch"])))
    updates = per_epoch * int(t["epochs"])
    n_val = int(t["epochs"]) // int(t["validate_every"])
    fits = [(str(c), int(s)) for c, s in cfg["fits"]]
    estimates = {}
    for precision in ("float16", "float32"):
        per_fit = {c: (updates * runs[f"{c}/{precision}"]["s_per_update"] + n_val * val["seconds"]) / 3600
                   for c in ("C1", "C2")}
        hours = sum(per_fit["C2" if c.endswith("2") else "C1"] for c, _ in fits)
        estimates[precision] = {"hours_per_fit": per_fit, "total_gpu_hours": hours, "total_days": hours / 24,
                                "peak_allocated_GB": max(runs[f"{c}/{precision}"]["peak_allocated_GB"]
                                                         for c in ("C1", "C2")),
                                "peak_reserved_GB": max(runs[f"{c}/{precision}"]["peak_reserved_GB"]
                                                        for c in ("C1", "C2"))}
    summary = {
        "batch": int(t["batch"]), "epochs": int(t["epochs"]), "accumulate": accumulate,
        "updates_per_epoch": per_epoch, "updates_per_fit": updates,
        "training_frames": int(len(context["train_frames"])), "validation_frames": int(len(context["val_frames"])),
        "runs": runs, "validation": {"seconds": val["seconds"], "candidates_per_frame": val["candidates_per_frame"],
                                     "validations_per_fit": n_val, "irap_after_benchmark_updates": val["irap"]},
        "estimates": estimates, "fits": len(fits), "after_benchmark_updates": after,
        "disk_GB": {"resume_checkpoints_all_fits": 2 * len(fits) * runs["C1/float32"]["resume_checkpoint_MB"] / 1e3,
                    "best_checkpoints_all_fits": len(fits) * 47.5 / 1e3},
        "gpu": core.gpu_info(), "note": "seconds per update are medians over 200-update windows after the first; "
        "the random arm stands for all five starting points (same architecture and data path); C1 = Spotiflow loss, "
        "C2 = with Soft Dice",
    }
    core.write_json(out_dir / "benchmark.json", summary)
    core.log("benchmark: total for {} fits: {}".format(len(fits), ", ".join(
        f"{p} {e['total_days']:.2f} days" for p, e in estimates.items())))
    core.write_marker(cfg, "benchmark", inputs=inputs, settings=settings, outputs=[out_dir / "benchmark.json"],
                      extra={"total_days": {p: e["total_days"] for p, e in estimates.items()}})
