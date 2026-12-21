"""Stage ``benchmark``: resource benchmark on real cached data, then the frozen training budget.

It runs the real training code (:func:`train.run_fit`: data loading with workers, masked loss, checkpointing) for a
few hundred updates of the random arm with and without Soft Dice, and one full validation pass, and measures seconds
per update, GPU memory, checkpoint size and validation time. Training-only: no model is kept and nothing is scored
on test. The predeclared budget (batch 16, 50 epochs) is then written to ``budget.json`` with the precision chosen by
the float16 check; cutting it is Peyman's decision (the gate stops if the estimate exceeds its limit).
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
    tests = core.read_json(m["runs"] / "tests" / "tests.json")
    inputs = {"tests_precision": tests["precision"],
              "split": core.read_json(m["runs"] / "split" / "split.json")["split_sha256"]}
    settings = {"train": t, "loss": cfg["loss"], "fits": cfg["fits"], "updates": UPDATES}
    if not force and core.marker_valid(cfg, "benchmark", inputs=inputs, settings=settings):
        core.log("benchmark: marker valid, skipped")
        return
    context = train.make_context(cfg)
    device = torch.device("cuda")
    budget = {"batch": int(t["batch"]), "epochs": int(t["epochs"]), "accumulate": 1, "precision": tests["precision"]}
    tmp = out_dir / "tmp"
    runs = {}
    for config_id in ("C1", "C2"):
        if status:
            status.set(progress=f"benchmark: {config_id}, {UPDATES} updates")
        runs[config_id] = _measure(cfg, context, config_id, budget, tmp / config_id)
        if runs[config_id]["out_of_memory"] and budget["accumulate"] == 1:
            core.log("benchmark: batch 16 does not fit; falling back to 2 x 8 with gradient accumulation")
            budget["accumulate"] = 2
            runs[config_id] = _measure(cfg, context, config_id, budget, tmp / config_id)
        if runs[config_id]["out_of_memory"]:
            raise core.StopAndAsk("Out of GPU memory even with 2 x 8 gradient accumulation.")
        core.log(f"benchmark: {config_id}: {runs[config_id]['s_per_update']:.4f} s per update, peak "
                 f"{runs[config_id]['peak_allocated_GB']:.2f} GB allocated")
    # One full validation pass with the benchmark model (decode and IR-AP on the CPU side included).
    net = model_mod.build_model("C1", 0).to(device)
    checkpoint = train.load_checkpoint(tmp / "C1")
    net.load_state_dict(checkpoint["model"])
    loss_kwargs = {"pos_weight": float(cfg["loss"]["pos_weight"]),
                   "positive_threshold": float(cfg["loss"]["positive_threshold"]), "dice_weight": 0.0,
                   "dice_eps": float(cfg["loss"]["dice_eps"])}
    val = train.validate(cfg, net, context["val_frames"], context["dataset"], context["group_index"],
                         context["n_groups"], context["centres"], device, loss_kwargs, None)
    shutil.rmtree(tmp, ignore_errors=True)

    per_epoch = int(np.ceil(len(context["train_frames"]) / budget["batch"]))
    updates = per_epoch * budget["epochs"]
    n_val = budget["epochs"] // int(t["validate_every"])
    fits = [(str(c), int(s)) for c, s in cfg["fits"]]
    seconds = sum(updates * runs["C2" if c.endswith("2") else "C1"]["s_per_update"] + n_val * val["seconds"]
                  for c, _ in fits)
    best_mb = 47.5
    summary = {
        "budget": budget, "updates_per_epoch": per_epoch, "updates_per_fit": updates,
        "training_frames": int(len(context["train_frames"])), "validation_frames": int(len(context["val_frames"])),
        "runs": runs, "validation": {"seconds": val["seconds"], "candidates_per_frame": val["candidates_per_frame"],
                                     "validations_per_fit": n_val, "irap_after_benchmark_updates": val["irap"]},
        "hours_per_fit": {k: (updates * runs[k]["s_per_update"] + n_val * val["seconds"]) / 3600 for k in runs},
        "fits": len(fits), "total_gpu_hours": seconds / 3600, "total_days": seconds / 86400,
        "disk_GB": {"resume_checkpoints_all_fits": 2 * len(fits) * runs["C1"]["resume_checkpoint_MB"] / 1e3,
                    "best_checkpoints_all_fits": len(fits) * best_mb / 1e3},
        "gpu": core.gpu_info(), "note": "seconds per update are medians over 200-update windows after the first; "
        "the random arm stands for all five starting points (same architecture and data path)",
    }
    core.write_json(out_dir / "benchmark.json", summary)
    core.write_json(out_dir / "budget.json", budget)
    core.log(f"benchmark: {summary['total_days']:.2f} days for {len(fits)} fits ({updates} updates each); budget "
             f"frozen: {budget}")
    core.write_marker(cfg, "benchmark", inputs=inputs, settings=settings,
                      outputs=[out_dir / "benchmark.json", out_dir / "budget.json"],
                      extra={"total_days": summary["total_days"], "budget": budget})
