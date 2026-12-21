#!/usr/bin/env python
"""Write ``<runs>/PROGRESS.md`` and ``<runs>/progress.png``: how the fits are training so far.

Read-only on the fit folders (``history.json`` is rewritten by the training service at every checkpoint and
validation, ``done.json`` when a fit ends). Run by ``spotiflow-progress.timer`` every 15 minutes; safe to run by hand:

    python launch/progress.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bragg_spotiflow import core  # noqa: E402

INIT = {"A": "general", "B": "synth_complex", "C": "random", "D": "fluo_live", "E": "hybiss"}
COLORS = {"A": "tab:blue", "B": "tab:orange", "C": "tab:gray", "D": "tab:red", "E": "tab:green"}


def main() -> None:
    cfg = core.load_config()
    runs = cfg["machine"]["runs"]
    status = core.read_json(runs / "status.json") if (runs / "status.json").exists() else {}
    fits = [(str(c), int(s)) for c, s in cfg["fits"]]
    epochs = list(range(int(cfg["train"]["validate_every"]), int(cfg["train"]["epochs"]) + 1,
                        int(cfg["train"]["validate_every"])))
    rows, curves = [], {}
    for config_id, seed in fits:
        name = f"{config_id}_s{seed}"
        folder = runs / "fits" / name
        history = None
        try:
            if (folder / "history.json").exists():
                history = core.read_json(folder / "history.json")
        except ValueError:
            history = None                                   # being rewritten; next run will read it
        done = (folder / "done.json").exists()
        state = "done" if done else ("running" if status.get("fit") == name else ("started" if history else "waiting"))
        val = {v["epoch"]: v for v in (history or {}).get("val", [])}
        train = (history or {}).get("train", [])
        best = max(val.values(), key=lambda v: v["irap"]) if val else None
        rows.append([name, INIT[config_id[0]], "Soft Dice" if config_id[1] == "2" else "Spotiflow", state,
                     f"{train[-1]['update']:,}" if train else "", f"{train[-1]['base']:.3f}" if train else "",
                     f"{best['irap']:.4f} (epoch {best['epoch']})" if best else ""]
                    + [f"{val[e]['irap']:.3f}" if e in val else "" for e in epochs])
        if history:
            curves[name] = history
    lines = ["# Training progress", "", f"Written {core.utc_now()} by `launch/progress.py` (every 15 minutes).", "",
             f"- Service state: **{status.get('state')}**, stage {status.get('stage')}, fit {status.get('fit')}, "
             f"update {status.get('update')}, epoch {status.get('epoch')}.",
             f"- Speed: {status.get('s_per_update')} s per update. This fit ends in {status.get('eta_fit')}; all fits "
             f"in {status.get('eta_run')}.", f"- Fits finished: {status.get('fits_done')}.", "",
             "Validation IR-AP (20 validation crystals, 1,500 frames) at each validated epoch. Higher is better. It is "
             "a ranking score, not the share of peaks found. The test set stays closed until every fit is finished.",
             "", "| Fit | Start | Loss | State | Updates | Training loss (last 200 updates, without Dice) | Best "
             "validation IR-AP | " + " | ".join(f"ep {e}" for e in epochs) + " |",
             "| " + " | ".join("---" for _ in range(7 + len(epochs))) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    lines += ["", "Figure: `progress.png` beside this file (training loss and validation IR-AP of every fit started).",
              ""]
    core.write_text(runs / "PROGRESS.md", "\n".join(lines))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name, history in curves.items():
        c = name.split("_s")[0]
        style = {"color": COLORS[c[0]], "ls": "-" if c[1] == "1" else "--", "lw": 1.1, "alpha": 0.85}
        t, v = history.get("train", []), history.get("val", [])
        if t:
            axes[0].plot([h["update"] for h in t], [h["base"] for h in t], label=f"{name} ({INIT[c[0]]})", **style)
        if v:
            axes[1].plot([h["epoch"] for h in v], [h["irap"] for h in v], marker="o", ms=3,
                         label=f"{name} ({INIT[c[0]]})", **style)
    axes[0].set(xlabel="update", ylabel="training loss without the Dice term (mean of 200 updates)", yscale="log",
                title="Training loss")
    axes[1].set(xlabel="epoch", ylabel="validation IR-AP", title="Validation IR-AP (solid: Spotiflow loss, dashed: "
                "with Soft Dice)")
    for ax in axes:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, ncol=2)
    with core.atomic_path(runs / "progress.png") as tmp:
        fig.savefig(tmp, dpi=110, format="png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
