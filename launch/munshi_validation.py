#!/usr/bin/env python
"""Adapted Munshi et al. (2022) intensity-weighted accuracy of one fit on the VALIDATION frames, per pattern.

    python launch/munshi_validation.py [FIT]          # FIT like C1_s0; default: the fit now training

Interim look while the study runs; the final numbers come from the report stage (section 13 of REPORT.md), which
uses the thresholds frozen on validation and the saved candidates. Here the checkpoint is the fit's ``best.pt`` (the
study's rule: best validation IR-AP so far) and the two operating thresholds are recomputed for that checkpoint with
the study's own rule (:func:`bragg_spotiflow.evaluate.choose_thresholds`). Read-only on the fit; it never reads the
test split and never writes under ``predictions/`` or ``results/``. It shares the GPU with training for about half a
minute.

Output in ``<runs>/review/munshi/``: ``<FIT>_epoch<E>__val__<threshold>.parquet`` (one row per pattern),
``<FIT>_epoch<E>.json`` (summary), ``<FIT>_epoch<E>.png`` and ``<FIT>_epoch<E>.md``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bragg_spotiflow import core, evaluate, metrics, munshi_eval, train  # noqa: E402
from bragg_spotiflow import model as model_mod  # noqa: E402


def main() -> None:
    cfg = core.load_config()
    runs = cfg["machine"]["runs"]
    name = sys.argv[1] if len(sys.argv) > 1 else core.read_json(runs / "status.json").get("fit")
    config_id, seed = name.split("_s")
    best = torch.load(runs / "fits" / name / "best.pt", map_location="cpu", weights_only=False)
    device = torch.device("cuda")
    net = model_mod.build_model(config_id, int(seed))
    net.load_state_dict(best["model"])
    net = net.to(device).eval()
    context = train.make_context(cfg)
    val = context["val_frames"]
    pred, _ = train.predict(cfg, net, val, context["dataset"], device)
    del net
    torch.cuda.empty_cache()
    group_ids = np.unique(context["group_index"][val])
    local = np.full(context["n_groups"], -1)
    local[group_ids] = np.arange(len(group_ids))
    scored = metrics.score(pred, val, local[context["group_index"][val]], len(group_ids), context["centres"],
                           radius=float(cfg["decode"]["match_radius_px"]))
    v3 = metrics.load_v3(cfg)
    weights = v3.reference_weights(scored.ref_strength, scored.ref_frame, scored.frame_group, scored.n_groups,
                                   metrics.PRIMARY)
    chosen = evaluate.choose_thresholds(scored, weights.weight, float(cfg["decode"]["max_fp_per_frame"]))
    point = metrics.point_scores(scored)

    manifest = context["manifest"]
    inputs = munshi_eval.frame_inputs(cfg, manifest, val)
    groups = sorted(manifest.set_index("frame").loc[val, "group"].unique())
    mult = evaluate.multiplicities(len(groups), int(cfg["evaluate"]["bootstrap_draws"]),
                                   int(cfg["evaluate"]["bootstrap_seed"]))
    tag = f"{name}_epoch{best['epoch']}"
    folder = runs / "review" / "munshi"
    summary = {"fit": name, "checkpoint": f"best.pt (epoch {best['epoch']}, update {best['update']})",
               "fit_finished": (runs / "fits" / name / "done.json").exists(), "set": "val", "patterns": int(len(val)),
               "groups": len(groups), "definition": munshi_eval.DEFINITION, "commit": core.git_commit(),
               "time": core.utc_now(), "study_scores": {"val_irap": point["irap"], "val_ap": point["ap"]},
               "operating": {}}
    tables = {}
    for operating in munshi_eval.OPERATING:
        threshold = chosen[operating]["threshold"]
        table = munshi_eval.frame_table(inputs, manifest, context["centres"], pred, val, threshold)
        tables[operating] = table
        with core.atomic_path(folder / f"{tag}__val__{operating}.parquet") as tmp:
            table.to_parquet(tmp, index=False)
        entry = {"threshold": chosen[operating], **munshi_eval.summarize(table),
                 "interval": {k: munshi_eval.interval(munshi_eval.draw_means(table, k, groups, mult))
                              for k in munshi_eval.VALUES},
                 "by_angle": {f"{a:g}": munshi_eval.summarize(t) for a, t in table.groupby("alpha_mrad")},
                 "by_angle_and_thickness": {
                     f"{a:g} mrad, {lo}-{hi} A": munshi_eval.summarize(t[(t["thickness_A"] >= lo)
                                                                          & (t["thickness_A"] <= hi)])
                     for a, t in table.groupby("alpha_mrad") for lo, hi in ((20, 100), (120, 300), (320, 500))}}
        summary["operating"][operating] = entry
    core.write_json(folder / f"{tag}.json", summary)

    # Figure: per-pattern values at the F1 threshold.
    table = tables["f1"]
    angles = sorted(table["alpha_mrad"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for j, key in enumerate(munshi_eval.VALUES):
        data = [table.loc[table["alpha_mrad"] == a, key].dropna().to_numpy() for a in angles]
        positions = np.arange(len(angles)) + (j - 1.5) * 0.2
        box = axes[0].boxplot(data, positions=positions, widths=0.17, patch_artist=True, showfliers=False)
        for patch in box["boxes"]:
            patch.set_facecolor(("tab:blue", "tab:green", "tab:red", "tab:orange")[j])
        axes[0].plot([], [], "s", color=("tab:blue", "tab:green", "tab:red", "tab:orange")[j],
                     label=("Accuracy", "TP_int", "FP_int", "FN_int")[j])
    axes[0].set_xticks(range(len(angles)))
    axes[0].set_xticklabels([f"{a:g} mrad" for a in angles])
    axes[0].set_ylim(0, 1)
    axes[0].legend(frameon=False, ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    axes[0].set_title("Per diffraction pattern (box = quartiles, line = median)", fontsize=10)
    for a, color in zip(angles, ("tab:blue", "tab:orange", "tab:green")):
        sub = table[table["alpha_mrad"] == a].groupby("thickness_A")["accuracy"].mean()
        axes[1].plot(sub.index, sub.to_numpy(), "o-", color=color, label=f"{a:g} mrad", ms=3)
    axes[1].set_xlabel("Thickness (Å)")
    axes[1].set_ylabel("Mean accuracy over patterns")
    axes[1].set_ylim(0, 1)
    axes[1].legend(frameon=False)
    axes[1].set_title("Accuracy against thickness", fontsize=10)
    per_crystal = table.groupby("crystal")["accuracy"].mean().sort_values()
    axes[2].barh(range(len(per_crystal)), per_crystal.to_numpy(), color="0.5")
    axes[2].set_yticks(range(len(per_crystal)))
    axes[2].set_yticklabels([c[:8] for c in per_crystal.index], fontsize=7)
    axes[2].set_xlim(0, 1)
    axes[2].set_title("Mean accuracy per validation crystal", fontsize=10)
    state = "finished fit" if summary["fit_finished"] else "fit still training"
    fig.suptitle(f"Adapted Munshi et al. accuracy on VALIDATION: {name}, {summary['checkpoint']}, {state}; F1 "
                 f"threshold p = {chosen['f1']['probability']:.2f}.\nPredicted intensity = background-subtracted disk "
                 "sum in linear dataMeas; reference intensity = A7 I_G in dataPots. Not a test result.", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    with core.atomic_path(folder / f"{tag}.png") as tmp:
        fig.savefig(tmp, dpi=110, format="png")
    plt.close(fig)

    # Short text summary.
    def line(entry, label):
        return [label, entry["patterns"], entry["accuracy_defined"]] + [
            "n/a" if entry[k] is None else f"{entry[k]:.3f}" for k in munshi_eval.VALUES]
    text = [f"# Adapted Munshi et al. (2022) accuracy on validation: {name}", "",
            f"{summary['checkpoint']}, {state}. {len(val)} validation patterns, {len(groups)} crystal groups. "
            f"Study scores of this checkpoint: IR-AP {point['irap']:.3f}, AP {point['ap']:.3f}. Generated "
            f"{summary['time']} (commit `{summary['commit'][:12]}`). Validation only; not a test result.", ""]
    text += [f"- {k.replace('_', ' ')}: {v}" for k, v in munshi_eval.DEFINITION.items()] + [""]
    for operating, title in (("f1", "F1 threshold"), ("fp_cap", "FP-cap threshold (50 false positives per frame)")):
        e = summary["operating"][operating]
        t = e["threshold"]
        text += [f"## {title}: probability {t['probability']:.3f}", ""]
        ci = e["interval"]["accuracy"]
        text += [f"Accuracy, mean over patterns: {munshi_eval._ci(ci)} (95% whole-group bootstrap interval).", ""]
        rows = [line(e, "all")] + [line(v, f"{k} mrad") for k, v in e["by_angle"].items()]
        rows += [line(v, k) for k, v in e["by_angle_and_thickness"].items()]
        text += munshi_eval._table(["Patterns", "n", "accuracy defined", "Accuracy", "TP_int", "FP_int", "FN_int"],
                                   rows)
    core.write_text(folder / f"{tag}.md", "\n".join(text))
    print(folder / f"{tag}.md")
    print("\n".join(text))


if __name__ == "__main__":
    main()
