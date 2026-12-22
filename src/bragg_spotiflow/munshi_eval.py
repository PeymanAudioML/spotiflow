"""Adapted Munshi et al. (2022) intensity-weighted accuracy for the study's fits (added 22 December 2026).

An addition to the planned evaluation: it reads the candidates the ``thresholds`` and ``test`` stages already saved
(``predictions/<fit>/<set>.npy``) and the thresholds frozen in ``results/thresholds.json``. It changes no prediction,
threshold, table or figure of the plan, and it never computes test candidates itself, so it cannot open the test set.

For every fit, frame set (``val``, ``test``) and operating threshold (``f1``, ``fp_cap``) it writes one row per
diffraction pattern to ``results/munshi/<fit>__<set>__<threshold>.parquet`` (the four values of
:func:`bragg_spotiflow.munshi.intensity_accuracy`, the counts and the sums), and ``results/munshi/summary.json``:
means over the patterns where a value is defined (undefined patterns are counted, not filled in), by angle, the
means of seeds 0 and 1 per configuration and the planned contrasts, with whole-group bootstrap intervals drawn with
the same resamples as the main report.

The intensity definitions are those of :mod:`bragg_spotiflow.munshi`; ``reports/munshi_adaptation.md`` documents them
and their limits.
"""

import h5py
import numpy as np
import pandas as pd

from . import core, munshi

SETS = ("val", "test")
OPERATING = ("f1", "fp_cap")
VALUES = ("accuracy", "tp_int", "fp_int", "fn_int")
TITLE = "Intensity-weighted accuracy (adaptation of Munshi et al. 2022)"
DEFINITION = {
    "reference": "Munshi et al., npj Comput. Mater. 8, 254 (2022), p. 3, Eqs. (1)-(4); adapted, not the paper's number",
    "equations": "TP_int = T / P, FP_int = F / P, FN_int = M / G, Accuracy = TP_int / (TP_int + FP_int + FN_int)",
    "matching": "pairs within 0.05 1/A (inclusive; 2.5 px at 0.02 1/A per pixel) taken from the shortest distance to "
                "the longest, each peak used once",
    "ground_truth_intensity": "A7 I_G on dataPots: blurred (sigma 0.5 px) height at the refined centre above the "
                              "median of the ring 3..7 px",
    "predicted_intensity": "linear dataMeas minus the radial background (10th percentile of each integer-radius ring "
                           "about pixel (128, 128)), summed over the disk of nominal radius alpha / (lambda dq) at "
                           "the pixel nearest the predicted centre, floored at zero",
    "aggregation": "mean over diffraction patterns where the value is defined; undefined patterns are counted",
}


def frame_inputs(cfg: dict, manifest: pd.DataFrame, frames) -> dict:
    """Per frame: linear ``dataMeas`` minus its radial background (float32), disk radius and the file's q axes."""
    rows = manifest.set_index("frame").loc[np.asarray(frames)]
    out = {}
    for relpath, sub in rows.groupby("relpath", sort=True):
        with h5py.File(cfg["machine"]["data_root"] / relpath, "r") as handle:
            meas = handle["dataMeas"][()]
            q_row, q_col = handle["qx"][()].ravel(), handle["qy"][()].ravel()
        for frame, row in sub.iterrows():
            plane = meas[:, :, int(row["depth_index"])].astype(np.float64)
            out[int(frame)] = {"residual": (plane - munshi.radial_background(plane)).astype(np.float32),
                               "radius": munshi.disk_radius_px(float(row["alpha_mrad"])),
                               "q_row": q_row, "q_col": q_col}
    return out


def frame_table(inputs: dict, manifest: pd.DataFrame, centres: dict, pred: np.ndarray, frames,
                threshold: float) -> pd.DataFrame:
    """One row per diffraction pattern: the four values, counts and sums, at ``score >= threshold``."""
    frames = np.asarray(frames)
    meta = manifest.set_index("frame").loc[frames]
    order = np.argsort(pred["frame"], kind="stable")
    sorted_frames = pred["frame"][order]
    rows = []
    for frame, crystal, group, alpha, thickness in zip(frames.tolist(), meta["crystal"], meta["group"],
                                                       meta["alpha_mrad"], meta["thickness_A"]):
        a, b = np.searchsorted(sorted_frames, [frame, frame + 1])
        cand = pred[order[a:b]]
        cand = cand[cand["score"] >= threshold]
        item = inputs[frame]
        c, e = centres["start"][frame], centres["start"][frame + 1]
        intensity = munshi.disk_intensity(item["residual"], cand["row"], cand["col"], item["radius"])
        result = munshi.intensity_accuracy(
            munshi.to_reciprocal(np.column_stack([cand["row"], cand["col"]]), item["q_row"], item["q_col"]),
            munshi.to_reciprocal(np.column_stack([centres["row"][c:e], centres["col"][c:e]]), item["q_row"],
                                 item["q_col"]),
            intensity, centres["I_G"][c:e])
        undefined = "; ".join(f"{k}: {v}" for k, v in sorted(result.pop("undefined").items()))
        result.pop("pred_intensity_missing")
        rows.append({"frame": frame, "crystal": crystal, "group": group, "alpha_mrad": float(alpha),
                     "thickness_A": int(thickness), **{k: (np.nan if v is None else v) for k, v in result.items()},
                     "undefined": undefined})
    return pd.DataFrame(rows)


def _mean(values: pd.Series):
    values = values.dropna()
    return float(values.mean()) if len(values) else None


def summarize(table: pd.DataFrame) -> dict:
    """Means over the patterns where each value is defined, and how many patterns that is."""
    out = {"patterns": int(len(table)), "tp": int(table["tp"].sum()), "fp": int(table["fp"].sum()),
           "fn": int(table["fn"].sum())}
    for key in VALUES:
        out[key] = _mean(table[key])
        out[f"{key}_defined"] = int(table[key].notna().sum())
    return out


def draw_means(table: pd.DataFrame, key: str, groups: list, multiplicity: np.ndarray) -> np.ndarray:
    """Mean of ``key`` over defined patterns for every row of ``multiplicity`` (row 0 = all groups once)."""
    defined = table[table[key].notna()]
    total = defined.groupby("group")[key].sum().reindex(groups, fill_value=0.0).to_numpy()
    count = defined.groupby("group")[key].count().reindex(groups, fill_value=0).to_numpy(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (multiplicity @ total) / (multiplicity @ count)


def interval(values: np.ndarray) -> dict:
    draws = values[1:][np.isfinite(values[1:])]
    if not np.isfinite(values[0]) or not len(draws):
        return {"point": None, "lo": None, "hi": None, "draws_defined": int(len(draws))}
    return {"point": float(values[0]), "lo": float(np.quantile(draws, 0.025)), "hi": float(np.quantile(draws, 0.975)),
            "draws_defined": int(len(draws))}


def contrast_pairs() -> dict:
    pairs = {"initialization": [(f"{x}{loss}", f"C{loss}") for loss in ("1", "2") for x in ("D", "A", "B", "E")],
             "dice": [(f"{x}2", f"{x}1") for x in ("A", "B", "C", "D", "E")]}
    return pairs


def analyse_set(cfg: dict, context: dict, which: str, frames: np.ndarray, thresholds: dict, fits: list,
                load_pred, status=None) -> dict:
    """Tables and summary of one frame set. ``load_pred(name) -> candidates``; ``thresholds[name][operating]``."""
    from .evaluate import multiplicities                      # the resamples of the main report
    runs, manifest = cfg["machine"]["runs"], context["manifest"]
    inputs = frame_inputs(cfg, manifest, frames)
    groups = sorted(manifest.set_index("frame").loc[frames, "group"].unique())
    mult = multiplicities(len(groups), int(cfg["evaluate"]["bootstrap_draws"]), int(cfg["evaluate"]["bootstrap_seed"]))
    out = {"patterns": int(len(frames)), "groups": len(groups), "fits": {}, "configurations": {}, "contrasts": {}}
    draws = {}
    for k, name in enumerate(fits):
        if status:
            status.set(progress=f"munshi: {which} {k + 1} / {len(fits)} ({name})")
        pred = load_pred(name)
        out["fits"][name] = {}
        for operating in OPERATING:
            threshold = float(thresholds[name][operating])
            table = frame_table(inputs, manifest, context["centres"], pred, frames, threshold)
            with core.atomic_path(runs / "results" / "munshi" / f"{name}__{which}__{operating}.parquet") as tmp:
                table.to_parquet(tmp, index=False)
            entry = {"threshold": threshold, **summarize(table),
                     "by_angle": {f"{a:g}": summarize(t) for a, t in table.groupby("alpha_mrad")}}
            out["fits"][name][operating] = entry
            for key in VALUES:
                draws[name, operating, key] = draw_means(table, key, groups, mult)
            for angle, t in table.groupby("alpha_mrad"):
                draws[name, operating, f"accuracy@{angle:g}"] = draw_means(t, "accuracy", groups, mult)
    configs = sorted({name.split("_s")[0] for name in fits})
    keys = list(VALUES) + [f"accuracy@{a:g}" for a in sorted(manifest.set_index("frame").loc[frames, "alpha_mrad"]
                                                             .unique())]
    mean_draws = {}
    for config in configs:
        seeds = [f"{config}_s{s}" for s in (0, 1) if f"{config}_s{s}" in fits]
        if len(seeds) < 2:
            continue
        out["configurations"][config] = {}
        for operating in OPERATING:
            entry = {}
            for key in keys:
                mean_draws[config, operating, key] = np.mean([draws[s, operating, key] for s in seeds], axis=0)
                entry[key] = interval(mean_draws[config, operating, key])
            out["configurations"][config][operating] = entry
    for family, pairs in contrast_pairs().items():
        out["contrasts"][family] = {}
        for a, b in pairs:
            if (a, "f1", "accuracy") in mean_draws and (b, "f1", "accuracy") in mean_draws:
                out["contrasts"][family][f"{a}-{b}"] = {
                    operating: {key: interval(mean_draws[a, operating, key] - mean_draws[b, operating, key])
                                for key in VALUES} for operating in OPERATING}
    return out


def run(cfg: dict, status=None) -> dict | None:
    """Compute the adapted accuracy for every set whose candidates are saved; ``None`` if thresholds are not frozen."""
    from . import train
    from .evaluate import all_fits, fit_name, prediction_path
    runs = cfg["machine"]["runs"]
    frozen_path = runs / "results" / "thresholds.json"
    if not frozen_path.exists():
        core.log("munshi: results/thresholds.json does not exist yet; nothing computed")
        return None
    frozen = core.read_json(frozen_path)
    fits = [fit_name(c, s) for c, s in all_fits(cfg)]
    thresholds = {name: {op: frozen["fits"][name]["thresholds"][op]["threshold"] for op in OPERATING}
                  for name in fits}
    context = train.make_context(cfg)
    summary = {"definition": DEFINITION, "thresholds_sha256": core.sha256_file(frozen_path),
               "commit": core.git_commit(), "time": core.utc_now(), "sets": {}}
    for which in SETS:
        if not all(prediction_path(cfg, name, which).exists() for name in fits):
            core.log(f"munshi: saved candidates of set {which} are not complete; set skipped")
            continue
        summary["sets"][which] = analyse_set(cfg, context, which, context[f"{which}_frames"], thresholds, fits,
                                             lambda name, w=which: np.load(prediction_path(cfg, name, w)), status)
        core.log(f"munshi: set {which} done ({len(fits)} fits)")
    core.write_json(runs / "results" / "munshi" / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------------------------------------------------
# Report section and figure
# ---------------------------------------------------------------------------------------------------------------------


def _fmt(x, digits=3, sign=False) -> str:
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"


def _ci(entry: dict, sign=False) -> str:
    return f"{_fmt(entry['point'], sign=sign)} [{_fmt(entry['lo'], sign=sign)}, {_fmt(entry['hi'], sign=sign)}]"


def _table(header: list, rows: list) -> list:
    return ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"] + [
        "| " + " | ".join(str(c) for c in row) + " |" for row in rows] + [""]


def section(summary: dict, number: int, figure: str | None, labels: dict | None = None) -> list:
    """Markdown lines of the report section. ``labels[config]`` is a display name for a configuration."""
    labels = labels or {}
    which = "test" if "test" in summary["sets"] else next(iter(summary["sets"]), None)
    lines = [f"## {number}. {TITLE}", ""]
    if which is None:
        return lines + ["_No frame set had saved candidates; nothing was computed._", ""]
    d, s = summary["definition"], summary["sets"][which]
    lines += [
        "An addition requested on 22 December 2026, after the plan was fixed. It changes no training or evaluation "
        "setting and no number above: it is computed from the same saved candidates at the same thresholds, which "
        "were frozen on validation.", "",
        f"- Source: {d['reference']}.",
        f"- {d['equations']}, with P and G the summed intensities of all predicted and all reference peaks, T and F "
        "those of matched and unmatched predictions, and M that of missed references.",
        f"- Matching (this metric only): {d['matching']}. The study's own matcher (ranked by score, 2 px) is "
        "untouched, so the counts here can differ slightly from the tables above.",
        f"- Reference intensity: {d['ground_truth_intensity']}.",
        f"- Predicted intensity: {d['predicted_intensity']}. A7's point estimator is not used for predictions: its "
        "background ring (3 to 7 px) lies inside a 4 mrad disk (radius 10.2 px), where it returns zero.",
        "- Why this is an adaptation: the detector gives centres and a confidence, no intensity, and the paper's "
        "prediction and reference intensities are not both available here. Predicted intensities come from the "
        "diffraction pattern and reference intensities from the projected potential. Each of TP_int and FP_int is a "
        "fraction of P and FN_int is a fraction of G, so the two scales are never mixed in one ratio.",
        f"- Values are per diffraction pattern; the table gives the {d['aggregation']}.", "",
        f"Set: **{which}**, {s['patterns']} patterns, {s['groups']} crystal groups. Mean of seeds 0 and 1 with a 95% "
        "whole-group bootstrap interval (same resamples as the other tables).", ""]
    angles = sorted((k for k in next(iter(s["configurations"].values()))["f1"] if k.startswith("accuracy@")),
                    key=lambda k: float(k.split("@")[1])) if s["configurations"] else []
    rows = []
    for config, entry in sorted(s["configurations"].items(),
                                key=lambda kv: (-(kv[1]["f1"]["accuracy"]["point"] or -1.0), kv[0])):
        f1, cap = entry["f1"], entry["fp_cap"]
        rows.append([config, labels.get(config, ""), _ci(f1["accuracy"]), _fmt(f1["tp_int"]["point"]),
                     _fmt(f1["fp_int"]["point"]), _fmt(f1["fn_int"]["point"])]
                    + [_fmt(f1[a]["point"]) for a in angles] + [_ci(cap["accuracy"])])
    lines += _table(["Config", "Start, loss", "Accuracy at the F1 threshold", "TP_int", "FP_int", "FN_int"]
                    + [f"Accuracy at {a.split('@')[1]} mrad" for a in angles]
                    + ["Accuracy at the FP-cap threshold"], rows)
    undefined = {name: e["f1"]["patterns"] - e["f1"]["accuracy_defined"] for name, e in s["fits"].items()}
    undefined_cap = {name: e["fp_cap"]["patterns"] - e["fp_cap"]["accuracy_defined"] for name, e in s["fits"].items()}
    lines += [f"Patterns with an undefined accuracy (no predicted or no reference intensity), per fit: at the F1 "
              f"threshold between {min(undefined.values())} and {max(undefined.values())} of {s['patterns']}; at the "
              f"FP-cap threshold between {min(undefined_cap.values())} and {max(undefined_cap.values())}. They are "
              "left out of the means.", ""]
    contrasts = s["contrasts"]
    if contrasts.get("initialization"):
        rows = [[f"{a}-{b}", family, _ci(contrasts[family][f"{a}-{b}"]["f1"]["accuracy"], sign=True),
                 _ci(contrasts[family][f"{a}-{b}"]["fp_cap"]["accuracy"], sign=True)]
                for family, pairs in contrast_pairs().items() for a, b in pairs
                if f"{a}-{b}" in contrasts.get(family, {})]
        lines += ["Differences in accuracy (first minus second), mean of seeds 0 and 1:", ""]
        lines += _table(["Contrast", "Kind", "At the F1 threshold", "At the FP-cap threshold"], rows)
    if figure:
        lines += [f"![munshi]({figure})", ""]
    lines += [
        "Limits of this number:", "",
        "- At 2 and 4 mrad neighbouring disks overlap or touch. A prediction that is not within 0.05 1/A of any "
        "reference still integrates part of the real disks around it, so FP_int is the intensity found at false "
        "positions, not intensity that does not exist. On the validation frames, positions at least 4 px from every "
        "reference carried 0.09, 0.41 and 0.51 of the mean reference-position intensity at 1, 2 and 4 mrad; positions "
        "farther than a disk radius plus 3 px carried 0.08, 0.16 and 0.05.",
        "- At 4 mrad about half of the summed disk intensity at reference positions belongs to the few disks next "
        "to the direct beam (0.49, against 0.15 of the summed I_G), so a pattern's value is dominated by few peaks.",
        "- The rank correlation between the disk intensity in dataMeas and I_G in dataPots at the same reference "
        "positions is about 0.75 at every angle (validation frames): the two intensities agree in order, not in value.",
        "- Disks cut by the image edge are integrated over the part inside the image.",
        "- Evidence and choices: `reports/munshi_adaptation.md` in the checkout.", ""]
    return lines


def figure(summary: dict, path, colors: dict | None = None) -> bool:
    """Accuracy per configuration (interval) and by angle; ``False`` if there is nothing to draw."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    which = "test" if "test" in summary["sets"] else next(iter(summary["sets"]), None)
    if which is None or not summary["sets"][which]["configurations"]:
        return False
    configs = summary["sets"][which]["configurations"]
    names = sorted(configs)
    colors = colors or {}
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for i, c in enumerate(names):
        for operating, shift, marker in (("f1", -0.12, "o"), ("fp_cap", 0.12, "s")):
            e = configs[c][operating]["accuracy"]
            if e["point"] is None:
                continue
            axes[0].errorbar(i + shift, e["point"], yerr=[[e["point"] - e["lo"]], [e["hi"] - e["point"]]], fmt=marker,
                             color=colors.get(c[0], "tab:blue"), mfc=colors.get(c[0], "tab:blue")
                             if operating == "f1" else "white", capsize=3)
    axes[0].set_xticks(range(len(names)))
    axes[0].set_xticklabels(names)
    axes[0].set_ylabel("Adapted intensity-weighted accuracy")
    axes[0].set_title(f"{which}: mean of seeds 0 and 1, 95% interval\nfilled circle = F1 threshold, open square = "
                      "FP-cap threshold", fontsize=10)
    angles = sorted((k for k in configs[names[0]]["f1"] if k.startswith("accuracy@")),
                    key=lambda k: float(k.split("@")[1]))
    width = 0.8 / max(len(angles), 1)
    for j, a in enumerate(angles):
        values = [configs[c]["f1"][a]["point"] or 0.0 for c in names]
        axes[1].bar(np.arange(len(names)) + (j - (len(angles) - 1) / 2) * width, values, width,
                    label=f"{a.split('@')[1]} mrad", color=str(0.25 + 0.25 * j))
    axes[1].set_xticks(range(len(names)))
    axes[1].set_xticklabels(names)
    axes[1].set_title("By convergence angle, at the F1 threshold", fontsize=10)
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.set_ylim(0, 1)
    fig.suptitle("Adaptation of Munshi et al. (2022): predicted intensity = background-subtracted disk sum in "
                 "dataMeas; reference intensity = A7 I_G in dataPots", fontsize=10, y=1.06)
    with core.atomic_path(path) as tmp:
        fig.savefig(tmp, dpi=120, format="png", bbox_inches="tight")
    plt.close(fig)
    return True


def build(cfg: dict, fig_dir, number: int, status=None, labels: dict | None = None,
          colors: dict | None = None) -> tuple[list, list]:
    """Compute if needed, draw the figure and return (section lines, figure file names) for the report."""
    runs = cfg["machine"]["runs"]
    path = runs / "results" / "munshi" / "summary.json"
    frozen = runs / "results" / "thresholds.json"
    summary = core.read_json(path) if path.exists() else None
    from .evaluate import all_fits, fit_name, prediction_path
    available = [w for w in SETS if all(prediction_path(cfg, fit_name(c, s), w).exists() for c, s in all_fits(cfg))]
    if (summary is None or summary.get("thresholds_sha256") != core.sha256_file(frozen)
            or summary.get("commit") != core.git_commit() or sorted(summary["sets"]) != sorted(available)):
        summary = run(cfg, status)
    if summary is None:
        return [f"## {number}. {TITLE}", "", "_Not computed: the thresholds are not frozen yet._", ""], []
    drawn = figure(summary, fig_dir / "munshi.png", colors)
    return section(summary, number, "figures/munshi.png" if drawn else None, labels), ["munshi.png"] if drawn else []
