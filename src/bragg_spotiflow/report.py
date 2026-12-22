"""Stage ``report``: ``REPORT.md``, figures and the notebook, from saved predictions and tables only.

Nothing is trained or tuned here. Inputs: fit histories (``fits/*/history.json``, ``done.json``), frozen thresholds,
``results/tables``, ``results/draws``, ``results/summary.json``, ``results/examples`` and the stored candidates.
A fit that is missing is listed as missing and the report is headed INCOMPLETE, so a partial comparison cannot be
mistaken for the full one. Hand-written notes in ``reports/deviations.md`` and ``reports/interpretation.md`` of the
checkout are included verbatim if present.
"""

import json
import shutil

import numpy as np
import pandas as pd

from . import core, metrics, train
from .evaluate import all_fits, fit_name

LOSS = {"1": "Spotiflow", "2": "Spotiflow + Soft Dice"}
INIT = {"A": "general", "B": "synth_complex", "C": "random", "D": "fluo_live", "E": "hybiss"}
COLORS = {"A": "tab:blue", "B": "tab:orange", "C": "tab:gray", "D": "tab:red", "E": "tab:green"}


def _fmt(x, digits=3, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"


def _ci(entry: dict, digits=3, sign=False) -> str:
    return f"{_fmt(entry['point'], digits, sign)} [{_fmt(entry['lo'], digits, sign)}, {_fmt(entry['hi'], digits, sign)}]"


def _table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"] + [
        "| " + " | ".join(str(c) for c in row) + " |" for row in rows] + [""]


def _verdict(entry: dict, higher_is_better=True) -> str:
    if entry["lo"] > 0:
        return "higher (interval above zero)" if higher_is_better else "worse (interval above zero)"
    if entry["hi"] < 0:
        return "lower (interval below zero)" if higher_is_better else "better (interval below zero)"
    return "no clear difference (interval includes zero)"


def load_everything(cfg: dict) -> dict:
    runs = cfg["machine"]["runs"]
    fits = all_fits(cfg)
    out = {"fits": fits, "done": {}, "history": {}, "tables": {}, "missing": []}
    for c, s in fits:
        name = fit_name(c, s)
        folder = train.fit_dir(cfg, c, s)
        table = runs / "results" / "tables" / f"{name}__test.json"
        if not (folder / "done.json").exists() or not table.exists():
            out["missing"].append(name)
            continue
        out["done"][name] = core.read_json(folder / "done.json")
        out["history"][name] = core.read_json(folder / "history.json")
        out["tables"][name] = {w: core.read_json(runs / "results" / "tables" / f"{name}__{w}.json")
                               for w in ("val", "test", "test_noise")}
    for name, path in (("thresholds", runs / "results" / "thresholds.json"),
                       ("summary", runs / "results" / "summary.json")):
        out[name] = core.read_json(path) if path.exists() else None
    for name, parts in (("audit", ("audit", "audit.json")), ("split", ("split", "split.json")),
                        ("labels", ("labels", "labels.json")), ("tests", ("tests", "tests.json")),
                        ("benchmark", ("benchmark", "benchmark.json")), ("budget", ("benchmark", "budget.json"))):
        path = runs.joinpath(*parts)
        out[name] = core.read_json(path) if path.exists() else None
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(fig, path):
    with core.atomic_path(path) as tmp:
        fig.savefig(tmp, dpi=120, format="png", bbox_inches="tight")
    _plt().close(fig)


def figure_curves(d: dict, path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for name, history in d["history"].items():
        c, s = name.split("_s")
        style = {"color": COLORS[c[0]], "ls": "-" if c[1] == "1" else "--", "lw": 1.0, "alpha": 0.8}
        col = 0 if c[1] == "1" else 1
        t = history["train"]
        axes[0, col].plot([h["update"] for h in t], [h["base"] for h in t], **style)
        v = history["val"]
        axes[1, col].plot([h["epoch"] for h in v], [h["irap"] for h in v], marker="o", ms=3, **style,
                          label=f"{c} {INIT[c[0]]}" if s == "0" else None)
    for col in (0, 1):
        axes[0, col].set(title=f"Training loss without the Dice term ({LOSS[str(col + 1)]})", xlabel="update",
                         ylabel="masked Spotiflow loss (mean of 200 updates)", yscale="log")
        axes[1, col].set(title=f"Validation IR-AP ({LOSS[str(col + 1)]}); one line per seed", xlabel="epoch",
                         ylabel="IR-AP (validation)")
        axes[1, col].legend(fontsize=8)
    _save(fig, path)


def figure_comparison(d: dict, path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, key, title in ((axes[0], "clean", "Clean test"), (axes[1], "noise", "Test with counting noise (P3)")):
        means = d["summary"][key]["configuration_means_seeds_0_1"]
        configs = sorted(means)
        for i, c in enumerate(configs):
            e = means[c]["irap"]
            ax.errorbar(i, e["point"], yerr=[[e["point"] - e["lo"]], [e["hi"] - e["point"]]], fmt="o",
                        color=COLORS[c[0]], mfc=COLORS[c[0]] if c[1] == "1" else "white", capsize=4)
            for s in (0, 1, 2):
                t = d["tables"].get(fit_name(c, s))
                if t:
                    ax.plot(i + 0.18, t["test" if key == "clean" else "test_noise"]["irap"], "x", color="k", ms=4)
        ax.set_xticks(range(len(configs)))
        ax.set_xticklabels([f"{c}\n{INIT[c[0]]}" for c in configs], fontsize=8)
        ax.set_title(f"{title}: IR-AP, mean of seeds 0 and 1 with 95% interval; crosses = single fits")
    axes[0].set_ylabel("IR-AP (frame-balanced linear)")
    _save(fig, path)


def figure_effects(d: dict, path) -> None:
    plt = _plt()
    effects = d["summary"]["clean"]["effects"]
    rows = [(k, v) for group in ("initialization", "dice") for k, v in effects[group].items()]
    fig, axes = plt.subplots(1, 3, figsize=(16, 0.38 * len(rows) + 1.5), sharey=True)
    for ax, metric, label in zip(axes, ("irap", "weak_recall", "S"),
                                 ("IR-AP", "weak-reference recall (bottom quartile)", "set agreement S")):
        for i, (name, entry) in enumerate(rows):
            e = entry[metric]
            ax.errorbar(e["point"], i, xerr=[[e["point"] - e["lo"]], [e["hi"] - e["point"]]], fmt="o", capsize=3,
                        color="tab:red" if name == "D1-C1" else "k")
        ax.axvline(0, color="gray", lw=0.8)
        ax.set_title(f"Paired difference in {label}", fontsize=10)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r[0] for r in rows])
    axes[0].invert_yaxis()
    _save(fig, path)


def _curves(cfg: dict, context: dict, name: str) -> dict:
    """Precision against count recall and against weighted recall for one fit on the clean test set."""
    pred = np.load(cfg["machine"]["runs"] / "predictions" / name / "test.npy")
    frames = context["test_frames"]
    group_ids = np.unique(context["group_index"][frames])
    local = np.full(context["n_groups"], -1)
    local[group_ids] = np.arange(len(group_ids))
    s = metrics.score(pred, frames, local[context["group_index"][frames]], len(group_ids), context["centres"],
                      radius=float(cfg["decode"]["match_radius_px"]))
    v3 = metrics.load_v3(cfg)
    w = v3.reference_weights(s.ref_strength, s.ref_frame, s.frame_group, s.n_groups, metrics.PRIMARY)
    order = np.argsort(-s.pred["score"].astype(np.float64), kind="stable")
    tp = (s.pred_ref >= 0)[order]
    gain = np.zeros(len(order))
    gain[tp] = w.weight[s.pred_ref[order][tp]]
    pick = np.unique(np.linspace(0, len(order) - 1, 600).astype(int))
    cum_tp = np.cumsum(tp)
    return {"precision": (cum_tp / (np.arange(len(order)) + 1))[pick], "recall": (cum_tp / len(s.ref_frame))[pick],
            "wrecall": (np.cumsum(gain) / w.weight.sum())[pick]}


def figure_pr(cfg: dict, d: dict, context: dict, path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for name in d["tables"]:
        c, s = name.split("_s")
        if s not in ("0", "1"):
            continue
        curve = _curves(cfg, context, name)
        style = {"color": COLORS[c[0]], "ls": "-" if c[1] == "1" else "--", "lw": 0.9, "alpha": 0.8,
                 "label": f"{c} {INIT[c[0]]}" if s == "0" else None}
        axes[0].plot(curve["recall"], curve["precision"], **style)
        axes[1].plot(curve["wrecall"], curve["precision"], **style)
    axes[0].set(xlabel="count recall", ylabel="count precision", title="Precision-recall (clean test)")
    axes[1].set(xlabel="strength-weighted recall (frame-balanced linear)", ylabel="count precision",
                title="Precision against strength-weighted recall (clean test)")
    axes[0].legend(fontsize=8)
    _save(fig, path)


def figure_panels(d: dict, path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    configs = sorted({n.split("_s")[0] for n in d["tables"]})
    for c in configs:
        tables = [d["tables"][fit_name(c, s)]["test"] for s in (0, 1) if fit_name(c, s) in d["tables"]]
        if not tables:
            continue
        style = {"color": COLORS[c[0]], "ls": "-" if c[1] == "1" else "--", "marker": "o", "ms": 3, "lw": 1,
                 "label": f"{c} {INIT[c[0]]}"}

        def mean(section, key, field):
            return np.mean([t["strata"][section][key][field] for t in tables])
        angles = sorted(tables[0]["strata"]["by_angle"], key=float)
        axes[0, 0].plot([float(a) for a in angles], [np.mean([t["irap_by_angle"][f"{float(a):g}"]["irap"]
                                                              for t in tables]) for a in angles], **style)
        thick = sorted(tables[0]["strata"]["by_thickness"], key=float)
        axes[0, 1].plot([float(x) for x in thick], [mean("by_thickness", x, "recall") for x in thick], **style)
        bins = sorted(tables[0]["strata"]["by_strength_decile"], key=int)
        axes[1, 0].plot([int(b) + 1 for b in bins], [mean("by_strength_decile", b, "recall") for b in bins], **style)
        keys = sorted(tables[0]["strata"]["by_overlap"])
        axes[1, 1].plot(range(len(keys)), [mean("by_overlap", k, "recall") for k in keys], **style)
        axes[1, 1].set_xticks(range(len(keys)))
        axes[1, 1].set_xticklabels(keys, rotation=30, fontsize=7, ha="right")
    axes[0, 0].set(title="IR-AP by convergence angle (clean test)", xlabel="semiangle (mrad)", ylabel="IR-AP")
    axes[0, 1].set(title="Recall at the F1 threshold by thickness", xlabel="thickness (A)", ylabel="count recall")
    axes[1, 0].set(title="Recall by within-frame strength decile (1 = strongest tenth)", xlabel="decile",
                   ylabel="count recall")
    axes[1, 1].set(title="Recall by angle and geometric overlap proxy", ylabel="count recall")
    axes[0, 0].legend(fontsize=7, ncol=2)
    _save(fig, path)


def figure_localization(cfg: dict, d: dict, path) -> None:
    plt = _plt()
    runs = cfg["machine"]["runs"]
    first = d["thresholds"]["ranked_first"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    bins = np.linspace(0, 2, 41)
    for ax, c in zip(axes, dict.fromkeys(["C1", "D1", first])):
        name = fit_name(c, 0)
        t = pd.read_parquet(runs / "results" / "matching" / f"{name}__test.parquet",
                            columns=["match_score", "match_distance", "anchor_distance"])
        hit = t["match_score"] >= d["thresholds"]["fits"][name]["thresholds"]["f1"]["threshold"]
        ax.hist(t.loc[hit, "anchor_distance"], bins=bins, histtype="step", color="gray", label="integer anchor")
        ax.hist(t.loc[hit, "match_distance"], bins=bins, histtype="step", color="k", label="flow-refined")
        ax.set(title=f"{name} ({INIT[c[0]]}): distance to the matched reference", xlabel="distance (px)")
    axes[0].set_ylabel("recovered references")
    axes[0].legend()
    _save(fig, path)


def figure_examples(cfg: dict, d: dict, context: dict, folder) -> list[str]:
    """Per example frame: the measured image, A7 references, and for each configuration (seed 0) the predicted
    heatmap and an overlay with TP (green circles), FP (red crosses) and FN (blue squares) at the F1 threshold."""
    plt = _plt()
    runs = cfg["machine"]["runs"]
    frames = np.asarray(d["summary"]["example_frames"])
    info = context["manifest"].set_index("frame").loc[frames]
    configs = sorted({n.split("_s")[0] for n in d["tables"] if n.endswith("_s0")})
    made = []
    for k, frame in enumerate(frames):
        a, b = context["centres"]["start"][frame], context["centres"]["start"][frame + 1]
        ref = np.column_stack([context["centres"]["row"][a:b], context["centres"]["col"][a:b]]).astype(np.float64)
        fig, axes = plt.subplots(4, 6, figsize=(21, 14))
        image = None
        for j, c in enumerate(configs):
            name = fit_name(c, 0)
            with np.load(runs / "results" / "examples" / f"{name}.npz") as ex:
                image, prob = ex["img"][k].astype(np.float32), ex["prob"][k].astype(np.float32)
            pred = np.load(runs / "predictions" / name / "test.npy", mmap_mode="r")
            lo, hi = np.searchsorted(pred["frame"], [frame, frame + 1])
            cand = np.array(pred[lo:hi])
            cand = cand[cand["score"] >= d["thresholds"]["fits"][name]["thresholds"]["f1"]["threshold"]]
            index, _ = metrics.ranked_matches(np.column_stack([cand["row"], cand["col"]]), ref, 2.0)
            tp, fp = cand[index >= 0], cand[index < 0]
            missed = np.ones(len(ref), bool)
            missed[index[index >= 0]] = False
            row, col = (0, 1 + j // 2) if c[1] == "1" else (2, 1 + j // 2)
            axes[row, col].imshow(prob, cmap="viridis", vmin=0, vmax=1)
            axes[row, col].set_title(f"{c} ({INIT[c[0]]}, {LOSS[c[1]]}): heatmap", fontsize=8)
            ax = axes[row + 1, col]
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            ax.scatter(tp["col"], tp["row"], s=22, facecolors="none", edgecolors="lime", linewidths=0.6)
            ax.scatter(fp["col"], fp["row"], s=14, marker="x", color="red", linewidths=0.6)
            ax.scatter(ref[missed, 1], ref[missed, 0], s=14, marker="s", facecolors="none", edgecolors="deepskyblue",
                       linewidths=0.5)
            ax.set_title(f"{c}: TP {len(tp)}, FP {len(fp)}, FN {int(missed.sum())}", fontsize=8)
        axes[0, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[0, 0].plot([10, 35], [246, 246], color="w", lw=2)
        axes[0, 0].text(10, 240, "0.5 1/A", color="w", fontsize=8)
        axes[0, 0].set_title(f"measured (log window): {info.loc[frame, 'alpha_mrad']:g} mrad, "
                             f"{int(info.loc[frame, 'thickness_A'])} A", fontsize=9)
        axes[1, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[1, 0].scatter(ref[:, 1], ref[:, 0], s=14, facecolors="none", edgecolors="cyan", linewidths=0.5)
        axes[1, 0].set_title(f"A7 references: {len(ref)}", fontsize=9)
        axes[2, 0].axis("off")
        axes[2, 0].text(0.0, 0.5, "green circle: TP\nred cross: FP\nblue square: FN\n\nrows 1-2: Spotiflow loss\n"
                        "rows 3-4: + Soft Dice\nseed 0, F1 threshold\nframe chosen before scoring\n"
                        f"crystal {info.loc[frame, 'crystal'][:8]}", fontsize=10, va="center")
        axes[3, 0].axis("off")
        for ax in axes.ravel():
            ax.set_xticks([]); ax.set_yticks([])
        name = f"example_{int(info.loc[frame, 'alpha_mrad'])}mrad_{int(info.loc[frame, 'thickness_A'])}A.png"
        _save(fig, folder / name)
        made.append(name)
    return made


# ---------------------------------------------------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------------------------------------------------


def write_report(cfg: dict, d: dict, figures: list[str], examples: list[str]) -> str:
    L = []
    fits = d["fits"]
    complete = not d["missing"] and d["summary"] is not None
    L += ["# Spotiflow for Bragg disk centres in unrotated CBED simulations: results", "",
          f"Generated {core.utc_now()} from saved predictions (commit `{core.git_commit()[:12]}`). "
          + ("All 22 fits are present." if complete else
             f"**INCOMPLETE: {len(d['missing'])} of {len(fits)} fits are missing ({', '.join(d['missing'])}). "
             "Do not read this as the full comparison.**"), ""]
    if not complete:
        return "\n".join(L)
    clean, noise = d["summary"]["clean"], d["summary"]["noise"]
    eff, means = clean["effects"], clean["configuration_means_seeds_0_1"]
    ranking = d["thresholds"]["ranking"]
    first = ranking[0]["config"]
    head = eff["initialization"]["D1-C1"]

    # ---- Table 1: the three questions ----
    L += ["## 1. The three questions", ""]
    best_init = max(eff["initialization"].items(), key=lambda kv: kv[1]["irap"]["point"])
    init_rows = [[k, _ci(v["irap"], 3, True), _verdict(v["irap"])] for k, v in eff["initialization"].items()]
    dice_rows = [[k, _ci(v["irap"], 3, True), _ci(v["precision"], 3, True), _ci(v["recall"], 3, True),
                  _ci(v["fp_per_frame"], 1, True)] for k, v in eff["dice"].items()]
    # Weak-reference recall is compared at a common false-positive budget: each fit's threshold capped at 50 FP per
    # frame on validation. (At the F1 threshold a configuration can "win" weak recall simply by predicting more.)
    def capped(c, field):
        return float(np.mean([d["tables"][fit_name(c, s)]["test"]["operating"]["fp_cap"][field] for s in (0, 1)]))
    cap = {c: {f: capped(c, f) for f in ("weak_recall", "recall", "wrecall", "precision", "fp_per_frame", "mae")}
           for c in means}
    weak_best = max(cap, key=lambda c: cap[c]["weak_recall"])
    by4 = {c: np.mean([d["tables"][fit_name(c, s)]["test"]["irap_by_angle"]["4"]["irap"] for s in (0, 1)])
           for c in means}
    best4 = max(by4, key=by4.get)
    q = [["1. Do pretrained weights beat random initialization at equal budget?",
          f"Headline D1-C1 (fluo_live minus random, Spotiflow loss): IR-AP {_ci(head['irap'], 3, True)}: "
          f"{_verdict(head['irap'])}. Largest initialization effect: {best_init[0]} "
          f"{_ci(best_init[1]['irap'], 3, True)}. All eight contrasts are in section 4."],
         ["2. Does Soft Dice improve detection or move the precision-recall tradeoff?",
          "IR-AP change per starting point: " + "; ".join(f"{k} {_ci(v['irap'], 3, True)}"
                                                         for k, v in eff["dice"].items())
          + ". Precision and recall changes at each fit's own F1 threshold are in section 4."],
         ["3. Which configuration recovers weak and overlapping peaks, especially at 4 mrad?",
          f"At the threshold capped at 50 FP/frame on validation, the highest weak-reference recall is {weak_best} "
          f"({INIT[weak_best[0]]}, {LOSS[weak_best[1]]}): {_fmt(cap[weak_best]['weak_recall'])} at "
          f"{_fmt(cap[weak_best]['fp_per_frame'], 1)} FP/frame on test and {_fmt(cap[weak_best]['mae'])} px mean "
          f"error. Highest IR-AP at 4 mrad: {best4} ({_fmt(by4[best4])}). Ranked first on validation (frozen before "
          f"test): {first}. Section 6 has every configuration."]]
    L += _table(["Question", "Answer from the locked test set (mean of seeds 0 and 1, 95% interval)"], q)
    L += ["IR-AP is a ranking score (count precision integrated over strength-weighted recall). It is not the "
          "percentage of spots found. Intervals are conditional on these seeds and on 20 test crystal groups.", ""]

    # ---- Section 2: all fits ----
    L += ["## 2. All fits", ""]
    rows = []
    for c, s in fits:
        name = fit_name(c, s)
        t, v = d["tables"][name]["test"], d["tables"][name]["val"]
        o = t["operating"]["f1"]
        rows.append([name, INIT[c[0]], LOSS[c[1]], d["done"][name]["best"]["epoch"], _fmt(v["irap"]),
                     _fmt(t["irap"]), _fmt(t["ap"]), _fmt(o["precision"]), _fmt(o["recall"]), _fmt(o["f1"]),
                     _fmt(o["fp_per_frame"], 1), _fmt(o["weak_recall"]), _fmt(o["top_recall"]), _fmt(o["S"]),
                     _fmt(o["mae"]), _fmt(o["rmse"])])
    L += _table(["Fit", "Start", "Loss", "Best epoch", "Val IR-AP", "Test IR-AP", "Test AP", "Precision", "Recall",
                 "F1", "FP/frame", "Weak recall", "Top-decile recall", "S", "MAE px", "RMSE px"], rows)
    L += ["Precision to RMSE are at each fit's F1 threshold, frozen on validation. Weak = bottom quartile of "
          "reference strength within the frame; top decile = strongest tenth. S = unit-strength peak-set agreement, "
          "a project-specific metric. MAE and RMSE are over recovered references only.", ""]

    # ---- Section 3: configuration means ----
    L += ["## 3. Ten configurations (mean of seeds 0 and 1)", ""]
    rank_of = {r["config"]: i + 1 for i, r in enumerate(ranking)}
    rows = [[c, INIT[c[0]], LOSS[c[1]], rank_of[c], _fmt(next(r for r in ranking if r["config"] == c)[
        "mean_val_irap_seeds_0_1"]), _ci(m["irap"]), _ci(m["ap"]), _ci(m["weak_recall"]), _ci(m["S"]),
        _ci(m["fp_per_frame"], 1), _ci(m["mae"])] for c, m in sorted(means.items(), key=lambda kv: rank_of[kv[0]])]
    L += _table(["Config", "Start", "Loss", "Validation rank", "Val IR-AP", "Test IR-AP", "Test AP", "Weak recall",
                 "S", "FP/frame", "MAE px"], rows)
    L += ["The ranking was frozen on validation before the test set was opened. ![comparison](figures/comparison.png)",
          ""]

    # ---- Section 4: paired effects ----
    L += ["## 4. Paired effects (clean test)", "", "### Initialization: pretrained minus random", ""]
    cols = ["Contrast", "IR-AP", "AP", "Weak recall", "S", "FP/frame", "MAE px", "IR-AP by seed"]

    def effect_rows(group):
        return [[k, _ci(v["irap"], 3, True), _ci(v["ap"], 3, True), _ci(v["weak_recall"], 3, True),
                 _ci(v["S"], 3, True), _ci(v["fp_per_frame"], 1, True), _ci(v["mae"], 3, True),
                 ", ".join(_fmt(x, 3, True) for x in v["irap"]["by_seed"])] for k, v in eff[group].items()]
    L += _table(cols, effect_rows("initialization"))
    three = clean["headline_D1_minus_C1_three_seeds"]
    if three:
        L += [f"Headline D1-C1 with three seeds (P5): IR-AP {_ci(three['irap'], 3, True)}; by seed "
              + ", ".join(_fmt(x, 3, True) for x in three["irap"]["by_seed"]) + ".", ""]
    L += ["### Soft Dice: with minus without", ""] + _table(cols, effect_rows("dice"))
    L += _table(["Contrast", "Precision", "Recall", "F1"], [[k, _ci(v["precision"], 3, True), _ci(v["recall"], 3, True),
                                                             _ci(v["f1"], 3, True)] for k, v in eff["dice"].items()])
    L += ["### Between pretrained models (exploratory)", ""] + _table(cols, effect_rows("between_pretrained"))
    loc = d["summary"]["localization_on_common_references"]
    L += ["### Localization on references recovered by both models", ""] + _table(
        ["Pair a-b", "MAE a (px)", "MAE b (px)", "Common references by seed"],
        [[k, _fmt(v["mae_a"]), _fmt(v["mae_b"]), ", ".join(str(r["common"]) for r in v["by_seed"])]
         for k, v in loc.items()])
    L += ["![effects](figures/effects.png)", ""]

    # ---- Section 5: counted noise ----
    L += ["## 5. Counted-noise test condition (P3)", "",
          f"Poisson counting noise at {noise['dose']:,.0f} incident electrons per frame, added before the log window, "
          "one fixed draw per frame shared by all fits; thresholds as frozen on clean validation. It does not change "
          "rankings or thresholds.", ""]
    nm = noise["configuration_means_seeds_0_1"]
    L += _table(["Config", "IR-AP clean", "IR-AP noise", "Weak recall clean", "Weak recall noise", "FP/frame clean",
                 "FP/frame noise", "S clean", "S noise"],
                [[c, _ci(means[c]["irap"]), _ci(nm[c]["irap"]), _fmt(means[c]["weak_recall"]["point"]),
                  _fmt(nm[c]["weak_recall"]["point"]), _fmt(means[c]["fp_per_frame"]["point"], 1),
                  _fmt(nm[c]["fp_per_frame"]["point"], 1), _fmt(means[c]["S"]["point"]), _fmt(nm[c]["S"]["point"])]
                 for c in sorted(means)])
    nh = noise["effects"]["initialization"]["D1-C1"]
    L += [f"Headline D1-C1 under noise: IR-AP {_ci(nh['irap'], 3, True)}.", ""]

    # ---- Section 6: where and why ----
    L += ["## 6. Angle, thickness, weak references and localization", "", "### IR-AP by convergence angle", ""]
    L += _table(["Config", "1 mrad", "2 mrad", "4 mrad"], [[c] + [_fmt(np.mean(
        [d["tables"][fit_name(c, s)]["test"]["irap_by_angle"][a]["irap"] for s in (0, 1)])) for a in ("1", "2", "4")]
        for c in sorted(means)])
    L += ["### At a common false-positive budget (threshold capped at 50 FP/frame on validation)", ""]
    L += _table(["Config", "Weak recall", "Count recall", "Strength-weighted recall", "Precision",
                 "FP/frame on test", "MAE px"],
                [[c, _fmt(v["weak_recall"]), _fmt(v["recall"]), _fmt(v["wrecall"]), _fmt(v["precision"]),
                  _fmt(v["fp_per_frame"], 1), _fmt(v["mae"])] for c, v in sorted(cap.items())])
    L += ["Means of seeds 0 and 1, point values. The test FP/frame can exceed 50 because the cap was set on "
          "validation.", "", "### Why weak references are missed (bottom quartile, at the F1 threshold)", ""]
    rows = []
    for c in sorted(means):
        for key in ("all", "4 mrad"):
            g = [d["tables"][fit_name(c, s)]["test"]["strata"]["weak_miss_diagnosis"][key] for s in (0, 1)]
            rows.append([c, key] + [_fmt(np.mean([x[f] for x in g])) for f in (
                "any_candidate_within_radius", "recovered", "missed_no_candidate",
                "missed_candidate_only_below_threshold", "missed_competition")])
    L += _table(["Config", "Frames", "Any candidate within 2 px (no threshold)", "Recovered", "Missed: no candidate",
                 "Missed: candidate only below threshold", "Missed: competition for a nearby candidate"], rows)
    L += ["Shares of weak references. 'No candidate' is a coverage failure, 'only below threshold' a ranking or "
          "threshold failure, 'competition' a merge or crowding failure.", "",
          "### Anchor against flow-refined localization, and matching-radius sensitivity", ""]
    rows = []
    for c in sorted(means):
        t = [d["tables"][fit_name(c, s)]["test"] for s in (0, 1)]

        def m(fn):
            return _fmt(np.mean([fn(x) for x in t]))
        rows.append([c, m(lambda x: x["strata"]["localization"]["anchor_mae"]),
                     m(lambda x: x["strata"]["localization"]["refined_mae"]),
                     m(lambda x: x["sensitivity"]["anchor_coordinates"]["irap"]), m(lambda x: x["irap"]),
                     m(lambda x: x["sensitivity"]["radius_1px"]["irap"]),
                     m(lambda x: x["sensitivity"]["radius_4px"]["irap"])])
    L += _table(["Config", "MAE anchor (px)", "MAE refined (px)", "IR-AP with anchors", "IR-AP refined, 2 px",
                 "IR-AP at 1 px", "IR-AP at 4 px"], rows)
    L += ["The overlap proxy flags a reference whose nearest other reference is closer than two disk radii (radius "
          "from the probe's half-maximum area). It is a geometric proxy, not observed visibility. "
          "![panels](figures/panels.png)", "", "![pr](figures/pr_curves.png)", "",
          "![localization](figures/localization.png)", "", "![curves](figures/curves.png)", ""]

    # ---- Section 7: examples ----
    L += ["## 7. Examples (frames chosen before scoring)", ""] + [f"![{e}](figures/{e})" for e in examples] + [""]

    # ---- Section 8: observations for the recommendation ----
    L += ["## 8. Observations for a recommendation", "",
          f"- Ranked first on validation: **{first}** ({INIT[first[0]]}, {LOSS[first[1]]}); test IR-AP "
          f"{_ci(means[first]['irap'])}.",
          f"- Initialization: {sum(v['irap']['lo'] > 0 for v in eff['initialization'].values())} of 8 pretrained-minus-"
          f"random contrasts have an IR-AP interval above zero, "
          f"{sum(v['irap']['hi'] < 0 for v in eff['initialization'].values())} below zero.",
          f"- Soft Dice: {sum(v['irap']['lo'] > 0 for v in eff['dice'].values())} of 5 contrasts have an IR-AP "
          f"interval above zero, {sum(v['irap']['hi'] < 0 for v in eff['dice'].values())} below zero.",
          f"- 4 mrad: IR-AP of the first-ranked configuration is {_fmt(by4[first])} against "
          f"{_fmt(np.mean([d['tables'][fit_name(first, s)]['test']['irap_by_angle']['1']['irap'] for s in (0, 1)]))} "
          "at 1 mrad.", "- These are observations. Interpretation and hypotheses, if any, are in the next section.", ""]
    for title, file in (("9. Interpretation (hand-written)", "interpretation.md"),
                        ("10. Deviations from the plan", "deviations.md")):
        path = core.REPO / "reports" / file
        L += [f"## {title}", "", path.read_text().strip() if path.exists() else "_None recorded._", ""]

    # ---- Section 11: design, data, checks, limits ----
    sp, lb, au, bd = d["split"], d["labels"], d["audit"], d["budget"]
    L += ["## 11. Design, data and checks", "",
          f"- Data: {au['crystals']} crystals, {au['files']} files on disk. Excluded: {len(au['excluded_frames'])} "
          f"frames with an empty dataPots plane, and {len(sp['excluded_crystals'])} crystal(s) by decision ("
          + "; ".join(f"`{c[:8]}`: {v['reason']}" for c, v in sp["excluded_crystals"].items()) + "). Split by crystal "
          f"group, seed {sp['seed']}: crystals in use {sp['crystals_in_use_per_split']}, eligible frames "
          f"{sp['eligible_frames_per_split']}; "
          f"{sp['groups']} groups; split SHA-256 `{sp['split_sha256'][:16]}`.",
          f"- Labels: A7 (`{lb['a7']['last_change']}`), {lb['centres']:,} centres; identical to the earlier labels on "
          f"{lb['prior_labels_check']['frames']} frames at all three angles; legacy fixtures: "
          f"{lb['fixtures_check']['status']}.",
          f"- Training: AdamW, lr 1e-4 with cosine decay to 1e-6, weight decay 0.01, batch {bd['batch']}, "
          f"{bd['epochs']} epochs ({next(iter(d['done'].values()))['updates']:,} updates), {bd['precision']}, no "
          "augmentation, validation "
          "every 5 epochs, checkpoint by maximum validation IR-AP.",
          (f"- Checks before training: {len(d['tests']['results'])} run, all passed = {d['tests']['passed']}."
           if d["tests"] else "- Checks before training: not available in this folder."),
          f"- Thresholds recomputed from stored validation candidates differ from the training-time validation IR-AP "
          f"by at most {d['thresholds']['max_abs_difference_to_training_validation_irap']:.2e}.",
          f"- Bootstrap: {d['summary']['bootstrap']['draws']} whole-group draws over "
          f"{d['summary']['bootstrap']['groups']} test groups, seed {d['summary']['bootstrap']['seed']}, common to "
          "all fits.", "", "## 12. Limits", "",
          "- Simulated data: the references are peaks of the simulated projected potential (A7 on dataPots), which "
          "include reflections that are faint or invisible in the diffraction pattern. The scores measure recovery of "
          "those references, not performance on experimental CBED, where noise, detector response, inelastic "
          "scattering, sample bending and unknown calibration differ.",
          f"- {sp['limits']}",
          "- Validation and test hold 20 crystals each: intervals are wide, and bins by angle and thickness are small.",
          "- Two or three seeds per configuration: seed-to-seed spread is shown, not estimated.",
          "- Historical DINO or IMG results were obtained on another population and are not compared here.", ""]
    return "\n".join(L)


def write_notebook(cfg: dict, report_dir) -> None:
    """A notebook that loads the saved tables and shows the report's tables and figures; executed once."""
    import nbformat
    from nbclient import NotebookClient
    runs = str(cfg["machine"]["runs"])
    cells = [
        ("markdown", "# Spotiflow for Bragg disk centres: results\n\nGenerated by `python run.py report` from saved "
                     "predictions and tables; rerun any cell without retraining. Full text: `REPORT.md` beside the "
                     "figures."),
        ("code", f"import json, pandas as pd\nfrom pathlib import Path\nfrom IPython.display import Image, Markdown, "
                 f"display\nRUNS = Path({runs!r})\nsummary = json.loads((RUNS / 'results' / 'summary.json').read_text())\n"
                 "thresholds = json.loads((RUNS / 'results' / 'thresholds.json').read_text())\n"
                 "pd.set_option('display.precision', 3)"),
        ("markdown", "## Validation ranking (frozen before test)"),
        ("code", "pd.DataFrame(thresholds['ranking'])[['config', 'mean_val_irap_seeds_0_1']]"),
        ("markdown", "## Ten configurations on the locked test set (mean of seeds 0 and 1, 95% interval)"),
        ("code", "means = summary['clean']['configuration_means_seeds_0_1']\n"
                 "pd.DataFrame({c: {m: f\"{v['point']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]\" for m, v in e.items()} "
                 "for c, e in means.items()}).T[['irap', 'ap', 'weak_recall', 'S', 'fp_per_frame', 'mae']]"),
        ("markdown", "## Paired effects"),
        ("code", "def effects(group, metric='irap'):\n    e = summary['clean']['effects'][group]\n    return "
                 "pd.DataFrame({k: v[metric] for k, v in e.items()}).T[['point', 'lo', 'hi']]\n"
                 "display(Markdown('**Initialization (pretrained minus random), IR-AP**')); display(effects("
                 "'initialization'))\ndisplay(Markdown('**Soft Dice (with minus without), IR-AP**')); "
                 "display(effects('dice'))\ndisplay(Markdown('**Weak-reference recall**')); "
                 "display(effects('initialization', 'weak_recall'))"),
        ("markdown", "## Counted-noise condition"),
        ("code", "noise = summary['noise']['configuration_means_seeds_0_1']\npd.DataFrame({c: {'irap clean': "
                 "means[c]['irap']['point'], 'irap noise': noise[c]['irap']['point']} for c in means}).T"),
        ("markdown", "## All fits"),
        ("code", "rows = []\nfor path in sorted((RUNS / 'results' / 'tables').glob('*__test.json')):\n    t = "
                 "json.loads(path.read_text()); o = t['operating']['f1']\n    rows.append({'fit': t['fit'], 'irap': "
                 "t['irap'], 'ap': t['ap'], **{k: o[k] for k in ('precision', 'recall', 'f1', 'fp_per_frame', "
                 "'weak_recall', 'S', 'mae')}})\npd.DataFrame(rows).set_index('fit')"),
        ("markdown", "## Figures"),
        ("code", "for name in ['comparison', 'effects', 'curves', 'pr_curves', 'panels', 'localization']:\n    "
                 "display(Image(str(RUNS / 'report' / 'figures' / f'{name}.png')))"),
        ("markdown", "## Examples (frames chosen before scoring)"),
        ("code", "for path in sorted((RUNS / 'report' / 'figures').glob('example_*.png')):\n    "
                 "display(Image(str(path)))"),
        ("markdown", "## Intensity-weighted accuracy (adaptation of Munshi et al. 2022)\n\nAn addition to the plan; "
                     "definitions and limits are in section 13 of `REPORT.md`."),
        ("code", "path = RUNS / 'results' / 'munshi' / 'summary.json'\nif path.exists():\n    try:\n        "
                 "m = json.loads(path.read_text())\n        which = 'test' if 'test' in m['sets'] else "
                 "next(iter(m['sets']))\n        display(pd.DataFrame({c: {k: v['point'] for k, v in e['f1'].items()} "
                 "for c, e in m['sets'][which]['configurations'].items()}).T)\n        figure = RUNS / 'report' / "
                 "'figures' / 'munshi.png'\n        if figure.exists():\n            display(Image(str(figure)))\n"
                 "    except Exception as error:\n        print('not available:', error)\nelse:\n    "
                 "print('not computed')"),
    ]
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(src) if kind == "markdown" else nbformat.v4.new_code_cell(src)
                for kind, src in cells]
    nb.metadata["kernelspec"] = {"name": "spotiflow", "display_name": "spotiflow", "language": "python"}
    NotebookClient(nb, timeout=600, kernel_name="spotiflow").execute()
    out = report_dir / "Spotiflow_Bragg_Detection.ipynb"
    with core.atomic_path(out) as tmp:
        nbformat.write(nb, str(tmp))
    if not cfg.get("smoke"):
        (core.REPO / "notebooks").mkdir(exist_ok=True)
        # The checkout keeps the notebook without outputs (no machine paths or images in version control).
        clean = nbformat.v4.new_notebook(cells=[c for c in nb.cells], metadata=nb.metadata)
        for cell in clean.cells:
            if cell.cell_type == "code":
                cell.outputs, cell.execution_count = [], None
        nbformat.write(clean, str(core.REPO / "notebooks" / "Spotiflow_Bragg_Detection.ipynb"))


def run(cfg: dict, status=None, force: bool = False) -> None:
    runs = cfg["machine"]["runs"]
    report_dir, fig_dir = runs / "report", runs / "report" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    d = load_everything(cfg)
    complete = not d["missing"] and d["summary"] is not None
    figures, examples = [], []
    if complete:
        context = train.make_context(cfg)
        for name, fn, args in (("curves", figure_curves, (d,)), ("comparison", figure_comparison, (d,)),
                               ("effects", figure_effects, (d,)), ("pr_curves", figure_pr, (cfg, d, context)),
                               ("panels", figure_panels, (d,)), ("localization", figure_localization, (cfg, d))):
            if status:
                status.set(progress=f"report: figure {name}")
            fn(*args, fig_dir / f"{name}.png")
            figures.append(f"{name}.png")
        examples = figure_examples(cfg, d, context, fig_dir)
    text = write_report(cfg, d, figures, examples)
    if complete:
        # Addition of 22 December 2026 (adapted Munshi et al. accuracy). It reads saved candidates and frozen
        # thresholds only, and a failure here must never stop the planned report.
        try:
            from . import munshi_eval
            lines, added = munshi_eval.build(cfg, fig_dir, 13, status, colors=COLORS, labels={
                c: f"{INIT[c[0]]}, {LOSS[c[1]]}" for c in sorted({c for c, _ in d["fits"]})})
            figures += added
        except Exception as error:
            core.log(f"report: the adapted Munshi section failed and was left out: {type(error).__name__}: {error}")
            lines = ["## 13. Intensity-weighted accuracy (adaptation of Munshi et al. 2022)", "",
                     f"_Not available: the computation failed ({type(error).__name__}: {error}). The sections above "
                     "are not affected. Rerun `python run.py report --force` after fixing it._", ""]
        text = text.rstrip("\n") + "\n\n" + "\n".join(lines)
    core.write_text(report_dir / "REPORT.md", text)
    machine = {"complete": complete, "missing": d["missing"], "thresholds": d["thresholds"], "summary": d["summary"],
               "fits": {n: {"best": d["done"][n]["best"], "test": {k: v for k, v in d["tables"][n]["test"].items()
                                                                    if k in ("irap", "ap", "operating")}}
                        for n in d["done"]}}
    core.write_json(report_dir / "summary.json", machine)
    if complete:
        write_notebook(cfg, report_dir)
        if not cfg.get("smoke"):
            # Compact summaries in the checkout (no data, binaries or logs).
            (core.REPO / "reports").mkdir(exist_ok=True)
            shutil.copyfile(report_dir / "REPORT.md", core.REPO / "reports" / "REPORT.md")
            shutil.copyfile(report_dir / "summary.json", core.REPO / "reports" / "summary.json")
            if (core.REPO / "reports" / "figures").exists():
                shutil.rmtree(core.REPO / "reports" / "figures")
            shutil.copytree(fig_dir, core.REPO / "reports" / "figures")
    core.log(f"report: {'complete' if complete else 'INCOMPLETE'}; {report_dir / 'REPORT.md'}")
    if not complete:
        raise core.StopAndAsk(f"The report is incomplete: missing fits {d['missing']}.")
    core.write_marker(cfg, "report", inputs={"summary": core.sha256_file(runs / "results" / "summary.json")},
                      settings={"commit": core.git_commit()}, outputs=[report_dir / "REPORT.md",
                                                                       report_dir / "summary.json"])
