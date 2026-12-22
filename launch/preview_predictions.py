#!/usr/bin/env python
"""Preview of a fit's predictions on VALIDATION frames: heatmap and TP / FP / FN overlays.

    python launch/preview_predictions.py [FIT]        # FIT like C1_s0; default: the fit now training
    python launch/preview_predictions.py [FIT] --select=0:100,0:200,5:200
                                                      # several figures: GROUP_INDEX:THICKNESS_A pairs, where
                                                      # GROUP_INDEX counts the sorted validation crystal groups
    python launch/preview_predictions.py --compare    # also writes compare_<FIT>_update<N>_<crystal>_<T>A.png:
                                                      # ground truth, predictions, and TP / FP / FN side by side
    python launch/preview_predictions.py --compare --visible[=0.15]
                                                      # DISPLAY ONLY: draw only the ground-truth centres that are
                                                      # visible in the input; files get the suffix _visible
    python launch/preview_predictions.py --best       # use best.pt (best validation IR-AP so far) of a fit that
                                                      # is still training, instead of its newest checkpoint
    python launch/preview_predictions.py --intensity  # DISPLAY ONLY: also writes intensity_<FIT>_update<N>_<crystal>
                                                      # _<T>A.png, where the area of every marker is the peak's share
                                                      # of the frame's intensity (adapted Munshi definitions)

Read-only on the fit: it loads the newest resume checkpoint (or ``best.pt`` of a finished fit) into its own copy of
the model. It never reads the test split. The threshold is the one that maximizes count F1 on the whole validation
split for this checkpoint, the rule the study uses. It shares the GPU with training for about half a minute; this
slows the running fit slightly and does not change its results.

Each frame also carries the adapted Munshi et al. (2022) intensity-weighted accuracy (TP_int, FP_int, FN_int and
the accuracy; definitions in ``reports/munshi_adaptation.md``). That metric has its own matching (0.05 1/A = 2.5 px,
shortest pairs first), so its counts can differ slightly from the markers, which use the study's matcher (2 px).

``--visible`` changes the drawing only, never a score. A ground-truth centre counts as visible when the picture
(the model input on the plot's 0 to 1 grey scale) averages at least the given value (default 0.15) over the inner
half of its nominal disk. Hidden centres, and the predictions matched to them, are not drawn; the counts written on
the panels then refer to the visible centres. False detections, the adapted Munshi line and every number in the
.json except its ``visible_only`` block still use all A7 centres.

``--intensity`` draws one more figure and changes no score. Ground-truth markers are sized by ``I_G / G`` (A7 strength
in dataPots over the frame's sum), prediction markers by the background-subtracted disk sum in dataMeas over the
frame's sum ``P``. Its TP / FP / FN come from the adapted Munshi matching (2.5 px, shortest pairs first), so the
picture and its TP_int, FP_int and FN_int agree. With ``--visible`` the hidden centres and the predictions matched to
them are not drawn there either; the shares and the four values still use all A7 centres.

Output: ``<runs>/review/preview_<FIT>_update<N>.png`` and ``.json``; with ``--select`` the name also carries the
crystal and thickness, ``preview_<FIT>_update<N>_<crystal>_<thickness>A.png``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from bragg_spotiflow import cache, core, data, evaluate, labels, metrics, munshi, munshi_eval, train  # noqa: E402
from bragg_spotiflow import model as model_mod  # noqa: E402

GAMMA = 0.6
INIT = {"A": "general", "B": "synth_complex", "C": "random", "D": "fluo_live", "E": "hybiss"}


def visible_centres(image: np.ndarray, ref: np.ndarray, alpha_mrad: float, level: float) -> np.ndarray:
    """Display rule: mean of the displayed image over the inner half of the nominal disk is at least ``level``."""
    reach = max(1.5, 0.5 * munshi.disk_radius_px(alpha_mrad))
    span = int(np.floor(reach))
    dr, dc = np.mgrid[-span:span + 1, -span:span + 1]
    inside = dr ** 2 + dc ** 2 <= reach ** 2
    dr, dc = dr[inside], dc[inside]
    rr = np.clip(np.rint(ref[:, 0]).astype(int)[:, None] + dr, 0, image.shape[0] - 1)
    cc = np.clip(np.rint(ref[:, 1]).astype(int)[:, None] + dc, 0, image.shape[1] - 1)
    return image[rr, cc].mean(axis=1) >= level


def adapted_text(a: dict, short: bool = False) -> str:
    """One caption line with the adapted Munshi values of a frame."""
    def f(x):
        return "undefined" if x is None or not np.isfinite(x) else f"{x:.2f}"
    if short:
        return (f"Munshi-adapted acc. {f(a['accuracy'])} (TP_int {f(a['tp_int'])}, FP_int {f(a['fp_int'])}, "
                f"FN_int {f(a['fn_int'])})")
    return (f"Munshi-adapted accuracy {f(a['accuracy'])}  (TP_int {f(a['tp_int'])}, FP_int {f(a['fp_int'])}, "
            f"FN_int {f(a['fn_int'])})")


def compare_figure(images, kept, out, title, subtitle, adapted, hidden=None) -> None:
    """One row per frame: ground truth alone, predictions alone, then both compared as TP / FP / FN."""
    box = {"facecolor": "black", "alpha": 0.7, "edgecolor": "none", "pad": 3}
    fig, axes = plt.subplots(len(kept), 3, figsize=(24, 8.05 * len(kept) + 1.6), squeeze=False)
    for i, (row, ref, cand, tp, fp, missed) in enumerate(kept):
        ax = axes[i]
        for axis in ax:
            axis.imshow(images[i], cmap="gray", vmin=0, vmax=1)
            axis.add_patch(Circle((128, 128), cache.beam_radius_px(row.alpha_mrad), fill=False, ec="white",
                                  ls="--", lw=1.0))
            axis.set_xlim(0, 256); axis.set_ylim(256, 0)
            axis.set_xticks([]); axis.set_yticks([])
        ax[0].set_ylabel(f"{row.alpha_mrad:g} mrad", fontsize=18)
        ax[0].scatter(ref[:, 1], ref[:, 0], s=70, facecolors="none", edgecolors="#00d5ff", linewidths=1.1)
        what = "ground-truth centres" if hidden is None else f"visible ground-truth centres ({hidden[i]} hidden)"
        ax[0].text(5, 11, f"{len(ref)} {what}", color="#00d5ff", fontsize=14, fontweight="bold", bbox=box)
        ax[1].scatter(cand["col"], cand["row"], s=70, marker="D", facecolors="none", edgecolors="#ffd400",
                      linewidths=1.1)
        ax[1].text(5, 11, f"{len(cand)} predicted centres", color="#ffd400", fontsize=14, fontweight="bold", bbox=box)
        ax[2].scatter(ref[missed, 1], ref[missed, 0], s=70, marker="s", facecolors="none", edgecolors="#3fa7ff",
                      linewidths=1.2)
        ax[2].scatter(fp["col"], fp["row"], s=60, marker="x", color="red", linewidths=1.4)
        ax[2].scatter(tp["col"], tp["row"], s=90, facecolors="none", edgecolors="lime", linewidths=1.3)
        n_fn = int(missed.sum())
        ax[2].text(5, 11, f"TP {len(tp)}   FP {len(fp)}   FN {n_fn}" + ("" if hidden is None else "   (visible only)"),
                   color="white", fontsize=14, fontweight="bold", bbox=box)
        ax[2].text(5, 246, f"recall {len(tp) / max(len(ref), 1):.2f} (TP / ground truth)   precision "
                   f"{len(tp) / max(len(cand), 1):.2f} (TP / predictions)", color="white", fontsize=12, bbox=box)
        ax[2].text(5, 236, adapted_text(adapted[i]) + ("" if hidden is None else "  [all A7 centres]"),
                   color="#ffd400", fontsize=12, bbox=box)
    for axis, name in zip(axes[0], ("A. Ground truth (A7 centres)" if hidden is None else
                                    "A. Ground truth (A7 centres visible in the input)", "B. Model predictions",
                                    "C. Comparison: A against B")):
        axis.set_title(name, fontsize=19, fontweight="bold", pad=12)
    top = 1 - 0.25 / fig.get_figheight()
    fig.suptitle(title, fontsize=19, y=top)
    fig.text(0.5, top - 0.55 / fig.get_figheight(), subtitle, ha="center", va="top", fontsize=13)
    handles = [Line2D([], [], marker="o", ls="", mfc="none", mec="#00d5ff", ms=11),
               Line2D([], [], marker="D", ls="", mfc="none", mec="#ffd400", ms=10),
               Line2D([], [], marker="o", ls="", mfc="none", mec="lime", ms=12),
               Line2D([], [], marker="x", ls="", color="red", ms=10),
               Line2D([], [], marker="s", ls="", mfc="none", mec="#3fa7ff", ms=10),
               Line2D([], [], color="white", ls="--")]
    legend = fig.legend(handles, ["ground-truth centre", "predicted centre",
                                  "TP: prediction on a ground-truth centre (found)",
                                  "FP: prediction with no ground-truth centre (false)",
                                  "FN: ground-truth centre with no prediction (missed)",
                                  "direct-beam exclusion"], loc="lower center", ncol=6, fontsize=13,
                        facecolor="black", edgecolor="gray", bbox_to_anchor=(0.5, 0.15 / fig.get_figheight()))
    for text in legend.get_texts():
        text.set_color("white")
    fig.tight_layout(rect=(0, 0.75 / fig.get_figheight(), 1, 1 - 1.3 / fig.get_figheight()))
    with core.atomic_path(out) as tmp:
        fig.savefig(tmp, dpi=80, format="png")
    plt.close(fig)


AREA_PER_SHARE, AREA_MIN = 6000.0, 8.0


def share_area(share: np.ndarray) -> np.ndarray:
    """Marker area in points squared: proportional to the intensity share, with a floor so every marker shows."""
    return np.maximum(AREA_PER_SHARE * np.asarray(share, np.float64), AREA_MIN)


def intensity_figure(images, items, out, title, subtitle, adapted, hidden=None) -> None:
    """One row per frame, marker area = share of the frame's intensity: ground truth, predictions, TP / FP / FN.

    ``items``: per frame ``(row, ref_rc, ref_share, cand_rc, cand_share, matched, missed)`` after any display filter;
    ``matched`` flags the predictions with a ground-truth centre and ``missed`` the centres without a prediction.
    """
    box = {"facecolor": "black", "alpha": 0.7, "edgecolor": "none", "pad": 3}
    fig, axes = plt.subplots(len(items), 3, figsize=(24, 8.05 * len(items) + 1.6), squeeze=False)
    for i, (row, ref, ref_share, cand, cand_share, matched, missed) in enumerate(items):
        ax = axes[i]
        for axis in ax:
            axis.imshow(images[i], cmap="gray", vmin=0, vmax=1)
            axis.add_patch(Circle((128, 128), cache.beam_radius_px(row.alpha_mrad), fill=False, ec="white",
                                  ls="--", lw=1.0))
            axis.set_xlim(0, 256); axis.set_ylim(256, 0)
            axis.set_xticks([]); axis.set_yticks([])
        ax[0].set_ylabel(f"{row.alpha_mrad:g} mrad", fontsize=18)
        ax[0].scatter(ref[:, 1], ref[:, 0], s=share_area(ref_share), facecolors="none", edgecolors="#00d5ff",
                      linewidths=1.1)
        what = "ground-truth centres" if hidden is None else f"visible ground-truth centres ({hidden[i]} hidden)"
        ax[0].text(5, 11, f"{len(ref)} {what}", color="#00d5ff", fontsize=14, fontweight="bold", bbox=box)
        ax[0].text(5, 246, f"drawn centres carry {100 * ref_share.sum():.0f}% of the reference intensity",
                   color="white", fontsize=12, bbox=box)
        ax[1].scatter(cand[:, 1], cand[:, 0], s=share_area(cand_share), marker="D", facecolors="none",
                      edgecolors="#ffd400", linewidths=1.1)
        ax[1].text(5, 11, f"{len(cand)} predicted centres", color="#ffd400", fontsize=14, fontweight="bold", bbox=box)
        ax[1].text(5, 246, f"drawn predictions carry {100 * cand_share.sum():.0f}% of the predicted intensity",
                   color="white", fontsize=12, bbox=box)
        ax[2].scatter(ref[missed, 1], ref[missed, 0], s=share_area(ref_share[missed]), marker="s", facecolors="none",
                      edgecolors="#3fa7ff", linewidths=1.2)
        ax[2].scatter(cand[~matched, 1], cand[~matched, 0], s=share_area(cand_share[~matched]), marker="x",
                      color="red", linewidths=1.4)
        ax[2].scatter(cand[matched, 1], cand[matched, 0], s=share_area(cand_share[matched]), facecolors="none",
                      edgecolors="lime", linewidths=1.3)
        ax[2].text(5, 11, f"TP {int(matched.sum())}   FP {int((~matched).sum())}   FN {int(missed.sum())}"
                   + ("" if hidden is None else "   (visible only)"), color="white", fontsize=14, fontweight="bold",
                   bbox=box)
        ax[2].text(5, 246, f"drawn: TP {100 * cand_share[matched].sum():.1f}% and FP "
                   f"{100 * cand_share[~matched].sum():.1f}% of predicted intensity, FN "
                   f"{100 * ref_share[missed].sum():.1f}% of reference intensity", color="white", fontsize=12, bbox=box)
        ax[2].text(5, 236, adapted_text(adapted[i]) + ("" if hidden is None else "  [all A7 centres]"),
                   color="#ffd400", fontsize=12, bbox=box)
    for axis, name in zip(axes[0], ("A. Ground truth, sized by intensity" if hidden is None else
                                    "A. Visible ground truth, sized by intensity",
                                    "B. Predictions, sized by intensity", "C. TP / FP / FN, sized by intensity")):
        axis.set_title(name, fontsize=19, fontweight="bold", pad=12)
    top = 1 - 0.25 / fig.get_figheight()
    fig.suptitle(title, fontsize=19, y=top)
    fig.text(0.5, top - 0.55 / fig.get_figheight(), subtitle, ha="center", va="top", fontsize=13)
    size = lambda share: float(np.sqrt(share_area(share)))  # noqa: E731
    handles = [Line2D([], [], marker="o", ls="", mfc="none", mec="#00d5ff", ms=11),
               Line2D([], [], marker="D", ls="", mfc="none", mec="#ffd400", ms=10),
               Line2D([], [], marker="o", ls="", mfc="none", mec="lime", ms=12),
               Line2D([], [], marker="x", ls="", color="red", ms=10),
               Line2D([], [], marker="s", ls="", mfc="none", mec="#3fa7ff", ms=10),
               Line2D([], [], marker="o", ls="", mfc="none", mec="white", ms=size(0.001)),
               Line2D([], [], marker="o", ls="", mfc="none", mec="white", ms=size(0.01)),
               Line2D([], [], marker="o", ls="", mfc="none", mec="white", ms=size(0.05))]
    legend = fig.legend(handles, ["ground-truth centre", "predicted centre", "TP (found)", "FP (false)",
                                  "FN (missed)", "0.13% of the frame's intensity or less", "1%", "5%"],
                        loc="lower center", ncol=8, fontsize=13, facecolor="black", edgecolor="gray",
                        bbox_to_anchor=(0.5, 0.15 / fig.get_figheight()))
    for text in legend.get_texts():
        text.set_color("white")
    fig.tight_layout(rect=(0, 0.75 / fig.get_figheight(), 1, 1 - 1.3 / fig.get_figheight()))
    with core.atomic_path(out) as tmp:
        fig.savefig(tmp, dpi=80, format="png")
    plt.close(fig)


def main() -> None:
    cfg = core.load_config()
    runs = cfg["machine"]["runs"]
    compare = "--compare" in sys.argv[1:]
    shown = [a for a in sys.argv[1:] if a == "--visible" or a.startswith("--visible=")]
    visible = (float(shown[-1].split("=", 1)[1]) if "=" in shown[-1] else 0.15) if shown else None
    use_best = "--best" in sys.argv[1:]
    by_intensity = "--intensity" in sys.argv[1:]
    args = [a for a in sys.argv[1:] if not a.startswith("--select=")
            and a not in ("--compare", "--best", "--intensity") and a not in shown]
    select = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--select=")]
    selection = [(int(g), float(t)) for g, t in (pair.split(":") for pair in ",".join(select).split(","))] \
        if select else [(0, 200.0)]
    name = args[0] if args else core.read_json(runs / "status.json").get("fit")
    config_id, seed = name.split("_s")
    folder = runs / "fits" / name
    device = torch.device("cuda")
    net = model_mod.build_model(config_id, int(seed))
    if (folder / "done.json").exists() or use_best:
        best = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
        net.load_state_dict(best["model"])
        update, stage = best["update"], f"best checkpoint (epoch {best['epoch']})"
        if not (folder / "done.json").exists():
            stage = f"best checkpoint so far (epoch {best['epoch']}), fit still training"
    else:
        checkpoint = train.load_checkpoint(folder)
        net.load_state_dict(checkpoint["model"])
        update = checkpoint["state"]["update"]
        stage = "still training"
    total = core.read_json(runs / "benchmark" / "budget.json")["updates_per_fit"]
    net = net.to(device).eval()
    context = train.make_context(cfg)
    val = context["val_frames"]
    pred, _ = train.predict(cfg, net, val, context["dataset"], device)
    group_ids = np.unique(context["group_index"][val])
    local = np.full(context["n_groups"], -1)
    local[group_ids] = np.arange(len(group_ids))
    scored = metrics.score(pred, val, local[context["group_index"][val]], len(group_ids), context["centres"],
                           radius=float(cfg["decode"]["match_radius_px"]))
    v3 = metrics.load_v3(cfg)
    weights = v3.reference_weights(scored.ref_strength, scored.ref_frame, scored.frame_group, scored.n_groups,
                                   metrics.PRIMARY)
    chosen = evaluate.choose_thresholds(scored, weights.weight, float(cfg["decode"]["max_fp_per_frame"]))["f1"]
    point = metrics.point_scores(scored)
    threshold = chosen["threshold"]

    centres, _ = labels.load(cfg)
    m = context["manifest"]
    val_rows = m[(m["split"] == "val") & m["eligible"]]
    groups = sorted(val_rows["group"].unique())
    for position, thickness in selection:
        if not 0 <= position < len(groups):
            raise SystemExit(f"group index {position} out of range: {len(groups)} validation groups")
        rows = val_rows[(val_rows["group"] == groups[position]) & (val_rows["thickness_A"] == thickness)]
        if rows.empty:
            raise SystemExit(f"no eligible validation frame for group index {position} at {thickness} A")
        default = (position, thickness) == (0, 200) and len(selection) == 1
        # One frame per angle for this validation group and thickness.
        rows = rows.sort_values(["crystal", "alpha_mrad"]).groupby("alpha_mrad").head(1).sort_values("alpha_mrad")
        frames = rows["frame"].to_numpy()
        items = [context["dataset"][int(f)] for f in frames]
        batch = data.unpack({"rec": torch.stack([i["rec"] for i in items]),
                             "valid": torch.stack([i["valid"] for i in items]),
                             "frame": torch.tensor([i["frame"] for i in items])}, device)
        with torch.no_grad():
            prob = torch.sigmoid(net(batch["img"])["heatmaps"][0][:, 0]).cpu().numpy()
        images = batch["img"][:, 0].cpu().numpy() ** GAMMA

        lo, hi = 80, 176
        suffix = "" if visible is None else "_visible"
        rule = "" if visible is None else (
            f"\nDISPLAY ONLY: a ground-truth centre is drawn when the picture averages at least {visible:g} (grey "
            "scale 0 to 1) over the inner half of its disk. Hidden centres and the predictions on them are not drawn. "
            "Training and all scores still use every A7 centre.")
        fig, axes = plt.subplots(3, 5, figsize=(24, 15.2))
        summary, kept, hidden_counts, sized = [], [], [], []
        inputs = munshi_eval.frame_inputs(cfg, m, frames)
        adapted = munshi_eval.frame_table(inputs, m, centres, pred, frames,
                                          threshold)[["accuracy", "tp_int", "fp_int", "fn_int", "tp", "fp", "fn"]]
        adapted = [{k: (None if not np.isfinite(v) else float(v)) for k, v in row.items()}
                   for row in adapted.to_dict("records")]
        for i, (frame, row) in enumerate(zip(frames, rows.itertuples())):
            ref = labels.frame_centres(centres, int(frame))
            a, b = np.searchsorted(pred["frame"], [frame, frame + 1])
            cand = pred[a:b]
            cand = cand[cand["score"] >= threshold]
            index, _ = metrics.ranked_matches(np.column_stack([cand["row"], cand["col"]]), ref[:, :2], 2.0)
            tp, fp = cand[index >= 0], cand[index < 0]
            missed = np.ones(len(ref), bool)
            missed[index[index >= 0]] = False
            order = np.argsort(-ref[:, 3], kind="stable")
            percentile = np.empty(len(ref))
            percentile[order] = (np.arange(len(ref)) + 0.5) / len(ref)
            strong, weak = percentile <= 0.10, percentile > 0.75
            found = ~missed
            summary.append({"frame": int(frame), "alpha_mrad": float(row.alpha_mrad), "references": int(len(ref)),
                            "tp": int(len(tp)), "fp": int(len(fp)), "fn": int(missed.sum()),
                            "strong_found": f"{int(found[strong].sum())} of {int(strong.sum())}",
                            "weak_found": f"{int(found[weak].sum())} of {int(weak.sum())}",
                            "munshi_adapted": adapted[i]})
            note = f"strong found {summary[-1]['strong_found']}; weak found {summary[-1]['weak_found']}"
            if by_intensity:
                # Same inputs and matching as munshi_eval.frame_table, kept per peak for the drawing.
                item = inputs[int(frame)]
                cand_rc = np.column_stack([cand["row"], cand["col"]]).astype(np.float64)
                disk = munshi.disk_intensity(item["residual"], cand["row"], cand["col"], item["radius"])
                pair = munshi.match_by_distance(munshi.to_reciprocal(cand_rc, item["q_row"], item["q_col"]),
                                                munshi.to_reciprocal(ref[:, :2], item["q_row"], item["q_col"]),
                                                munshi.THRESHOLD_INV_A)
                lost = np.ones(len(ref), bool)
                lost[pair[pair >= 0]] = False
                cand_share = disk / disk.sum() if disk.sum() > 0 else np.zeros(len(disk))
                ref_share = ref[:, 3] / ref[:, 3].sum() if ref[:, 3].sum() > 0 else np.zeros(len(ref))
                keep_ref, keep_cand = np.ones(len(ref), bool), np.ones(len(cand), bool)
                if visible is not None:
                    keep_ref = visible_centres(images[i], ref, float(row.alpha_mrad), visible)
                    keep_cand[pair >= 0] = keep_ref[pair[pair >= 0]]
                sized.append((row, ref[keep_ref, :2], ref_share[keep_ref], cand_rc[keep_cand], cand_share[keep_cand],
                              (pair >= 0)[keep_cand], lost[keep_ref]))
            if visible is not None:
                # Display only: drop the centres that are not visible in the input, and the predictions matched to them.
                see = visible_centres(images[i], ref, float(row.alpha_mrad), visible)
                on_hidden = np.zeros(len(cand), bool)
                on_hidden[index >= 0] = ~see[index[index >= 0]]
                hidden_counts.append(int((~see).sum()))
                tp, cand, ref, missed = cand[(index >= 0) & ~on_hidden], cand[~on_hidden], ref[see], missed[see]
                summary[-1]["visible_only"] = {"level": visible, "references": int(len(ref)),
                                               "hidden": hidden_counts[-1], "tp": int(len(tp)),
                                               "fn": int(missed.sum())}
                note = f"visible centres only; {hidden_counts[-1]} hidden"
            kept.append((row, ref, cand, tp, fp, missed))
            ax = axes[i]
            ax[0].imshow(images[i], cmap="gray", vmin=0, vmax=1)
            ax[0].set_ylabel(f"{row.alpha_mrad:g} mrad", fontsize=14)
            ax[1].imshow(images[i], cmap="gray", vmin=0, vmax=1)
            ax[1].scatter(ref[:, 1], ref[:, 0], s=12, facecolors="none", edgecolors="#00d5ff", linewidths=0.5)
            ax[1].text(6, 13, f"{len(ref)} {'visible ' if visible is not None else ''}ground-truth centres",
                       color="white", fontsize=10, fontweight="bold",
                       bbox={"facecolor": "black", "alpha": 0.65, "edgecolor": "none", "pad": 2.5})
            ax[2].imshow(prob[i], cmap="viridis", vmin=0, vmax=1)
            for k, (x0, x1) in ((3, (0, 256)), (4, (lo, hi))):
                scale = 1.0 if k == 3 else 3.0
                ax[k].imshow(images[i], cmap="gray", vmin=0, vmax=1)
                ax[k].scatter(ref[missed, 1], ref[missed, 0], s=13 * scale, marker="s", facecolors="none",
                              edgecolors="#3fa7ff", linewidths=0.6)
                ax[k].scatter(fp["col"], fp["row"], s=16 * scale, marker="x", color="red", linewidths=0.8)
                ax[k].scatter(tp["col"], tp["row"], s=26 * scale, facecolors="none", edgecolors="lime", linewidths=0.9)
                ax[k].add_patch(Circle((128, 128), cache.beam_radius_px(row.alpha_mrad), fill=False, ec="white",
                                       ls="--", lw=0.8))
                ax[k].set_xlim(x0, x1); ax[k].set_ylim(x1, x0)
            ax[3].add_patch(Rectangle((lo, lo), hi - lo, hi - lo, fill=False, ec="white", lw=0.8))
            ax[3].text(6, 13, f"found {len(tp)}, false {len(fp)}, missed {int(missed.sum())}", color="white",
                       fontsize=10, fontweight="bold",
                       bbox={"facecolor": "black", "alpha": 0.65, "edgecolor": "none", "pad": 2.5})
            ax[3].text(6, 250, note, color="white", fontsize=9, bbox={"facecolor": "black", "alpha": 0.65, "edgecolor": "none",
                                                        "pad": 2.5})
            ax[3].text(6, 238, adapted_text(adapted[i], short=True), color="#ffd400", fontsize=7,
                       bbox={"facecolor": "black", "alpha": 0.65, "edgecolor": "none", "pad": 2.5})
            for axis in ax:
                axis.set_xticks([]); axis.set_yticks([])
        for axis, title in zip(axes[0], ("1. Input (what the model sees)", "2. Ground truth (A7 centres)",
                                         "3. Model output: heatmap of predicted centres",
                                         "4. Predictions against ground truth", "5. Zoom on the centre (white box)")):
            axis.annotate(title, (0.5, 1.03), xycoords="axes fraction", ha="center", fontsize=13, fontweight="bold")
        crystal = rows.iloc[0]["crystal"][:8]
        fig.suptitle(f"PREVIEW on validation frames: fit {name} ({INIT[config_id[0]]} start), {stage}, after "
                     f"{update:,} of {total:,} updates ({100 * update / total:.0f}%)", fontsize=16, y=0.995)
        fig.text(0.5, 0.967, f"Validation crystal {crystal}, thickness {thickness:g} Å. Threshold: probability "
                 f"{chosen['probability']:.2f}, the value that maximizes F1 on all {len(val):,} validation frames for "
                 f"this checkpoint.\nWhole validation split at this point: IR-AP {point['irap']:.3f}, precision "
                 f"{chosen['val_precision']:.2f}, recall {chosen['val_recall']:.2f}, "
                 f"{chosen['val_fp_per_frame']:.0f} false detections per frame. Not a final result: the test set is "
                 "closed and training continues. Yellow line: adapted Munshi et al. accuracy of the frame (own "
                 "matching, 2.5 px)." + rule, ha="center", va="top", fontsize=11)
        handles = [Line2D([], [], marker="o", ls="", mfc="none", mec="lime", ms=9),
                   Line2D([], [], marker="x", ls="", color="red", ms=8),
                   Line2D([], [], marker="s", ls="", mfc="none", mec="#3fa7ff", ms=7),
                   Line2D([], [], marker="o", ls="", mfc="none", mec="#00d5ff", ms=6),
                   Line2D([], [], color="white", ls="--")]
        legend = fig.legend(handles, ["TP: predicted centre within 2 px of a ground-truth centre (found)",
                                      "FP: predicted centre with no ground-truth centre (false detection)",
                                      "FN: ground-truth centre with no prediction (missed)", "ground-truth centre",
                                      "direct-beam exclusion"], loc="lower center", ncol=5, fontsize=10.5,
                            facecolor="black", edgecolor="gray", bbox_to_anchor=(0.5, 0.004))
        for text in legend.get_texts():
            text.set_color("white")
        fig.tight_layout(rect=(0, 0.035, 1, 0.935))
        tag = ("" if default else f"_{crystal}_{thickness:g}A") + suffix
        out = runs / "review" / f"preview_{name}_update{update}{tag}.png"
        with core.atomic_path(out) as tmp:
            fig.savefig(tmp, dpi=90, format="png")
        plt.close(fig)
        core.write_json(out.with_suffix(".json"), {"fit": name, "update": update, "updates_total": total,
                                                   "crystal": crystal, "thickness_A": float(thickness),
                                                   "validation": {**point, **chosen}, "frames": summary})
        print(out)
        if compare:
            crystal_tag = f"_{crystal}_{thickness:g}A{suffix}"
            out = runs / "review" / f"compare_{name}_update{update}{crystal_tag}.png"
            compare_figure(images, kept, out,
                           f"Ground truth against model predictions: fit {name} ({INIT[config_id[0]]} start), {stage}, "
                           f"after {update:,} of {total:,} updates ({100 * update / total:.0f}%)",
                           f"Validation crystal {crystal}, thickness {thickness:g} Å. A prediction is kept when its "
                           f"probability is at least {chosen['probability']:.2f}. A prediction within 2 px of a "
                           "ground-truth centre is a match. Not a final result: training continues.\nYellow "
                           "line: adapted Munshi et al. (2022) intensity-weighted accuracy of the frame (predicted "
                           "intensity = background-subtracted disk sum in dataMeas, reference intensity = A7 I_G "
                           "in dataPots; its own matching, 0.05 1/Å = 2.5 px)." + rule, adapted,
                           hidden_counts if visible is not None else None)
            print(out)
        if by_intensity:
            out = runs / "review" / f"intensity_{name}_update{update}_{crystal}_{thickness:g}A{suffix}.png"
            intensity_figure(images, sized, out,
                             f"Detections weighted by intensity: fit {name} ({INIT[config_id[0]]} start), {stage}, "
                             f"after {update:,} of {total:,} updates ({100 * update / total:.0f}%)",
                             f"Validation crystal {crystal}, thickness {thickness:g} Å. A prediction is kept when its "
                             f"probability is at least {chosen['probability']:.2f}. Marker area = the peak's share of "
                             "the frame's summed intensity (small markers = weak peaks). Not a final result.\n"
                             "Ground truth: A7 I_G in dataPots over the frame's sum G. Predictions: background-"
                             "subtracted disk sum in dataMeas over the frame's sum P. Matching: adapted Munshi et "
                             "al. (2022), 0.05 1/Å = 2.5 px, shortest pairs first." + rule, adapted,
                             hidden_counts if visible is not None else None)
            print(out)
        print({"update": update, "val_irap": round(point["irap"], 4), **{k: round(v, 3) for k, v in chosen.items()}})
        for row in summary:
            print(row)


if __name__ == "__main__":
    main()
