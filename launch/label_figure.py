#!/usr/bin/env python
"""Explanatory figures of the ground truth (no predictions): what the model sees and where the A7 centres are.

    python launch/label_figure.py

Writes two files beside the label stage's own ``overlay.png`` (same nine frames, read-only on everything else):

- ``labels/overlay_labelled.png``: the nine frames with a legend, centres coloured by reference strength, the
  excluded direct beam, row and column labels and a scale bar;
- ``labels/overlay_explained.png``: one crystal at the three angles, step by step: the input, the potential the
  labels come from, the labels on the input, and a zoom on the centre.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import h5py  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from bragg_spotiflow import cache, core, labels  # noqa: E402
from bragg_spotiflow.audit import log_window  # noqa: E402

STRONG, MEDIUM, WEAK = "#ffd60a", "#00d5ff", "#ff5fa2"
GAMMA = 0.6        # display only: brightens faint disks; the model gets the log window itself


def classes(strength: np.ndarray) -> np.ndarray:
    """0 strong (top 10% of the frame), 1 medium, 2 weak (bottom 25%): the strata used in the study."""
    order = np.argsort(-strength, kind="stable")
    percentile = np.empty(len(strength))
    percentile[order] = (np.arange(len(strength)) + 0.5) / len(strength)
    return np.where(percentile <= 0.10, 0, np.where(percentile > 0.75, 2, 1))


def draw_centres(ax, pts: np.ndarray, scale: float = 1.0) -> None:
    kind = classes(pts[:, 3])
    for k, color, size, width in ((2, WEAK, 9, 0.6), (1, MEDIUM, 14, 0.6), (0, STRONG, 34, 1.1)):
        sel = kind == k
        ax.scatter(pts[sel, 1], pts[sel, 0], s=size * scale, facecolors="none", edgecolors=color, linewidths=width)


def draw_beam(ax, alpha: float, label: bool = False) -> None:
    radius = cache.beam_radius_px(alpha)
    ax.add_patch(Circle((128, 128), radius, fill=False, ec="white", ls="--", lw=1.0))
    if label:
        ax.annotate("direct beam\n(excluded, no label)", (128 + radius * 0.7, 128 - radius * 0.7), (150, 60),
                    color="white", fontsize=8, arrowprops={"arrowstyle": "->", "color": "white", "lw": 0.8})


def scale_bar(ax) -> None:
    ax.plot([12, 37], [244, 244], color="white", lw=2.5)
    ax.text(12, 238, "0.5 Å⁻¹ (25 px)", color="white", fontsize=7)


def legend_handles() -> list:
    def ring(color, size):
        return Line2D([], [], marker="o", ls="", mfc="none", mec=color, ms=size)
    return [ring(STRONG, 9), ring(MEDIUM, 6), ring(WEAK, 4.5), Line2D([], [], color="white", ls="--")], [
        "strong reference (top 10% of the frame)", "medium reference", "weak reference (bottom 25%)",
        "direct-beam exclusion radius"]


def load(cfg, row):
    with h5py.File(cfg["machine"]["data_root"] / row["relpath"], "r") as h:
        meas, pots = h["dataMeas"][:, :, int(row["depth_index"])], h["dataPots"][:, :, int(row["depth_index"])]
    w = cfg["data"]["log_window"]
    return log_window(meas, w["offset"], w["ceiling"]) ** GAMMA, pots


def main() -> None:
    cfg = core.load_config()
    runs = cfg["machine"]["runs"]
    manifest = pd.read_parquet(runs / "audit" / "manifest.parquet")
    centres, _ = labels.load(cfg)
    angles = cfg["data"]["angles_mrad"]
    picks = {}                                             # the nine frames of the label stage's overlay.png
    for alpha in angles:
        rows = manifest[manifest["alpha_mrad"] == alpha]
        for j, depth in enumerate((1, 9, 21)):
            sub = rows[rows["depth_index"] == depth]
            picks[(alpha, j)] = sub.iloc[(len(sub) // 3) * j + 5]
    describe = {1.0: "1 mrad\nsmall, separate disks", 2.0: "2 mrad\nlarger disks, starting to touch",
                4.0: "4 mrad\nlarge, overlapping disks"}

    # ---- Figure 1: the nine frames, labelled ----
    fig, axes = plt.subplots(3, 3, figsize=(15, 16.4))
    for i, alpha in enumerate(angles):
        for j in range(3):
            row = picks[(alpha, j)]
            image, _ = load(cfg, row)
            pts = labels.frame_centres(centres, int(row["frame"]))
            ax = axes[i, j]
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            draw_centres(ax, pts)
            draw_beam(ax, alpha, label=(i == 0 and j == 0))
            scale_bar(ax)
            ax.text(6, 13, f"{len(pts)} ground-truth centres", color="white", fontsize=10, fontweight="bold",
                    bbox={"facecolor": "black", "alpha": 0.65, "edgecolor": "none", "pad": 2.5})
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(describe[alpha], fontsize=12)
            if i == 0:
                ax.annotate(f"crystal {row['crystal'][:8]}, thickness {int(row['thickness_A'])} Å", (0.5, 1.03),
                            xycoords="axes fraction", ha="center", fontsize=12, fontweight="bold")
    fig.suptitle("Ground truth only (no predictions): what the model sees, and the centres it is asked to find",
                 fontsize=15, y=0.995)
    fig.text(0.5, 0.972, "Grey image = dataMeas, the model's input (log window; display brightened). Circles = A7 "
             "reference centres, computed from the simulated potential (dataPots), never from the grey image.\n"
             "Colour = strength of the reflection in the potential, not brightness in the image; strong ones usually "
             "sit on bright disks. Further out the disks fade: many cyan and nearly all pink circles mark\n"
             "reflections that are hard or impossible to see, yet each one counts as a centre to find.",
             ha="center", va="top", fontsize=10.5)
    handles, names = legend_handles()
    legend = fig.legend(handles, names, loc="lower center", ncol=4, fontsize=10.5, frameon=True, facecolor="black",
                        edgecolor="gray", bbox_to_anchor=(0.5, 0.004))
    for text in legend.get_texts():
        text.set_color("white")
    fig.tight_layout(rect=(0, 0.035, 1, 0.93))
    out1 = runs / "labels" / "overlay_labelled.png"
    with core.atomic_path(out1) as tmp:
        fig.savefig(tmp, dpi=105, format="png")
    plt.close(fig)

    # ---- Figure 2: one crystal, step by step ----
    lo, hi = 80, 176
    fig, axes = plt.subplots(3, 4, figsize=(19, 14.6))
    for i, alpha in enumerate(angles):
        row = picks[(alpha, 1)]
        image, pots = load(cfg, row)
        pts = labels.frame_centres(centres, int(row["frame"]))
        kind = classes(pts[:, 3])
        a = axes[i]
        a[0].imshow(image, cmap="gray", vmin=0, vmax=1)
        a[0].set_ylabel(describe[alpha], fontsize=12)
        scale_bar(a[0])
        a[1].imshow(np.log1p(pots), cmap="magma")
        a[2].imshow(image, cmap="gray", vmin=0, vmax=1)
        draw_centres(a[2], pts)
        draw_beam(a[2], alpha, label=(i == 0))
        a[2].add_patch(Rectangle((lo, lo), hi - lo, hi - lo, fill=False, ec="white", lw=0.8))
        a[2].text(6, 13, f"{len(pts)} centres: {int((kind == 0).sum())} strong, {int((kind == 1).sum())} medium, "
                  f"{int((kind == 2).sum())} weak", color="white", fontsize=9.5, fontweight="bold",
                  bbox={"facecolor": "black", "alpha": 0.65, "edgecolor": "none", "pad": 2.5})
        a[3].imshow(image, cmap="gray", vmin=0, vmax=1)
        inside = (pts[:, 0] > lo) & (pts[:, 0] < hi) & (pts[:, 1] > lo) & (pts[:, 1] < hi)
        draw_centres(a[3], pts[inside], scale=3.0)
        draw_beam(a[3], alpha)
        a[3].set_xlim(lo, hi); a[3].set_ylim(hi, lo)
        for ax in a:
            ax.set_xticks([]); ax.set_yticks([])
    for ax, title in zip(axes[0], ("1. Input: what the model sees\n(dataMeas, log window)",
                                   "2. Where the labels come from\n(dataPots, the simulated potential; log scale)",
                                   "3. Ground truth on the input\n(A7 centres from step 2)",
                                   "4. Zoom on the centre\n(white box in step 3)")):
        ax.annotate(title, (0.5, 1.03), xycoords="axes fraction", ha="center", fontsize=12.5, fontweight="bold")
    row = picks[(angles[0], 1)]
    fig.suptitle(f"How the ground truth is made (no predictions): crystal {row['crystal'][:8]}, thickness "
                 f"{int(row['thickness_A'])} Å, at the three convergence angles", fontsize=15, y=0.995)
    fig.text(0.5, 0.962, "Each sharp peak of the potential (step 2) is one reflection. A7 keeps the significant "
             "peaks outside the direct beam and at least 2 px from the border; their positions are the centres "
             "(step 3).\nThe same reflections appear in the input as disks, bright near the centre and fading "
             "outwards. The model must output a centre for each one, including those it can hardly see. Colour = "
             "strength in the potential, not brightness in the image.",
             ha="center", va="top", fontsize=10.5)
    handles, names = legend_handles()
    legend = fig.legend(handles, names, loc="lower center", ncol=4, fontsize=10.5, frameon=True, facecolor="black",
                        edgecolor="gray", bbox_to_anchor=(0.5, 0.004))
    for text in legend.get_texts():
        text.set_color("white")
    fig.tight_layout(rect=(0, 0.035, 1, 0.925))
    out2 = runs / "labels" / "overlay_explained.png"
    with core.atomic_path(out2) as tmp:
        fig.savefig(tmp, dpi=100, format="png")
    plt.close(fig)
    print(out1, out2, sep="\n")


if __name__ == "__main__":
    main()
