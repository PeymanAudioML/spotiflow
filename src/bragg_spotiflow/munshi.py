"""Intensity-weighted Bragg spot detection accuracy of Munshi et al. (2022), Eqs. (1)-(4), per diffraction pattern.

Munshi et al., npj Comput. Mater. 8, 254 (2022), p. 3. With ``P`` and ``G`` the summed intensities of all predicted and
all ground-truth peaks, ``T`` and ``F`` those of the matched and unmatched predicted peaks and ``M`` that of the missed
ground-truth peaks::

    TP_int = T / P          (2)
    FP_int = F / P          (3)
    FN_int = M / G          (4)
    Accuracy = TP_int / (TP_int + FP_int + FN_int)          (1)

Choices made here, where the paper leaves room:

* Matching: every prediction-reference pair within the threshold (inclusive) is processed from the shortest distance
  to the longest, and a pair is accepted only if both peaks are still unused. Ties in distance go to the lower
  prediction index, then the lower reference index. This is not the study's ranked matcher
  (:func:`bragg_spotiflow.metrics.ranked_matches`), which orders by score and uses 2 px.
* Eq. (2) uses the predicted intensities of the matched peaks, so ``T + F = P``.
* The threshold is 0.05 1/A in reciprocal space. Positions are converted with the dataset's own axes
  (:func:`to_reciprocal`); at this dataset's 0.02 1/A per pixel the threshold is 2.5 px (2.304 px at the paper's
  0.0217 1/A per pixel).
* Predicted intensities are an input. The study's decoder (:mod:`bragg_spotiflow.decode`) returns centres and a
  confidence only; neither the confidence nor unit weights stand in for an intensity. Without intensities,
  ``TP_int``, ``FP_int`` and the accuracy are reported as missing, and ``FN_int``, which needs ground-truth
  intensities only, is still returned.
* A zero denominator makes the affected values undefined: ``None``, with the reason under ``"undefined"``.

Intensity definitions of the study's adaptation (decided by Peyman on 22 December 2026; ``reports/
munshi_adaptation.md`` has the evidence):

* Ground truth: A7's ``I_G`` on ``dataPots`` (height of the sigma = 0.5 px blurred potential at the refined centre
  above the median of the ring 3..7 px around it), as stored with the labels.
* Prediction: :func:`disk_intensity` on linear ``dataMeas`` at the predicted centre: the sum over the convergent-beam
  disk (nominal radius ``alpha / (lambda dq)``) of the pattern minus :func:`radial_background`, floored at zero.
  A7's own point estimator (:func:`a7_point_intensity`) is not used for predictions: its background ring lies inside
  a disk of 4 mrad, so it returns zero for such a disk.

Because the two sides are measured on different signals, this is an adaptation of the paper's accuracy, not the
paper's number. ``TP_int`` and ``FP_int`` are fractions of ``P`` and ``FN_int`` is a fraction of ``G``, so the two
scales never meet in one ratio.
"""

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from .audit import DQ, WAVELENGTH_A

THRESHOLD_INV_A = 0.05
MISSING = "predicted peak intensities are missing"
BACKGROUND_PERCENTILE = 10.0
CENTRE = (128, 128)


# ---------------------------------------------------------------------------------------------------------------------
# Intensity of a predicted peak in linear dataMeas
# ---------------------------------------------------------------------------------------------------------------------


def disk_radius_px(alpha_mrad: float) -> float:
    """Nominal radius of a convergent-beam disk, ``alpha / (lambda dq)`` (2.54, 5.08, 10.16 px at 1, 2, 4 mrad)."""
    return float(alpha_mrad * 1e-3 / WAVELENGTH_A / DQ)


@lru_cache(maxsize=8)
def _rings(shape: tuple[int, int], centre: tuple[int, int]):
    rows, cols = np.mgrid[:shape[0], :shape[1]]
    radius = np.rint(np.hypot(rows - centre[0], cols - centre[1])).astype(np.int64)
    order = np.argsort(radius.ravel(), kind="stable")
    bounds = np.searchsorted(radius.ravel()[order], np.arange(radius.max() + 2))
    return radius, order, bounds


def radial_background(plane: np.ndarray, percentile: float = BACKGROUND_PERCENTILE,
                      centre: tuple[int, int] = CENTRE) -> np.ndarray:
    """Background image: at each pixel the given percentile of ``plane`` over the ring of the same integer radius.

    A low percentile follows the intensity between the disks and the azimuthally uniform direct beam, and is hardly
    moved by the disks themselves.
    """
    plane = np.asarray(plane, np.float64)
    radius, order, bounds = _rings(plane.shape, tuple(centre))
    flat = plane.ravel()[order]
    profile = np.array([np.percentile(flat[bounds[i]:bounds[i + 1]], percentile) for i in range(len(bounds) - 1)])
    return profile[radius]


@lru_cache(maxsize=16)
def _offsets(lo2: float, hi2: float):
    reach = int(np.floor(np.sqrt(hi2)))
    dr, dc = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    keep = (dr ** 2 + dc ** 2 >= lo2) & (dr ** 2 + dc ** 2 <= hi2)
    return dr[keep], dc[keep]


def disk_intensity(plane: np.ndarray, rows, cols, radius: float, background: np.ndarray | None = None) -> np.ndarray:
    """Background-subtracted integrated intensity of a disk of ``radius`` px at each centre, floored at zero.

    The footprint is every pixel within ``radius`` of the pixel nearest the centre; pixels outside the image are left
    out. ``background`` is subtracted pixel by pixel before the sum (``None``: nothing is subtracted).
    """
    plane = np.asarray(plane, np.float64)
    if background is not None:
        plane = plane - background
    ri = np.rint(np.asarray(rows, np.float64)).astype(np.int64).reshape(-1)
    ci = np.rint(np.asarray(cols, np.float64)).astype(np.int64).reshape(-1)
    dr, dc = _offsets(0.0, float(radius) ** 2)
    rr, cc = ri[:, None] + dr, ci[:, None] + dc
    inside = (rr >= 0) & (rr < plane.shape[0]) & (cc >= 0) & (cc < plane.shape[1])
    values = plane[np.clip(rr, 0, plane.shape[0] - 1), np.clip(cc, 0, plane.shape[1] - 1)]
    return np.maximum(np.where(inside, values, 0.0).sum(axis=1), 0.0)


def a7_point_intensity(plane: np.ndarray, rows, cols) -> np.ndarray:
    """A7's strength ``I_G`` evaluated on any plane: blurred height at the centre above the median of the ring 3..7 px.

    It reproduces the stored labels on ``dataPots``. It is here to show why it is not used on ``dataMeas``: for a
    disk wider than the ring the median is taken inside the disk.
    """
    rows, cols = np.asarray(rows, np.float64).reshape(-1), np.asarray(cols, np.float64).reshape(-1)
    blur = gaussian_filter(np.asarray(plane), 0.5).astype(np.float64)
    h, w = blur.shape
    dr, dc = _offsets(9.0, 49.0)
    ri, ci = np.rint(rows).astype(np.int64), np.rint(cols).astype(np.int64)
    median = np.median(blur[np.clip(ri[:, None] + dr, 0, h - 1), np.clip(ci[:, None] + dc, 0, w - 1)], axis=1)
    r0, c0 = np.clip(np.floor(rows).astype(np.int64), 0, h - 2), np.clip(np.floor(cols).astype(np.int64), 0, w - 2)
    fr, fc = rows - r0, cols - c0
    centre = (blur[r0, c0] * (1 - fr) * (1 - fc) + blur[r0 + 1, c0] * fr * (1 - fc)
              + blur[r0, c0 + 1] * (1 - fr) * fc + blur[r0 + 1, c0 + 1] * fr * fc)
    return np.maximum(centre - median, 0.0)


# ---------------------------------------------------------------------------------------------------------------------
# Matching and Eqs. (1)-(4)
# ---------------------------------------------------------------------------------------------------------------------


def to_reciprocal(row_col: np.ndarray, q_row: np.ndarray, q_col: np.ndarray) -> np.ndarray:
    """Pixel positions ``(n, 2)`` (row, col; fractional) as reciprocal-space coordinates, using the file's own axes.

    ``q_row`` and ``q_col`` are the axes stored with the data (``qx`` and ``qy`` of a training file, flattened). They
    must be uniformly spaced; the conversion is ``q[0] + position * step`` on each axis.
    """
    row_col = np.asarray(row_col, np.float64).reshape(-1, 2)
    out = np.empty_like(row_col)
    for k, axis in enumerate((q_row, q_col)):
        axis = np.asarray(axis, np.float64).ravel()
        steps = np.diff(axis)
        if len(axis) < 2 or steps[0] == 0 or not np.allclose(steps, steps[0], rtol=1e-9, atol=0):
            raise ValueError("reciprocal axis is not uniformly spaced")
        out[:, k] = axis[0] + row_col[:, k] * steps[0]
    return out


def match_by_distance(pred: np.ndarray, ref: np.ndarray, threshold: float) -> np.ndarray:
    """For each prediction the matched reference index (-1 = unmatched), pairs taken from shortest to longest."""
    pred, ref = np.asarray(pred, np.float64).reshape(-1, 2), np.asarray(ref, np.float64).reshape(-1, 2)
    ref_index = np.full(len(pred), -1, dtype=np.int64)
    if not len(pred) or not len(ref):
        return ref_index
    edges = cKDTree(pred).sparse_distance_matrix(cKDTree(ref), np.nextafter(threshold, np.inf),
                                                 output_type="coo_matrix")
    d = np.hypot(*(pred[edges.row] - ref[edges.col]).T)
    keep = d <= threshold
    p, r, d = edges.row[keep], edges.col[keep], d[keep]
    order = np.lexsort((r, p, d))
    taken = np.zeros(len(ref), bool)
    for pi, ri in zip(p[order].tolist(), r[order].tolist()):
        if ref_index[pi] < 0 and not taken[ri]:
            ref_index[pi] = ri
            taken[ri] = True
    return ref_index


def _intensities(values, n: int, name: str) -> np.ndarray:
    values = np.asarray(values, np.float64).ravel()
    if len(values) != n:
        raise ValueError(f"{name}: {len(values)} intensities for {n} peaks")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{name}: intensities must be finite and nonnegative")
    return values


def intensity_accuracy(pred_q: np.ndarray, ref_q: np.ndarray, pred_intensity, ref_intensity, *,
                       threshold: float = THRESHOLD_INV_A) -> dict:
    """Eqs. (1)-(4) for one diffraction pattern.

    Parameters
    ----------
    pred_q, ref_q : array_like
        ``(n, 2)`` predicted and ``(m, 2)`` ground-truth peak centres in the same reciprocal-space coordinates (1/A).
    pred_intensity : array_like or None
        Intensity of each predicted peak. ``None`` when the detector gives none (see the module notes).
    ref_intensity : array_like
        Intensity of each ground-truth peak.
    threshold : float
        Matching distance in the units of the coordinates, inclusive.

    Returns
    -------
    dict
        ``accuracy``, ``tp_int``, ``fp_int``, ``fn_int`` (``None`` when undefined or missing, reason in ``undefined``);
        the counts ``tp``, ``fp``, ``fn``; the sums ``P``, ``G``, ``T``, ``F``, ``M``; ``pred_intensity_missing``.
    """
    pred_q, ref_q = np.asarray(pred_q, np.float64).reshape(-1, 2), np.asarray(ref_q, np.float64).reshape(-1, 2)
    ref_intensity = _intensities(ref_intensity, len(ref_q), "ground truth")
    index = match_by_distance(pred_q, ref_q, threshold)
    matched = index >= 0
    missed = np.ones(len(ref_q), bool)
    missed[index[matched]] = False
    out = {"accuracy": None, "tp_int": None, "fp_int": None, "fn_int": None,
           "tp": int(matched.sum()), "fp": int((~matched).sum()), "fn": int(missed.sum()),
           "P": None, "G": float(ref_intensity.sum()), "T": None, "F": None, "M": float(ref_intensity[missed].sum()),
           "pred_intensity_missing": pred_intensity is None, "undefined": {}}
    if out["G"] > 0:
        out["fn_int"] = out["M"] / out["G"]
    else:
        out["undefined"]["fn_int"] = "G = 0: no ground-truth intensity"
    if pred_intensity is None:
        out["undefined"].update(tp_int=MISSING, fp_int=MISSING)
    else:
        pred_intensity = _intensities(pred_intensity, len(pred_q), "prediction")
        out.update(P=float(pred_intensity.sum()), T=float(pred_intensity[matched].sum()),
                   F=float(pred_intensity[~matched].sum()))
        if out["P"] > 0:
            out["tp_int"], out["fp_int"] = out["T"] / out["P"], out["F"] / out["P"]
        else:
            reason = "P = 0: no predicted intensity"
            out["undefined"].update(tp_int=reason, fp_int=reason)
    parts = [out["tp_int"], out["fp_int"], out["fn_int"]]
    if any(part is None for part in parts):
        causes = sorted({out["undefined"][k] for k in ("tp_int", "fp_int", "fn_int") if k in out["undefined"]})
        out["undefined"]["accuracy"] = "; ".join(causes)
    elif sum(parts) > 0:
        out["accuracy"] = out["tp_int"] / sum(parts)
    else:
        out["undefined"]["accuracy"] = "TP_int + FP_int + FN_int = 0"
    return out


def frame_accuracies(pred: np.ndarray, centres: dict, frames, q_row: np.ndarray, q_col: np.ndarray, *,
                     pred_intensity=None, threshold: float = THRESHOLD_INV_A) -> list[dict]:
    """:func:`intensity_accuracy` of each frame, for the study's arrays.

    ``pred`` is the structured candidate array of :func:`bragg_spotiflow.decode.decode_batch`, sorted by frame and
    already cut at the operating threshold. ``centres`` are the A7 labels (``start``, ``row``, ``col``, ``I_G``); the
    ground-truth intensity is ``I_G``. ``pred_intensity``, if given, is aligned with ``pred``.
    """
    out = []
    for frame in np.asarray(frames).tolist():
        a, b = np.searchsorted(pred["frame"], [frame, frame + 1])
        c, e = centres["start"][frame], centres["start"][frame + 1]
        result = intensity_accuracy(
            to_reciprocal(np.column_stack([pred["row"][a:b], pred["col"][a:b]]), q_row, q_col),
            to_reciprocal(np.column_stack([centres["row"][c:e], centres["col"][c:e]]), q_row, q_col),
            None if pred_intensity is None else np.asarray(pred_intensity)[a:b], centres["I_G"][c:e],
            threshold=threshold)
        out.append({"frame": int(frame), **result})
    return out
