"""Stage ``audit``: check every h5 file of the dataset root and write the frame manifest (plan, section 3, items 1-2).

Per file (one crystal at one convergence angle, 25 thicknesses) the audit checks the datasets, shapes, dtypes, finite
and nonnegative values, the reciprocal grid (zero at pixel 128, 0.02 1/A per pixel), the thickness list, the probe
(centre, radius, nominal angle) and intensity conservation, and records what the split and the log-window check need:
content hashes of ``dataPots`` and ``dataMeas``, the radial ``dataPots`` profile at the thickest slice (the structure
fingerprint), intensity statistics, and pairing evidence between ``dataMeas`` and ``dataPots``.

Outputs (``<runs>/audit/``): ``files.parquet`` (one row per file), ``fingerprints.npy`` (files x 128 radial profile),
``manifest.parquet`` (one row per frame, fixed order), ``audit.json`` (summary and checks), ``pairs.png``.
"""

import hashlib
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from . import core

DQ = 0.02
WAVELENGTH_A = 12398.4193 / np.sqrt(300000.0 * (300000.0 + 2 * 510998.95))   # 300 kV, as in a7.py
EXPECTED_Q = (np.arange(256) - 128) * DQ
KEYS = {"dataMeas": ((256, 256, 25), "float32"), "dataPots": ((256, 256, 25), "float32"),
        "dataProbe": ((256, 256), "float32"), "qx": ((256, 1, 1), "float64"), "qy": ((1, 256, 1), "float64"),
        "thicknesses": ((25,), "int64")}
_YY, _XX = np.mgrid[:256, :256]
_RADIUS = np.hypot(_YY - 128, _XX - 128)
_RBIN = np.minimum(np.rint(_RADIUS).astype(np.int64), 128)


def nominal_angle(probe: np.ndarray, angles=(1.0, 2.0, 4.0)) -> tuple[float, float]:
    """Nominal semiangle (closest in log radius) and the probe radius in px from the area above half maximum.

    Same rule as the earlier label script (``dino_feature_clustering/scripts/01_labels.py``).
    """
    radius = float(np.sqrt((probe > probe.max() / 2).sum() / np.pi))
    nominal = np.array([a * 1e-3 / WAVELENGTH_A / DQ for a in angles])
    return float(angles[int(np.argmin(np.abs(np.log(nominal / radius))))]), radius


def radial_profile(plane: np.ndarray) -> np.ndarray:
    """Mean of ``plane`` over integer-radius rings 0..127 around pixel (128, 128), float64."""
    sums = np.bincount(_RBIN.ravel(), weights=plane.ravel().astype(np.float64), minlength=129)
    counts = np.bincount(_RBIN.ravel(), minlength=129)
    return (sums / counts)[:128]


def log_window(intensity: np.ndarray, offset: float, ceiling: float) -> np.ndarray:
    """The project's fixed window ``clip(log1p(I / o) / log1p(L / o), 0, 1)`` as float32."""
    return np.clip(np.log1p(intensity.astype(np.float64) / offset) / np.log1p(ceiling / offset), 0.0, 1.0
                   ).astype(np.float32)


def _pair_evidence(meas: np.ndarray, pots: np.ndarray, probe_radius: float) -> dict:
    """Position evidence that ``dataMeas`` and ``dataPots`` of one frame are paired and aligned.

    The (up to) 25 strongest local maxima of the blurred ``dataPots`` plane between ``3 r + 4`` and 100 px from the
    centre are taken as expected disk centres (``r`` = probe radius). Around each, the background-subtracted
    ``dataMeas`` signal in a window of half-width ``ceil(r) + 1`` gives (a) the offset of the signal centroid from the
    ``dataPots`` peak, and (b) the signal there. The same signal is measured at the mirrored positions
    (transpose, row flip, column flip about pixel 128). A correctly paired frame has offsets near zero and the largest
    signal at the stored positions (ties for patterns with that symmetry).
    """
    from scipy.ndimage import gaussian_filter, maximum_filter
    blur = gaussian_filter(pots.astype(np.float64), 0.5)
    sites = (maximum_filter(blur, 7) == blur) & (_RADIUS > 3 * probe_radius + 4) & (_RADIUS < 100) & (blur > 0)
    index = np.argwhere(sites)
    index = index[np.argsort(-blur[sites], kind="stable")[:25]]
    w = int(np.ceil(probe_radius)) + 1
    gy, gx = np.mgrid[-w:w + 1, -w:w + 1]
    m = meas.astype(np.float64)

    def signal(i, j):
        window = m[i - w:i + w + 1, j - w:j + w + 1] - np.median(m[i - w - 3:i + w + 4, j - w - 3:j + w + 4])
        return np.clip(window, 0, None)
    total = {"identity": 0.0, "transpose": 0.0, "flipud": 0.0, "fliplr": 0.0}
    d_row, d_col = [], []
    for i, j in index:
        patch = blur[i - 1:i + 2, j - 1:j + 2]
        pi = i + (patch * np.array([[-1.0], [0.0], [1.0]])).sum() / patch.sum()
        pj = j + (patch * np.array([[-1.0, 0.0, 1.0]])).sum() / patch.sum()
        s = signal(i, j)
        if s.sum() > 0:
            d_row.append(i + (s * gy).sum() / s.sum() - pi)
            d_col.append(j + (s * gx).sum() / s.sum() - pj)
        total["identity"] += s.sum()
        total["transpose"] += signal(j, i).sum()
        total["flipud"] += signal(256 - i, j).sum()
        total["fliplr"] += signal(i, 256 - j).sum()
    return {"pair_peaks": len(index), "pair_offset_row": float(np.mean(d_row)) if d_row else np.nan,
            "pair_offset_col": float(np.mean(d_col)) if d_col else np.nan,
            **{f"pair_signal_{k}": float(v) for k, v in total.items()}}


def audit_file(args) -> dict:
    """All checks and statistics of one file. Never raises: an unreadable file is reported in ``problems``."""
    root, rel, cfg_data = args
    out = {"relpath": rel, "crystal": rel.split("/")[0], "file_uuid": rel.split("/")[1].replace("_training.h5", ""),
           "problems": []}
    try:
        with h5py.File(Path(root) / rel, "r") as h:
            for key, (shape, dtype) in KEYS.items():
                if key not in h:
                    out["problems"].append(f"missing {key}")
                elif h[key].shape != shape or str(h[key].dtype) != dtype:
                    out["problems"].append(f"{key} is {h[key].shape} {h[key].dtype}, expected {shape} {dtype}")
            if out["problems"]:
                return out
            meas, pots, probe = h["dataMeas"][...], h["dataPots"][...], h["dataProbe"][...]
            qx, qy, thick = h["qx"][...].ravel(), h["qy"][...].ravel(), h["thicknesses"][...]
    except Exception as error:   # noqa: BLE001
        out["problems"].append(f"unreadable: {error!r}"[:200])
        return out
    for name, array in (("dataMeas", meas), ("dataPots", pots), ("dataProbe", probe)):
        if not np.isfinite(array).all():
            out["problems"].append(f"{name} has nonfinite values")
        elif (array < 0).any():
            out["problems"].append(f"{name} has negative values")
    for name, q in (("qx", qx), ("qy", qy)):
        if not np.allclose(q, EXPECTED_Q, rtol=0, atol=1e-9):
            out["problems"].append(f"{name} is not (i - 128) * 0.02")
    t = cfg_data["thicknesses_A"]
    if not np.array_equal(thick, np.arange(t["start"], t["stop"] + 1, t["step"])):
        out["problems"].append("unexpected thickness list")
    if out["problems"]:
        return out
    alpha, radius = nominal_angle(probe, tuple(cfg_data["angles_mrad"]))
    probe_sum = float(probe.sum(dtype=np.float64))
    com = (float((probe * _YY).sum() / probe_sum), float((probe * _XX).sum() / probe_sum))
    nominal_px = alpha * 1e-3 / WAVELENGTH_A / DQ
    meas_sum = meas.sum(axis=(0, 1), dtype=np.float64) / probe_sum
    pots_max = pots.max(axis=(0, 1)).astype(np.float64)
    nonzero = np.flatnonzero(pots_max > 0)
    pots_peak = [tuple(int(v) for v in np.unravel_index(pots[:, :, k].argmax(), (256, 256))) for k in nonzero]
    pair_depth = int(nonzero[min(1, len(nonzero) - 1)]) if len(nonzero) else 0
    w = cfg_data["log_window"]
    out |= {
        "alpha_mrad": alpha, "probe_radius_px": radius, "probe_radius_ratio": radius / nominal_px,
        "probe_sum": probe_sum, "probe_max": float(probe.max()), "probe_com_row": com[0], "probe_com_col": com[1],
        "meas_sum_ratio_first": float(meas_sum[0]), "meas_sum_ratio_last": float(meas_sum[-1]),
        "meas_sum_ratio_max": float(meas_sum.max()), "meas_max": float(meas.max()),
        "meas_frac_above_ceiling": float((meas > w["ceiling"]).mean()),
        "meas_frac_below_offset": float((meas < w["offset"]).mean()),
        "meas_p50": float(np.quantile(meas, 0.5)), "meas_p999": float(np.quantile(meas, 0.999)),
        "pots_max_first": float(pots_max[0]), "pots_max_last": float(pots_max[-1]),
        "pots_min": float(pots.min()), "pots_peak_at_centre": all(p == (128, 128) for p in pots_peak),
        "pots_empty_depths": [int(k) for k in np.flatnonzero(pots_max == 0)],
        "pots_max_increasing": bool(np.all(np.diff(pots_max[nonzero]) > 0)),
        "meas_unscattered_decreasing": bool(meas[128, 128, -1] < meas[128, 128, 0]),
        "pair_depth": pair_depth,
        "pots_sha256": hashlib.sha256(np.ascontiguousarray(pots).tobytes()).hexdigest(),
        "meas_sha256": hashlib.sha256(np.ascontiguousarray(meas).tobytes()).hexdigest(),
        "fingerprint": radial_profile(pots[:, :, -1]),
    }
    out |= _pair_evidence(meas[:, :, pair_depth], pots[:, :, pair_depth], radius)
    if abs(com[0] - 128) > 0.01 or abs(com[1] - 128) > 0.01:
        out["problems"].append("probe is not centred on pixel (128, 128)")
    if not 0.85 < radius / nominal_px < 1.15:
        out["problems"].append("probe radius does not match 1, 2 or 4 mrad at 300 kV and 0.02 1/A per pixel")
    if meas_sum.max() > 1.001:
        out["problems"].append("dataMeas sum exceeds the probe sum")
    return out


def run(cfg: dict, status=None, force: bool = False) -> None:
    """Run the audit unless its marker is valid. A failed check stops the run for Peyman (run prompt, section 5)."""
    m = cfg["machine"]
    inputs = {"checksum_list": core.sha256_file(m["provenance"] / "unrotated_h5_all.sha256")}
    if not force and core.marker_valid(cfg, "audit", inputs=inputs, settings=cfg["data"]):
        core.log("audit: marker valid, skipped")
        return
    summary = _run(cfg)
    if not summary["passed"]:
        failed = [name for name, check in summary["checks"].items() if not check["ok"]]
        raise core.StopAndAsk(f"Data audit failed checks {failed}; see {m['runs'] / 'audit' / 'audit.json'}.")
    out_dir = m["runs"] / "audit"
    core.write_marker(cfg, "audit", inputs=inputs, settings=cfg["data"],
                      outputs=[out_dir / n for n in ("files.parquet", "manifest.parquet", "fingerprints.npy",
                                                     "audit.json")],
                      extra={"summary": {k: summary[k] for k in ("files", "crystals", "frames", "eligible_frames",
                                                                   "passed")}})


def _run(cfg: dict) -> dict:
    m, d = cfg["machine"], cfg["data"]
    out_dir = m["runs"] / "audit"
    checksum_file = m["provenance"] / "unrotated_h5_all.sha256"
    sha = dict(line.split()[::-1] for line in checksum_file.read_text().splitlines())
    rels = sorted(str(p.relative_to(m["data_root"])) for p in m["data_root"].glob("*/*_training.h5"))
    core.log(f"audit: {len(rels)} files under {m['data_root']}")
    with Pool(m["cpu_procs"]) as pool:
        rows = pool.map(audit_file, [(str(m["data_root"]), rel, d) for rel in rels], chunksize=8)
    files = pd.DataFrame([{k: v for k, v in r.items() if k != "fingerprint"} for r in rows])
    files["file_sha256"] = [sha.get(rel) for rel in files["relpath"]]
    files["problems"] = files["problems"].map("; ".join)
    files["usable"] = files["problems"] == ""

    checks = {}
    checks["file_count"] = {"ok": len(files) == d["n_files"], "value": len(files), "expected": d["n_files"]}
    checks["all_in_checksum_list"] = {"ok": bool(files["file_sha256"].notna().all()) and len(sha) == len(files),
                                      "value": int(files["file_sha256"].notna().sum())}
    checks["all_usable"] = {"ok": bool(files["usable"].all()), "value": int(files["usable"].sum()),
                            "problems": files.loc[~files["usable"], ["relpath", "problems"]].to_dict("records")}
    good = files[files["usable"]].copy()
    per_crystal = good.groupby("crystal")["alpha_mrad"].apply(lambda s: sorted(s.tolist()))
    bad_crystals = per_crystal[per_crystal.map(lambda a: a != sorted(d["angles_mrad"]))]
    checks["crystal_count"] = {"ok": good["crystal"].nunique() == d["n_crystals"],
                               "value": int(good["crystal"].nunique()), "expected": d["n_crystals"]}
    checks["one_file_per_angle"] = {"ok": len(bad_crystals) == 0, "value": int(len(per_crystal) - len(bad_crystals)),
                                    "exceptions": {k: v for k, v in bad_crystals.items()}}
    checks["unique_file_uuid"] = {"ok": bool(good["file_uuid"].is_unique)}
    dup_meas = good[good.duplicated("meas_sha256", keep=False)]
    checks["no_duplicate_dataMeas"] = {"ok": len(dup_meas) == 0, "value": int(len(dup_meas)),
                                       "files": dup_meas["relpath"].tolist()[:50]}
    dup_pots = good[good.duplicated("pots_sha256", keep=False)]
    # Identical dataPots across crystals are handled by the split (merged into one group), so this is a count only.
    checks["duplicate_dataPots_files"] = {"ok": True, "value": int(len(dup_pots)),
                                          "crystals": sorted(dup_pots["crystal"].unique().tolist())[:50]}
    checks["pots_peak_at_centre"] = {"ok": bool(good["pots_peak_at_centre"].all()),
                                     "value": int(good["pots_peak_at_centre"].sum())}
    checks["no_clipping_at_ceiling"] = {"ok": bool((good["meas_frac_above_ceiling"] == 0).all()),
                                        "max_fraction": float(good["meas_frac_above_ceiling"].max()),
                                        "meas_max": float(good["meas_max"].max())}
    checks["thickness_order"] = {"ok": bool(good["pots_max_increasing"].all()),
                                 "files_with_increasing_dataPots_peak": int(good["pots_max_increasing"].sum()),
                                 "files_with_decreasing_unscattered_pixel": int(
                                     good["meas_unscattered_decreasing"].sum()),
                                 "note": "the central dataPots peak grows with the depth index in every file"}
    # Pairing and alignment from peak positions (see _pair_evidence).
    one = good[good["alpha_mrad"] == 1.0]
    offsets = {str(a): {"row_median": float(g["pair_offset_row"].median()), "col_median": float(
        g["pair_offset_col"].median()), "row_iqr": float(g["pair_offset_row"].quantile(0.75) - g[
            "pair_offset_row"].quantile(0.25)), "col_iqr": float(g["pair_offset_col"].quantile(0.75) - g[
                "pair_offset_col"].quantile(0.25))} for a, g in good.groupby("alpha_mrad")}
    checks["alignment_no_shift"] = {
        "ok": bool(abs(one["pair_offset_row"].median()) <= 0.1 and abs(one["pair_offset_col"].median()) <= 0.1),
        "offset_px_by_angle": offsets,
        "note": "centroid of the dataMeas disk signal minus the dataPots peak position; judged at 1 mrad, where "
                "disks are smallest; tolerance 0.1 px on the median over files"}
    mirrored = good[["pair_signal_transpose", "pair_signal_flipud", "pair_signal_fliplr"]].max(axis=1)
    ratio = good["pair_signal_identity"] / mirrored
    checks["pairing_orientation"] = {
        "ok": bool((ratio[good["alpha_mrad"] == 1.0] >= 0.8).mean() >= 0.99),
        "share_identity_at_least_0.8_of_best_mirror": {str(a): float((ratio[good["alpha_mrad"] == a] >= 0.8).mean())
                                                       for a in d["angles_mrad"]},
        "share_identity_above_1.25_of_best_mirror": {str(a): float((ratio[good["alpha_mrad"] == a] > 1.25).mean())
                                                     for a in d["angles_mrad"]},
        "ratio_quantiles_1mrad": {q: float(ratio[good["alpha_mrad"] == 1.0].quantile(float(q)))
                                  for q in ("0.01", "0.05", "0.5", "0.95")},
        "note": "dataMeas signal at dataPots peak positions divided by the largest signal at mirrored positions "
                "(transpose, row flip, column flip); judged at 1 mrad; a ratio near 1 means the pattern has that "
                "symmetry, well above 1 means only the stored orientation fits"}

    # Frame manifest: files sorted by crystal then angle; frame index = 25 * file index + depth index.
    good = good.sort_values(["crystal", "alpha_mrad"]).reset_index(drop=True)
    good["file_index"] = np.arange(len(good))
    thick = np.arange(d["thicknesses_A"]["start"], d["thicknesses_A"]["stop"] + 1, d["thicknesses_A"]["step"])
    n = d["n_depths"]
    manifest = pd.DataFrame({
        "frame": np.arange(len(good) * n),
        "file_index": np.repeat(good["file_index"].to_numpy(), n),
        "crystal": np.repeat(good["crystal"].to_numpy(), n),
        "file_uuid": np.repeat(good["file_uuid"].to_numpy(), n),
        "relpath": np.repeat(good["relpath"].to_numpy(), n),
        "alpha_mrad": np.repeat(good["alpha_mrad"].to_numpy(), n),
        "depth_index": np.tile(np.arange(n), len(good)),
        "thickness_A": np.tile(thick, len(good)),
        "probe_radius_px": np.repeat(good["probe_radius_px"].to_numpy(), n),
        "probe_sum": np.repeat(good["probe_sum"].to_numpy(), n),
        "file_sha256": np.repeat(good["file_sha256"].to_numpy(), n),
    })
    # A frame whose dataPots plane is empty has no reference: it is excluded, with the reason recorded.
    empty = {(i, k) for i, depths in zip(good["file_index"], good["pots_empty_depths"]) for k in depths}
    manifest["eligible"] = [(i, k) not in empty for i, k in zip(manifest["file_index"], manifest["depth_index"])]
    manifest["exclusion"] = np.where(manifest["eligible"], "", "dataPots plane is all zero (no reference)")
    excluded = manifest.loc[~manifest["eligible"], ["frame", "crystal", "alpha_mrad", "thickness_A", "exclusion"]]
    checks["frame_count"] = {"ok": len(manifest) == d["n_files"] * n, "value": len(manifest),
                             "eligible": int(manifest["eligible"].sum())}
    checks["exclusions_recorded"] = {"ok": True, "value": int(len(excluded)), "frames": excluded.to_dict("records")}
    fingerprints = np.stack([r["fingerprint"] for r in sorted(
        (r for r in rows if "fingerprint" in r), key=lambda r: (r["crystal"], r["alpha_mrad"]))])

    by_angle = good.groupby("alpha_mrad").agg(files=("relpath", "size"), probe_radius_px=("probe_radius_px", "median"),
                                              radius_ratio=("probe_radius_ratio", "median"),
                                              meas_max=("meas_max", "max"), meas_p999=("meas_p999", "median"),
                                              frac_below_offset=("meas_frac_below_offset", "median"))
    summary = {"checks": checks, "passed": all(c["ok"] for c in checks.values()),
               "files": len(files), "crystals": int(good["crystal"].nunique()), "frames": len(manifest),
               "eligible_frames": int(manifest["eligible"].sum()), "excluded_frames": excluded.to_dict("records"),
               "by_angle": {str(k): v for k, v in by_angle.to_dict("index").items()},
               "intensity": {"meas_max_overall": float(good["meas_max"].max()),
                             "meas_sum_ratio_first_median": float(good["meas_sum_ratio_first"].median()),
                             "meas_sum_ratio_last_median": float(good["meas_sum_ratio_last"].median()),
                             "window": d["log_window"],
                             "note": "the window check on training groups is part of the split stage"},
               "geometry": {"dq_per_A": DQ, "energy_kV": 300.0, "wavelength_A": WAVELENGTH_A,
                            "note": "energy is not stored in the files; the probe radii match 1, 2 and 4 mrad at "
                                    "300 kV and 0.02 1/A per pixel (radius_ratio per angle above)"}}

    out_dir.mkdir(parents=True, exist_ok=True)
    with core.atomic_path(out_dir / "files.parquet") as tmp:
        good.to_parquet(tmp, index=False)
    with core.atomic_path(out_dir / "manifest.parquet") as tmp:
        manifest.to_parquet(tmp, index=False)
    with core.atomic_path(out_dir / "fingerprints.npy") as tmp:
        with open(tmp, "wb") as handle:
            np.save(handle, fingerprints)
    core.write_json(out_dir / "audit.json", summary)
    _pairs_figure(cfg, good, out_dir / "pairs.png")
    core.log(f"audit: passed={summary['passed']}, files {len(files)}, crystals {summary['crystals']}, "
             f"frames {len(manifest)}, eligible {summary['eligible_frames']}")
    for name, check in checks.items():
        if not check["ok"]:
            core.log(f"audit: CHECK FAILED {name}: {check}")
    return summary


def _pairs_figure(cfg: dict, files: pd.DataFrame, path: Path) -> None:
    """Six deterministic frames: windowed dataMeas beside log dataPots, for a visual check of the pairing."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w = cfg["data"]["log_window"]
    picks = [(int(i), t) for i, t in zip(np.linspace(0, len(files) - 1, 6).round(), (0, 12, 24, 0, 12, 24))]
    fig, axes = plt.subplots(2, 6, figsize=(18, 6.4))
    for k, (i, t) in enumerate(picks):
        row = files.iloc[i]
        with h5py.File(cfg["machine"]["data_root"] / row["relpath"], "r") as h:
            meas, pots = h["dataMeas"][:, :, t], h["dataPots"][:, :, t]
        axes[0, k].imshow(log_window(meas, w["offset"], w["ceiling"]), cmap="gray", vmin=0, vmax=1)
        axes[0, k].set_title(f"{row['crystal'][:8]}  {row['alpha_mrad']:g} mrad  {20 * (t + 1)} A", fontsize=9)
        axes[1, k].imshow(np.log1p(pots), cmap="magma")
        for ax in axes[:, k]:
            ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_ylabel("dataMeas (log window)"); axes[1, 0].set_ylabel("dataPots (log1p)")
    fig.tight_layout()
    with core.atomic_path(path) as tmp:
        fig.savefig(tmp, dpi=110, format="png")
    plt.close(fig)
