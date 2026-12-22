"""Intensity-weighted accuracy of Munshi et al. (2022), Eqs. (1)-(4): the synthetic example and the matching rule."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bragg_spotiflow import munshi  # noqa: E402

# Two matched predictions (120, 40), one false prediction (40); references 80, 15, 5, the last one missed.
PRED = [(0.00, 0.00), (0.40, 0.00), (0.80, 0.80)]
REF = [(0.01, 0.00), (0.40, 0.02), (-0.60, 0.30)]
PRED_I, REF_I = [120.0, 40.0, 40.0], [80.0, 15.0, 5.0]


def test_synthetic_example():
    r = munshi.intensity_accuracy(PRED, REF, PRED_I, REF_I)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 1)
    assert (r["P"], r["G"], r["T"], r["F"], r["M"]) == (200.0, 100.0, 160.0, 40.0, 5.0)
    assert r["tp_int"] == pytest.approx(0.80, abs=1e-12)
    assert r["fp_int"] == pytest.approx(0.20, abs=1e-12)
    assert r["fn_int"] == pytest.approx(0.05, abs=1e-12)
    assert r["accuracy"] == pytest.approx(0.80 / 1.05, abs=1e-12)
    assert round(r["accuracy"], 6) == 0.761905
    assert r["undefined"] == {} and not r["pred_intensity_missing"]
    assert r["T"] + r["F"] == r["P"]


def test_pairs_are_taken_from_shortest_to_longest():
    # Prediction 0 is listed first but prediction 1 is closer to the only reference: the shorter pair wins.
    assert munshi.match_by_distance([(0, 0.04), (0, 0.01)], [(0, 0.0)], 0.05).tolist() == [-1, 0]
    # The globally shortest pair (pred 1, ref 0) is taken first; pred 0 then falls back to ref 1.
    assert munshi.match_by_distance([(0, 0.00), (0, 0.021)], [(0, 0.02), (0, -0.03)], 0.05).tolist() == [1, 0]
    # A reference is used once: the second prediction near it is a false positive.
    assert munshi.match_by_distance([(0, 0.01), (0, -0.02)], [(0, 0.0)], 0.05).tolist() == [0, -1]


def test_threshold_is_inclusive_and_empty_sides():
    assert munshi.match_by_distance([(0, 0.5)], [(0, 0.0)], 0.5).tolist() == [0]
    assert munshi.match_by_distance([(0, 0.5001)], [(0, 0.0)], 0.5).tolist() == [-1]
    assert munshi.match_by_distance(np.empty((0, 2)), [(0, 0.0)], 0.05).tolist() == []
    assert munshi.match_by_distance([(0, 0.0)], np.empty((0, 2)), 0.05).tolist() == [-1]


def test_threshold_uses_the_dataset_calibration():
    q = (np.arange(256) - 128) * 0.02                       # this dataset: 0.02 1/A per pixel, so 0.05 1/A = 2.5 px
    ref = munshi.to_reciprocal([(100.0, 100.0)], q, q)
    assert ref[0] == pytest.approx([-0.56, -0.56])
    near = munshi.to_reciprocal([(100.0, 102.4)], q, q)     # 2.4 px = 0.048 1/A
    far = munshi.to_reciprocal([(100.0, 102.6)], q, q)      # 2.6 px = 0.052 1/A
    assert munshi.match_by_distance(near, ref, munshi.THRESHOLD_INV_A).tolist() == [0]
    assert munshi.match_by_distance(far, ref, munshi.THRESHOLD_INV_A).tolist() == [-1]
    paper = (np.arange(256) - 128) * 0.0217                 # the paper's sampling: 0.05 1/A = 2.304 px
    assert munshi.match_by_distance(munshi.to_reciprocal([(100.0, 102.4)], paper, paper),
                                    munshi.to_reciprocal([(100.0, 100.0)], paper, paper), 0.05).tolist() == [-1]
    with pytest.raises(ValueError):
        munshi.to_reciprocal([(1.0, 1.0)], [0.0, 0.02, 0.05], q)


def test_missing_predicted_intensities_are_reported_not_replaced():
    r = munshi.intensity_accuracy(PRED, REF, None, REF_I)
    assert r["pred_intensity_missing"]
    assert r["accuracy"] is None and r["tp_int"] is None and r["fp_int"] is None
    assert r["P"] is None and r["T"] is None and r["F"] is None
    assert r["undefined"]["tp_int"] == r["undefined"]["fp_int"] == r["undefined"]["accuracy"] == munshi.MISSING
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 1)
    assert r["fn_int"] == pytest.approx(0.05, abs=1e-12)    # needs ground-truth intensities only


def test_zero_denominators_are_undefined():
    no_pred = munshi.intensity_accuracy(np.empty((0, 2)), REF, [], REF_I)                # P = 0
    assert no_pred["tp_int"] is None and no_pred["fp_int"] is None and no_pred["accuracy"] is None
    assert no_pred["fn_int"] == 1.0 and set(no_pred["undefined"]) == {"tp_int", "fp_int", "accuracy"}
    dark_pred = munshi.intensity_accuracy(PRED, REF, [0.0, 0.0, 0.0], REF_I)             # P = 0 with peaks present
    assert dark_pred["accuracy"] is None and "P = 0" in dark_pred["undefined"]["accuracy"]
    no_ref = munshi.intensity_accuracy(PRED, np.empty((0, 2)), PRED_I, [])               # G = 0
    assert no_ref["fn_int"] is None and no_ref["accuracy"] is None
    assert (no_ref["tp_int"], no_ref["fp_int"]) == (0.0, 1.0)
    assert set(no_ref["undefined"]) == {"fn_int", "accuracy"}
    both = munshi.intensity_accuracy(np.empty((0, 2)), np.empty((0, 2)), [], [])
    assert all(both[k] is None for k in ("accuracy", "tp_int", "fp_int", "fn_int"))
    assert "G = 0" in both["undefined"]["accuracy"] and "P = 0" in both["undefined"]["accuracy"]


def test_bad_intensities_are_rejected():
    with pytest.raises(ValueError):
        munshi.intensity_accuracy(PRED, REF, [1.0, 2.0], REF_I)
    with pytest.raises(ValueError):
        munshi.intensity_accuracy(PRED, REF, PRED_I, [80.0, -1.0, 5.0])
    with pytest.raises(ValueError):
        munshi.intensity_accuracy(PRED, REF, [1.0, np.nan, 2.0], REF_I)


def test_frame_accuracies_on_study_arrays():
    q = (np.arange(256) - 128) * 0.02
    pred = np.zeros(4, dtype=[("frame", np.int32), ("row", np.float32), ("col", np.float32)])
    pred["frame"], pred["row"], pred["col"] = [0, 0, 0, 2], [10, 50, 200, 30], [10, 51, 200, 30]
    centres = {"start": np.array([0, 3, 3, 4]), "row": np.array([10.5, 50, 90, 80], np.float32),
               "col": np.array([10, 50, 90, 80], np.float32), "I_G": np.array([80, 15, 5, 7], np.float32)}
    out = munshi.frame_accuracies(pred, centres, [0, 1, 2], q, q, pred_intensity=[120, 40, 40, 9])
    assert [r["frame"] for r in out] == [0, 1, 2]
    assert out[0]["accuracy"] == pytest.approx(0.80 / 1.05, abs=1e-12)
    assert out[1]["accuracy"] is None and set(out[1]["undefined"]) == {"tp_int", "fp_int", "fn_int", "accuracy"}
    assert (out[2]["tp_int"], out[2]["fp_int"], out[2]["fn_int"], out[2]["accuracy"]) == (0.0, 1.0, 1.0, 0.0)
    missing = munshi.frame_accuracies(pred, centres, [0], q, q)
    assert missing[0]["pred_intensity_missing"] and missing[0]["fn_int"] == pytest.approx(0.05, abs=1e-12)


# ---------------------------------------------------------------------------------------------------------------------
# Intensity of a predicted peak (adaptation: integrated disk in linear dataMeas)
# ---------------------------------------------------------------------------------------------------------------------


def _disks(centres, radius, height=10.0, background=1.0):
    rows, cols = np.mgrid[:256, :256]
    image = np.full((256, 256), background)
    for r, c in centres:
        image += height * (np.hypot(rows - r, cols - c) <= radius)
    return image


def test_a7_point_estimator_fails_on_extended_disks_and_the_disk_sum_does_not():
    for alpha, expected_a7 in ((1.0, "height"), (4.0, "zero")):
        radius = munshi.disk_radius_px(alpha)
        image = _disks([(100.0, 150.0)], radius)
        a7 = munshi.a7_point_intensity(image, [100.0], [150.0])[0]
        assert (a7 == pytest.approx(10.0, abs=0.05)) if expected_a7 == "height" else (a7 == 0.0)
        pixels = int((np.hypot(*np.mgrid[-12:13, -12:13]) <= radius).sum())
        disk = munshi.disk_intensity(image, [100.0], [150.0], radius, np.full((256, 256), 1.0))[0]
        assert disk == pytest.approx(10.0 * pixels)
    assert [round(munshi.disk_radius_px(a), 2) for a in (1, 2, 4)] == [2.54, 5.08, 10.16]


def test_disk_intensity_background_floor_and_edges():
    flat = np.full((256, 256), 3.0)
    assert munshi.disk_intensity(flat, [60.2], [60.7], 5.0, flat)[0] == 0.0                   # empty position
    assert munshi.disk_intensity(flat - 1.0, [60], [60], 5.0, flat)[0] == 0.0                  # floored at zero
    inside = int((np.hypot(*np.mgrid[-5:6, -5:6]) <= 5.0).sum())
    assert munshi.disk_intensity(flat, [60], [60], 5.0)[0] == pytest.approx(3.0 * inside)      # no background given
    corner = munshi.disk_intensity(flat, [0], [0], 5.0)[0]                                     # only pixels in the image
    assert corner == pytest.approx(3.0 * int((np.hypot(*np.mgrid[0:6, 0:6]) <= 5.0).sum()))
    assert munshi.disk_intensity(flat, np.empty(0), np.empty(0), 5.0).shape == (0,)


def test_radial_background_follows_symmetric_signal_and_ignores_disks():
    rows, cols = np.mgrid[:256, :256]
    symmetric = 50.0 * np.exp(-np.rint(np.hypot(rows - 128, cols - 128)) / 20.0)     # direct beam tail
    assert np.allclose(munshi.radial_background(symmetric), symmetric)
    with_disks = symmetric + _disks([(100.0, 150.0), (170.0, 90.0)], 5.0, background=0.0)
    assert np.allclose(munshi.radial_background(with_disks), symmetric)             # disks cover < 10% of a ring
    got = munshi.disk_intensity(with_disks, [100.0], [150.0], 5.0, munshi.radial_background(with_disks))[0]
    assert got == pytest.approx(10.0 * int((np.hypot(*np.mgrid[-5:6, -5:6]) <= 5.0).sum()))


# ---------------------------------------------------------------------------------------------------------------------
# Tables, summary, report section and figure on a small synthetic study
# ---------------------------------------------------------------------------------------------------------------------


def _study(tmp_path):
    import h5py
    import pandas as pd
    q = (np.arange(256) - 128) * 0.02
    radius = munshi.disk_radius_px(1.0)
    sites = [(60.0, 60.0), (60.0, 120.0), (120.0, 60.0), (190.0, 200.0)]            # four true disks per frame
    rows, start, ref_rows, ref_cols, ref_i = [], [0], [], [], []
    for g in range(4):
        relpath = f"crystal{g}/file{g}.h5"
        (tmp_path / "data" / f"crystal{g}").mkdir(parents=True)
        with h5py.File(tmp_path / "data" / relpath, "w") as f:
            f["dataMeas"] = np.stack([_disks(sites, radius, height=5.0 + d, background=0.5) for d in range(2)],
                                     axis=2).astype(np.float32)
            f["qx"], f["qy"] = q.reshape(256, 1, 1), q.reshape(1, 256, 1)
        for d in range(2):
            rows.append({"frame": len(rows), "crystal": f"crystal{g}", "group": f"group{g}", "relpath": relpath,
                         "alpha_mrad": 1.0, "depth_index": d, "thickness_A": 20 * (d + 1)})
            ref_rows += [s[0] for s in sites]; ref_cols += [s[1] for s in sites]; ref_i += [8.0, 4.0, 2.0, 1.0]
            start.append(len(ref_rows))
    centres = {"start": np.array(start), "row": np.array(ref_rows, np.float32), "col": np.array(ref_cols, np.float32),
               "I_G": np.array(ref_i, np.float32)}
    cfg = {"machine": {"data_root": tmp_path / "data", "runs": tmp_path / "runs"},
           "evaluate": {"bootstrap_draws": 50, "bootstrap_seed": 0}}
    dtype = [("frame", np.int32), ("row", np.float32), ("col", np.float32), ("score", np.float32)]

    def candidates(found, false):
        """Per frame: the first ``found`` true disks (score 2), ``false`` empty positions (score 1), one at score -5."""
        out = []
        for frame in range(len(rows)):
            out += [(frame, r + 0.4, c - 0.3, 2.0) for r, c in sites[:found]]
            out += [(frame, 220.0 - 25 * k, 40.0, 1.0) for k in range(false)] + [(frame, 30.0, 220.0, -5.0)]
        return np.array(out, dtype=dtype)
    return cfg, {"manifest": pd.DataFrame(rows), "centres": centres}, np.arange(len(rows)), candidates


def test_frame_table_values(tmp_path):
    from bragg_spotiflow import munshi_eval
    cfg, context, frames, candidates = _study(tmp_path)
    inputs = munshi_eval.frame_inputs(cfg, context["manifest"], frames)
    table = munshi_eval.frame_table(inputs, context["manifest"], context["centres"], candidates(3, 1), frames, 0.0)
    assert len(table) == 8 and (table[["tp", "fp", "fn"]].to_numpy() == [3, 1, 1]).all()
    assert np.allclose(table["tp_int"], 1.0) and np.allclose(table["fp_int"], 0.0)     # false position holds nothing
    assert np.allclose(table["fn_int"], 1.0 / 15.0)                                   # missed reference of I_G 1
    assert np.allclose(table["accuracy"], 1.0 / (1.0 + 1.0 / 15.0))
    assert np.allclose(table["T"] + table["F"], table["P"]) and (table["undefined"] == "").all()
    low = munshi_eval.frame_table(inputs, context["manifest"], context["centres"], candidates(3, 1), frames, -10.0)
    assert (low["fp"] == 2).all()                                                     # the threshold is applied
    none = munshi_eval.frame_table(inputs, context["manifest"], context["centres"], candidates(3, 1), frames, np.inf)
    assert none["accuracy"].isna().all() and none["fn_int"].eq(1.0).all()            # no predictions: P = 0
    assert none["undefined"].str.contains("P = 0").all()
    s = munshi_eval.summarize(none)
    assert s["accuracy"] is None and s["accuracy_defined"] == 0 and s["fn_int"] == 1.0 and s["patterns"] == 8


def test_summary_section_and_figure(tmp_path):
    from bragg_spotiflow import munshi_eval
    cfg, context, frames, candidates = _study(tmp_path)
    fits = ["C1_s0", "C1_s1", "D1_s0", "D1_s1"]
    preds = {"C1_s0": candidates(2, 1), "C1_s1": candidates(2, 2), "D1_s0": candidates(4, 0),
             "D1_s1": candidates(3, 0)}
    thresholds = {name: {"f1": 0.0, "fp_cap": float("inf") if name == "C1_s1" else 1.5} for name in fits}
    out = munshi_eval.analyse_set(cfg, context, "val", frames, thresholds, fits, preds.__getitem__)
    assert out["fits"]["D1_s0"]["f1"]["accuracy"] == pytest.approx(1.0)
    assert out["fits"]["C1_s0"]["f1"]["fn_int"] == pytest.approx(3.0 / 15.0)
    assert out["fits"]["C1_s1"]["fp_cap"]["accuracy"] is None                        # empty prediction: undefined
    d1 = out["configurations"]["D1"]["f1"]["accuracy"]
    assert d1["point"] == pytest.approx((1.0 + 1.0 / (1.0 + 1.0 / 15.0)) / 2) and d1["lo"] <= d1["point"] <= d1["hi"]
    assert "accuracy@1" in out["configurations"]["D1"]["f1"]
    diff = out["contrasts"]["initialization"]["D1-C1"]["f1"]["accuracy"]
    assert diff["point"] == pytest.approx(d1["point"] - out["configurations"]["C1"]["f1"]["accuracy"]["point"])
    assert (tmp_path / "runs" / "results" / "munshi" / "D1_s1__val__fp_cap.parquet").exists()
    summary = {"definition": munshi_eval.DEFINITION, "sets": {"val": out}}
    text = "\n".join(munshi_eval.section(summary, 13, "figures/munshi.png", {"D1": "fluo_live, Spotiflow"}))
    assert text.startswith("## 13. Intensity-weighted accuracy (adaptation of Munshi et al. 2022)")
    assert "Set: **val**" in text and "| D1 | fluo_live, Spotiflow |" in text and "D1-C1" in text
    assert "adaptation" in text and "radial background" in text and "I_G" in text
    assert munshi_eval.figure(summary, tmp_path / "munshi.png") and (tmp_path / "munshi.png").stat().st_size > 10000
    assert munshi_eval.section({"definition": munshi_eval.DEFINITION, "sets": {}}, 13, None)[2].startswith("_No frame")
