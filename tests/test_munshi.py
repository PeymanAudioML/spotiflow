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
