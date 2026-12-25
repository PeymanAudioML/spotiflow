"""Checks of the A8 path: three-class scoring, loss mask, masked loss normalization (CPU only)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bragg_spotiflow import a8, decode, metrics  # noqa: E402
from bragg_spotiflow import model as M  # noqa: E402

GENERATOR = Path("/mnt/data/spotiflow_runs/labels_a8_v1/generator")
FIXTURES = GENERATOR / "scoring_fixtures_study.json"         # the 12 cases of the label study (v2, section 7), copied unchanged
needs_reference = pytest.mark.skipif(not FIXTURES.exists(), reason="the label study's reference files are not on this machine")
DTYPE = [("frame", np.int32), ("anchor_row", np.int16), ("anchor_col", np.int16), ("row", np.float32), ("col", np.float32), ("score", np.float32), ("refined", np.bool_)]


def one_frame(pred, peaks, unresolved, **kwargs):
    pred = np.asarray(pred, np.float64).reshape(-1, 2)
    peaks = np.asarray(peaks, np.float64).reshape(-1, 2)
    unresolved = np.asarray(unresolved, np.float64).reshape(-1, 2)
    p = np.zeros(len(pred), DTYPE)
    p["row"], p["col"], p["score"] = pred[:, 0], pred[:, 1], -np.arange(len(pred))            # ranking order = input order
    centres = {"start": np.array([0, len(peaks)]), "row": peaks[:, 0], "col": peaks[:, 1], "I_G": np.ones(len(peaks))}
    sites = {"start": np.array([0, len(unresolved)]), "row": unresolved[:, 0], "col": unresolved[:, 1]}
    return metrics.score(p, np.array([0]), np.array([0]), 1, centres, radius=2.0, unresolved=sites, ignore_radius=2.0, **kwargs)


def status_of(s):
    """Per candidate: 1 true positive, 2 ignored, 0 false positive (needs count_ignored_as_false=True)."""
    return np.where(s.pred_ref >= 0, 1, np.where(s.ignored, 2, 0))


@needs_reference
def test_the_twelve_fixtures_of_the_label_study():
    cases = json.loads(FIXTURES.read_text())["cases"]
    assert len(cases) == 12
    names = {1: "true positive", 2: "ignored", 0: "false positive"}
    for case in cases:
        s = one_frame(case["pred"], case["peaks"], case["unresolved"], count_ignored_as_false=True)
        status = status_of(s)
        assert [names[int(k)] for k in status] == case["expected"], case["case"]
        c = case["counts"]
        assert int((status == 1).sum()) == c["true_positives"] and int((status == 0).sum()) == c["false_positives"], case["case"]
        assert int((status == 2).sum()) == c["ignored_detections"] and int(s.duplicate.sum()) == c["duplicate_false_positives"], case["case"]
        assert len(case["peaks"]) - int((status == 1).sum()) == c["false_negatives"], case["case"]
        # default mode: the ignored candidates leave the ranked list, everything else is unchanged
        t = one_frame(case["pred"], case["peaks"], case["unresolved"])
        assert len(t.pred) == len(case["pred"]) - c["ignored_detections"] and len(t.ignored) == c["ignored_detections"]
        assert int((t.pred_ref >= 0).sum()) == c["true_positives"] and int(t.duplicate.sum()) == c["duplicate_false_positives"]
        assert int(t.ignored_per_frame[0]) == c["ignored_detections"]
        matched = t.ref_pred >= 0
        assert np.array_equal(t.pred_ref[t.ref_pred[matched]], np.flatnonzero(matched))          # indices stay consistent after the removal


@needs_reference
def test_equals_the_reference_scorer_on_random_frames():
    sys.path.insert(0, str(GENERATOR / "code"))
    import scoring_a8
    rng = np.random.default_rng(0)
    for trial in range(300):
        step = (None, 0.5, 1.0)[trial % 3]                                # continuous, and coarse grids that give exact ties and boundary distances

        def points(n):
            x = rng.uniform(0, 30, (n, 2))
            return x if step is None else np.round(x / step) * step
        pred, peaks, sites = points(rng.integers(0, 60)), points(rng.integers(0, 25)), points(rng.integers(0, 15))
        ref = scoring_a8.score_frame(pred, peaks, sites, 2.0, 2.0)
        s = one_frame(pred, peaks, sites, count_ignored_as_false=True)
        assert np.array_equal(status_of(s), ref["status"]), trial
        assert np.array_equal(s.pred_ref, ref["peak"]), trial
        assert np.array_equal(s.duplicate, ref["duplicate"]), trial


def test_without_unresolved_sites_the_scoring_is_the_two_class_scoring():
    rng = np.random.default_rng(1)
    pred, peaks = rng.uniform(0, 30, (50, 2)), rng.uniform(0, 30, (20, 2))
    p = np.zeros(len(pred), DTYPE)
    p["row"], p["col"], p["score"] = pred[:, 0], pred[:, 1], -np.arange(len(pred))
    centres = {"start": np.array([0, len(peaks)]), "row": peaks[:, 0], "col": peaks[:, 1], "I_G": np.ones(len(peaks))}
    old = metrics.score(p, np.array([0]), np.array([0]), 1, centres, radius=2.0)
    new = one_frame(pred, peaks, np.zeros((0, 2)))
    assert old.duplicate is None and old.ignored is None
    assert np.array_equal(old.pred_ref, new.pred_ref) and np.array_equal(old.ref_pred, new.ref_pred) and len(new.ignored) == 0
    assert metrics.point_scores(old)["irap"] == metrics.point_scores(new)["irap"]


def brute_mask(peaks, sites, radius=2.0, size=40):
    yy, xx = np.mgrid[:size, :size]
    grid = np.column_stack([yy.ravel(), xx.ravel()]).astype(np.float64)

    def nearest(points):
        if len(points) == 0:
            return np.full(len(grid), np.inf)
        return np.sqrt(((grid[:, None, :] - np.asarray(points, np.float64)[None]) ** 2).sum(-1)).min(1)
    du, dp = nearest(sites), nearest(peaks)
    return ((du <= radius) & (du < dp)).reshape(size, size)


def test_loss_mask_rule():
    # one unresolved site alone: the 13 pixels within 2 px, boundary included
    m = a8.ignore_mask(np.zeros((0, 2)), [[10.0, 10.0]], size=40)
    assert m.sum() == 13 and m[10, 12] and m[12, 10] and not m[12, 12] and not m[10, 13]
    # a peak at the same distance wins the tie; a peak farther away does not
    m = a8.ignore_mask([[10.0, 14.0]], [[10.0, 10.0]], size=40)
    assert not m[10, 12] and m[10, 11] and m[10, 10]
    # no unresolved site, no mask; unresolved site on top of a peak: nothing is masked
    assert a8.ignore_mask([[5.0, 5.0]], np.zeros((0, 2)), size=40).sum() == 0
    assert a8.ignore_mask([[10.0, 10.0]], [[10.0, 10.0]], size=40).sum() == 0
    rng = np.random.default_rng(2)
    for trial in range(200):
        quant = (None, 0.5)[trial % 2]
        peaks, sites = rng.uniform(1, 38, (rng.integers(0, 30), 2)), rng.uniform(1, 38, (rng.integers(0, 20), 2))
        if quant:
            peaks, sites = np.round(peaks / quant) * quant, np.round(sites / quant) * quant
        assert np.array_equal(a8.ignore_mask(peaks, sites, size=40), brute_mask(peaks, sites)), trial


def test_masked_loss_normalization_at_every_level():
    g = torch.Generator().manual_seed(0)
    b, size = 3, 64
    out = {"heatmaps": [torch.randn(b, 1, size >> lv, size >> lv, generator=g) for lv in range(5)],
           "flow": torch.nn.functional.normalize(torch.randn(b, 3, size, size, generator=g), dim=1)}
    batch = {"heatmaps": [torch.rand(b, 1, size >> lv, size >> lv, generator=g) for lv in range(4)],
             "flow": torch.nn.functional.normalize(torch.randn(b, 3, size, size, generator=g), dim=1)}
    valid = torch.rand(b, 1, size, size, generator=g) < 0.02                 # heavily masked: 2% of the pixels supervised
    valid[1] = False                                                          # one image without any supervised pixel
    batch["valid"] = valid
    terms = M.spotiflow_loss(out, batch, pos_weight=10.0, positive_threshold=0.01)
    assert all(torch.isfinite(v) for v in terms.values())
    weight = 1.0 + 10.0 * torch.max(batch["heatmaps"][0] >= 0.01, out["heatmaps"][0] >= 0.01).float()
    for lv in range(4):
        v = torch.nn.functional.max_pool2d(valid.float(), 2**lv).bool() if lv else valid
        bce = torch.nn.functional.binary_cross_entropy_with_logits(out["heatmaps"][lv], batch["heatmaps"][lv], reduction="none") / 4**lv
        expected = ((bce * weight if lv == 0 else bce)[v]).mean()
        assert torch.allclose(terms[f"heatmap_lv{lv}"], expected, rtol=1e-5), lv
    err = (out["flow"] - batch["flow"]).abs() * weight
    assert torch.allclose(terms["flow"], err[valid.expand_as(err)].mean(), rtol=1e-5)
    assert torch.allclose(terms["loss"], sum(terms[f"heatmap_lv{lv}"] for lv in range(4)) + terms["flow"], rtol=1e-6)
    # nothing supervised at all: every term is exactly zero, not NaN
    batch["valid"] = torch.zeros_like(valid)
    empty = M.spotiflow_loss(out, batch, pos_weight=10.0, positive_threshold=0.01)
    assert all(float(v) == 0.0 for v in empty.values())
    # a masked pixel has no influence on the loss or its gradient
    batch["valid"] = valid
    changed = {"heatmaps": [h.clone() for h in out["heatmaps"]], "flow": out["flow"].clone()}
    changed["heatmaps"][0][~valid] += 5.0 * (batch["heatmaps"][0][~valid] >= 0.01)       # keep the weight map as it is
    assert torch.allclose(M.spotiflow_loss(changed, batch, pos_weight=10.0, positive_threshold=0.01)["heatmap_lv0"], terms["heatmap_lv0"])


def test_decoder_suppression_boundary():
    """A kept candidate removes candidates STRICTLY closer than the radius: at exactly 2 px both survive with radius 2,
    and the weaker one is removed with radius 3."""
    logits = torch.full((1, 16, 16), -10.0)
    logits[0, 8, 6], logits[0, 8, 8] = 3.0, 2.0                               # 2.0 px apart
    logits[0, 3, 3], logits[0, 4, 4] = 3.0, 2.0                               # 1.41 px apart
    flow = torch.zeros(1, 3, 16, 16)
    flow[:, 0] = 1.0
    geometry = torch.ones(1, 16, 16, dtype=torch.bool)
    two = decode.decode_batch(logits, flow, geometry, [0], radius=2.0)
    three = decode.decode_batch(logits, flow, geometry, [0], radius=3.0)
    at = lambda p: {(int(r), int(c)) for r, c in zip(p["anchor_row"], p["anchor_col"])}      # noqa: E731
    assert {(8, 6), (8, 8), (3, 3)} <= at(two) and (4, 4) not in at(two)
    assert (8, 6) in at(three) and (8, 8) not in at(three) and (4, 4) not in at(three)


def test_no_fallback_to_a7(tmp_path):
    from bragg_spotiflow import core
    cfg = {"machine": {"runs": tmp_path}, "labels_set": "a8"}
    (tmp_path / "labels").mkdir()
    with pytest.raises(core.StopAndAsk):
        a8.load_unresolved(cfg)                                               # an A8 run without A8 labels stops
    (tmp_path / "labels" / "labels.json").write_text(json.dumps({"version": "a7-28ccdd4-nominal-alpha-v1"}))
    with pytest.raises(core.StopAndAsk):
        a8.load_unresolved(cfg)
    assert a8.load_unresolved({"machine": {"runs": tmp_path}}) is None        # an A7 run is not affected
