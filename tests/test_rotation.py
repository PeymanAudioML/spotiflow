"""Checks of the training augmentation by turns of arbitrary angle (CPU only)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bragg_spotiflow import cache  # noqa: E402
from bragg_spotiflow import model as M  # noqa: E402
from bragg_spotiflow import rotation as R  # noqa: E402

WINDOW = {"offset": 7.55e-5, "ceiling": 2.02}


def test_identity_and_quarter_turns_are_exact():
    x = np.random.default_rng(0).random((256, 256))
    assert np.array_equal(R.transform_image(x, 0.0, False), x)
    for k in (1, 2, 3):
        y = R.transform_image(x, 90.0 * k, False)
        rr, cc = np.mgrid[2:254, 2:254]
        src = R.transform_points(np.column_stack([rr.ravel(), cc.ravel()]), -90.0 * k, False)       # where each output pixel comes from
        assert np.array_equal(y[2:254, 2:254].ravel(), x[src[:, 0].astype(int), src[:, 1].astype(int)])
    back = R.transform_points(R.transform_points(np.array([[10.5, 200.25]]), 37.0, True), 37.0, True)
    assert np.allclose(R.matrix(37.0, True) @ R.matrix(37.0, True), np.eye(2))                      # a mirrored turn is its own inverse
    assert np.allclose(back, [[10.5, 200.25]])


def test_a_marked_pixel_follows_the_points():
    for degrees, mirror in ((17.0, False), (30.0, True), (45.0, False), (200.0, True), (90.0, True), (0.0, True)):
        x = np.zeros((256, 256)); x[100, 150] = 1.0
        q = R.transform_points(np.array([[100.0, 150.0]]), degrees, mirror)[0]
        peak = np.array(np.unravel_index(np.argmax(R.transform_image(x, degrees, mirror)), x.shape))
        assert np.abs(peak - q).max() <= 0.71, (degrees, mirror, peak, q)


def test_turn_of_zero_gives_the_plain_targets_and_mask():
    rng = np.random.default_rng(1)
    peaks, sites = rng.uniform(20, 236, (200, 2)), rng.uniform(20, 236, (40, 2))
    raw = rng.random((256, 256)).astype(np.float32) * 1e-3
    record, valid = R.build_sample(raw, peaks, sites, 2.0, 0.0, False, WINDOW, 1.0)
    plain = cache.build_targets(peaks.astype(np.float32), 1.0)
    for name in ("hm0", "hm1", "hm2", "hm3", "flow"):
        where, shape = cache.SLICES[name]
        assert np.array_equal(record[where].reshape(shape), np.asarray(plain[name]).astype(np.float16)), name
    from bragg_spotiflow import a8
    assert np.array_equal(valid, cache.geometry_mask(2.0) & ~a8.ignore_mask(peaks, sites))


def test_targets_follow_the_turned_positions():
    rng = np.random.default_rng(2)
    peaks = rng.uniform(60, 196, (60, 2))
    raw = np.zeros((256, 256), np.float32)
    for degrees, mirror in ((23.0, False), (131.0, True)):
        record, valid = R.build_sample(raw, peaks, np.zeros((0, 2)), 1.0, degrees, mirror, WINDOW, 1.0)
        where, shape = cache.SLICES["hm0"]; hm = record[where].reshape(shape).astype(np.float64)
        q = R.transform_points(peaks, degrees, mirror)
        r, c = np.rint(q[:, 0]).astype(int), np.rint(q[:, 1]).astype(int)
        expected = np.exp(-((r - q[:, 0]) ** 2 + (c - q[:, 1]) ** 2) / 2.0)
        assert np.all(hm[r, c] >= expected - 2e-3), (degrees, mirror)
        assert valid[r, c].all()                                   # centres well inside the frame stay supervised


def test_corners_from_outside_the_frame_are_unsupervised():
    _, valid = R.build_sample(np.zeros((256, 256), np.float32), np.zeros((0, 2)), np.zeros((0, 2)), 1.0, 45.0, False, WINDOW, 1.0)
    assert not valid[5, 5] and not valid[250, 250] and valid[128, 60] and not valid[128, 128]
    assert 0.55 < valid.mean() < 0.80


def test_draws_are_reproducible_and_spread():
    assert R.draw(0, 3, 1234) == R.draw(0, 3, 1234) and R.draw(0, 3, 1234) != R.draw(0, 4, 1234) and R.draw(0, 3, 1234) != R.draw(1, 3, 1234)
    d = [R.draw(0, e, f) for e in range(4) for f in range(5000)]
    angle = np.array([a for a, _ in d]); mirror = np.array([m for _, m in d])
    exact = np.isin(angle, (0.0, 90.0, 180.0, 270.0))
    assert 0.18 < exact.mean() < 0.22 and 0.48 < mirror.mean() < 0.52
    counts = np.histogram(angle[~exact], bins=8, range=(0, 360))[0]
    assert counts.min() > 0.9 * counts.mean() and counts.max() < 1.1 * counts.mean()


def test_fit_identifier():
    assert M.rotation_of("A1fr") and not M.rotation_of("A1f") and not M.rotation_of("A1fa") and M.film_of("A1fr") == "true" and not M.augment_of("A1fr")
    try:
        M.rotation_of("A1far")
    except KeyError:
        pass
    else:
        raise AssertionError("letters a and r together must be rejected")
