"""CPU-only checks of the plan's verification list (the GPU and real-data checks run in `python run.py tests`)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bragg_spotiflow import checks, core  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return core.load_config()


def test_set_agreement_hand_cases():
    assert checks.check_set_agreement()["passed"]


def test_ranked_matcher_cases():
    assert checks.check_matcher()["passed"]


def test_irap_three_ways(cfg):
    assert checks.check_irap(cfg)["passed"]


def test_nms_matches_sequential_reference():
    assert checks.check_nms("cpu")["passed"]


def test_oracle_decode(cfg):
    assert checks.check_oracle_decode(cfg, "cpu")["passed"]


def test_masked_loss_equals_package_on_all_valid_batch():
    assert checks.check_loss_equals_upstream("cpu")["passed"]


def test_dice_zero_masks_and_gradients():
    assert checks.check_dice_zero_and_masks("cpu")["passed"]


def test_paired_initial_states():
    assert checks.check_initial_states()["passed"]
