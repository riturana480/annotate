"""Checks for the evaluation code (robot-user clicks, manual-cost lower bound, YOLO conversion)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))

from simulate_annotator import ClickSim, hungarian, next_click  # noqa: E402

from app.geometry import mask_iou  # noqa: E402
from app.ml.base import SegmentResult  # noqa: E402


def test_first_click_is_deep_inside_object():
    gt = np.zeros((100, 100), bool)
    gt[20:60, 30:90] = True
    (x, y), label = next_click(gt, None)
    assert label == 1 and 30 < x < 90 and 20 < y < 60
    assert abs(y - 39.5) < 3 and 45 <= x <= 75  # anywhere on the medial ridge is equally deep


def test_negative_click_when_prediction_spills():
    gt = np.zeros((100, 100), bool)
    gt[20:60, 20:60] = True
    pred = np.zeros_like(gt)
    pred[20:60, 20:95] = True  # leaks right
    (x, y), label = next_click(gt, pred)
    assert label == 0 and x > 60


class OracleSeg:
    """Returns the GT square once a positive click lands inside it, empty otherwise."""

    name = "oracle"

    def segment(self, key, path, points, labels, box):
        if points and any(l == 1 and 20 <= p[0] < 60 and 20 <= p[1] < 60 for p, l in zip(points, labels)):
            return SegmentResult([[20, 20, 60, 20, 60, 60, 20, 60]], [20, 20, 40, 40], 1.0)
        return None


def test_click_sim_counts_clicks():
    gt = np.zeros((100, 100), bool)
    gt[20:60, 20:60] = True
    noc, ious = ClickSim(OracleSeg()).run("k", "unused", gt, 0.85)
    assert noc == 1 and ious[-1] > 0.9


def test_hungarian_threshold():
    iou = np.array([[0.9, 0.1], [0.2, 0.4]])
    assert hungarian(iou, 0.5) == [(0, 0)]
    assert mask_iou(np.ones((2, 2), bool), np.ones((2, 2), bool)) == 1
