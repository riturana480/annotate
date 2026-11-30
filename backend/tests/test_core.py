"""Unit tests for geometry, effort accounting, metrics and uncertainty."""
import numpy as np

from app.geometry import (
    box_iou_xywh,
    mask_iou,
    mask_to_polygons,
    polygon_area,
    polygons_bbox,
    polygons_to_mask,
    simplify_ring_to_iou,
)
from app.services.effort import summarize
from app.services.metrics import GTImage, PredImage, coco_eval
from app.services.proposals import image_uncertainty


def test_polygon_roundtrip():
    m = np.zeros((100, 120), bool)
    m[20:60, 30:90] = True
    polys = mask_to_polygons(m)
    assert len(polys) == 1
    back = polygons_to_mask(polys, 100, 120)
    assert mask_iou(m, back) > 0.95
    x, y, w, h = polygons_bbox(polys)
    assert abs(x - 30) <= 1 and abs(y - 20) <= 1 and abs(w - 59) <= 2 and abs(h - 39) <= 2
    assert abs(polygon_area(polys) - 59 * 39) < 100


def test_box_iou():
    assert box_iou_xywh([0, 0, 10, 10], [0, 0, 10, 10]) == 1
    assert abs(box_iou_xywh([0, 0, 10, 10], [5, 0, 10, 10]) - 50 / 150) < 1e-9
    assert box_iou_xywh([0, 0, 10, 10], [20, 20, 5, 5]) == 0


def test_manual_vertex_lower_bound_grows_with_target():
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    ring = [float(v) for p in zip(100 + 60 * np.cos(t), 100 + 40 * np.sin(t)) for v in p]
    v85 = simplify_ring_to_iou(ring, 0.85, 200, 200)
    v95 = simplify_ring_to_iou(ring, 0.95, 200, 200)
    assert 3 <= v85 <= v95 <= 400


def test_effort_idle_cap_and_action_counting():
    ev = [
        {"type": "session_start", "t_ms": 0},
        {"type": "proposal_accept", "t_ms": 2000},
        {"type": "sam_click", "t_ms": 4000},
        {"type": "sam_click", "t_ms": 124000},  # 2 minute break -> capped at 30 s
        {"type": "session_submit", "t_ms": 125000},
    ]
    s = summarize(ev, idle_cap=30)
    assert s["n_actions"] == 3
    assert s["active_seconds"] == 2 + 2 + 30 + 1
    assert s["wall_seconds"] == 125


def test_coco_eval_perfect_and_empty():
    ring = [10, 10, 50, 10, 50, 50, 10, 50]
    gts = [GTImage(1, 100, 100, [{"category_id": 1, "bbox": [10, 10, 40, 40], "segmentation": [ring]}])]
    perfect = [PredImage(1, [{"category_id": 1, "bbox": [10, 10, 40, 40], "segmentation": [ring], "score": 0.9}])]
    m = coco_eval(gts, perfect, [1])
    assert m["box_map50"] > 0.99 and m["mask_map50"] > 0.99
    m0 = coco_eval(gts, [PredImage(1, [])], [1])
    assert m0["mask_map50"] == 0.0


def test_uncertainty_ranks_borderline_higher():
    sure = image_uncertainty([0.95, 0.97])
    unsure = image_uncertainty([0.45, 0.5, 0.55])
    assert unsure > sure
    assert image_uncertainty([]) == 0.5


def test_sliced_inference_merge():
    from app.ml.base import Detection
    from app.ml.ultra import merge_sliced, tile_windows

    wins = tile_windows(2000, 1000, 2)
    assert len(wins) == 4 and wins[0][0] == 0 and wins[-1][2] == 2000 and wins[-1][3] == 1000
    assert wins[1][0] < wins[0][2]  # tiles overlap
    full = [Detection(0, 0.9, [100, 100, 600, 400])]  # large object, seen whole in the full pass
    tile0, tile3 = wins[0], wins[3]
    fragment = Detection(0, 0.95, [tile0[2] - 200, 100, 200, 100])  # cut by tile 0's inner border
    dup_small = Detection(1, 0.7, [1500, 800, 20, 10])  # a small object found in tile 3 ...
    dup_small2 = Detection(1, 0.6, [1501, 801, 19, 10])  # ... and again in the full pass
    nested = Detection(1, 0.5, [150, 150, 30, 20])  # a different class inside the large object
    out = merge_sliced(full + [dup_small2], [(tile0, [fragment, nested]), (tile3, [dup_small])], 2000, 1000)
    scores = sorted(d.score for d in out)
    assert 0.95 not in scores  # fragment dropped
    assert scores == [0.5, 0.7, 0.9]  # one copy of the small object, nested object kept
