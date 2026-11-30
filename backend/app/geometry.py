"""Polygon / mask / box utilities shared by the API, the exporters and the evaluation scripts.

Conventions: polygons are lists of rings, each ring a flat list [x0, y0, x1, y1, ...] in image pixels
(COCO convention). Boxes are [x, y, w, h] (COCO) unless a name says xyxy.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import cv2
import numpy as np

Ring = list[float]
Polygons = list[Ring]


def ring_to_np(ring: Sequence[float]) -> np.ndarray:
    return np.asarray(ring, dtype=np.float32).reshape(-1, 2)


def polygon_area(polygons: Polygons) -> float:
    """Shoelace area summed over rings (rings are treated as separate parts, not holes)."""
    total = 0.0
    for ring in polygons:
        pts = ring_to_np(ring)
        if len(pts) < 3:
            continue
        x, y = pts[:, 0], pts[:, 1]
        total += 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
    return total


def polygons_bbox(polygons: Polygons) -> list[float]:
    pts = [ring_to_np(r) for r in polygons if len(r) >= 2]
    if not pts:
        return [0.0, 0.0, 0.0, 0.0]
    allp = np.concatenate(pts)
    x0, y0 = allp.min(0)
    x1, y1 = allp.max(0)
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]


def box_to_polygon(bbox: Sequence[float]) -> Polygons:
    x, y, w, h = bbox
    return [[x, y, x + w, y, x + w, y + h, x, y + h]]


def xyxy_to_xywh(b: Sequence[float]) -> list[float]:
    return [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]


def xywh_to_xyxy(b: Sequence[float]) -> list[float]:
    return [float(b[0]), float(b[1]), float(b[0] + b[2]), float(b[1] + b[3])]


def polygons_to_mask(polygons: Polygons, height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    for ring in polygons:
        pts = ring_to_np(ring)
        if len(pts) >= 3:
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask.astype(bool)


def mask_to_polygons(
    mask: np.ndarray,
    epsilon_frac: float = 0.002,
    min_area_frac: float = 0.05,
    max_rings: int = 8,
) -> Polygons:
    """Convert a binary mask to simplified polygon rings.

    epsilon_frac: Douglas-Peucker tolerance as a fraction of the object's perimeter (keeps vertex
    count low so humans can still edit the polygon). Rings smaller than min_area_frac of the largest
    ring are dropped (speckle from the model).
    """
    m = (mask > 0).astype(np.uint8)
    if m.sum() == 0:
        return []
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    areas = [cv2.contourArea(c) for c in contours]
    biggest = max(areas) if areas else 0
    rings: list[tuple[float, Ring]] = []
    for c, a in zip(contours, areas):
        if a < max(4.0, min_area_frac * biggest):
            continue
        eps = max(1.0, epsilon_frac * cv2.arcLength(c, True))
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        rings.append((a, [float(v) for v in approx.flatten()]))
    rings.sort(key=lambda t: -t[0])
    return [r for _, r in rings[:max_rings]]


def clip_polygons(polygons: Polygons, width: int, height: int) -> Polygons:
    out: Polygons = []
    for ring in polygons:
        pts = ring_to_np(ring)
        pts[:, 0] = np.clip(pts[:, 0], 0, width)
        pts[:, 1] = np.clip(pts[:, 1], 0, height)
        if len(pts) >= 3:
            out.append([float(v) for v in pts.flatten()])
    return out


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def box_iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ax0, ay0, ax1, ay1 = xywh_to_xyxy(a)
    bx0, by0, bx1, by1 = xywh_to_xyxy(b)
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def simplify_ring_to_iou(
    ring: Ring, target_iou: float, height: int, width: int, max_vertices: int = 200
) -> int:
    """Minimum number of polygon vertices a human would need to click to reach target_iou with the GT.

    Used by the simulated annotator for the *manual polygon* baseline: we simplify the GT contour with
    increasingly fine Douglas-Peucker tolerances and return the first vertex count that reaches the
    target IoU. This is a lower bound on manual clicks (a perfect human picks optimal vertices).
    """
    gt = polygons_to_mask([ring], height, width)
    pts = ring_to_np(ring).reshape(-1, 1, 2)
    if len(pts) < 3 or gt.sum() == 0:
        return 0
    perim = cv2.arcLength(pts, True)
    for frac in (0.2, 0.1, 0.07, 0.05, 0.035, 0.025, 0.018, 0.012, 0.008, 0.005, 0.003, 0.002, 0.001):
        approx = cv2.approxPolyDP(pts, frac * perim, True).reshape(-1)
        if len(approx) < 6:
            continue
        if mask_iou(polygons_to_mask([list(map(float, approx))], height, width), gt) >= target_iou:
            return min(len(approx) // 2, max_vertices)
    return min(len(pts), max_vertices)


def flatten_points(points: Iterable[Sequence[float]]) -> Ring:
    return [float(v) for p in points for v in p]
