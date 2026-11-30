"""Deep-learning-free fallback, used in CI and when torch is unavailable.

Interactive segmentation uses OpenCV GrabCut (Rother et al., 2004) initialised from the box or clicks,
so the click-to-segment UX still works on any laptop. There are no zero-shot proposals and no learner.
"""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from ..geometry import clip_polygons, mask_to_polygons, polygons_bbox
from .base import Detection, SegmentResult


class NoZeroShot:
    name = "none"

    def predict(self, image_path, prompts, conf, exemplars=None) -> list[Detection]:
        return []


class GrabCutSegmenter:
    name = "grabcut"

    def __init__(self, max_side: int = 800):
        self.max_side = max_side
        self._cache: tuple[str, np.ndarray, float] | None = None

    def _image(self, key: str, path: str):
        if self._cache and self._cache[0] == key:
            return self._cache[1], self._cache[2]
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(path)
        h, w = img.shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        if s < 1.0:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        self._cache = (key, img, s)
        return img, s

    def segment(self, image_key, image_path, points, labels, box_xyxy) -> SegmentResult | None:
        img, s = self._image(image_key, image_path)
        h, w = img.shape[:2]
        mask = np.full((h, w), cv2.GC_BGD, np.uint8)
        pts = [(p[0] * s, p[1] * s) for p in (points or [])]
        lbs = list(labels or [1] * len(pts))
        if box_xyxy is not None:
            x0, y0, x1, y1 = [v * s for v in box_xyxy]
        else:
            pos = [p for p, l in zip(pts, lbs) if l == 1] or pts
            if not pos:
                return None
            # No box: assume an object of ~15% of the image around the positive clicks.
            r = 0.15 * max(h, w)
            xs, ys = [p[0] for p in pos], [p[1] for p in pos]
            x0, y0, x1, y1 = min(xs) - r, min(ys) - r, max(xs) + r, max(ys) + r
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(w - 1, int(x1)), min(h - 1, int(y1))
        if x1 - x0 < 3 or y1 - y0 < 3:
            return None
        mask[y0:y1, x0:x1] = cv2.GC_PR_FGD
        rad = max(2, int(0.01 * max(h, w)))
        for (px, py), lb in zip(pts, lbs):
            cv2.circle(mask, (int(px), int(py)), rad, cv2.GC_FGD if lb == 1 else cv2.GC_BGD, -1)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(img, mask, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            return None
        fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
        if fg.sum() == 0:
            return None
        polys = mask_to_polygons(fg)
        polys = [[v / s for v in ring] for ring in polys]
        H, W = int(round(h / s)), int(round(w / s))
        polys = clip_polygons(polys, W, H)
        if not polys:
            return None
        return SegmentResult(polygons=polys, bbox=polygons_bbox(polys), score=0.5)


class NoLearner:
    name = "none"
    warm_start = False

    def predict(self, weights, image_path, conf, n_classes):
        return []

    def train(self, *a, **k):
        raise RuntimeError("Training needs the 'ultralytics' ML backend (LL_ML_BACKEND=ultralytics).")
