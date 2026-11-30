"""Model implementations on top of the Ultralytics package (one dependency for all four models).

- Zero-shot proposals : SAM 3 (text-prompted concept segmentation; gated weights) or YOLOE-26 (ungated)
- Interactive refine  : SAM 2.1 with image-embedding caching (clicks after the first are ~20 ms on GPU)
- Learner             : YOLO26-seg fine-tuned on the project's confirmed annotations

References: Carion et al. 2025 (SAM 3), Ravi et al. 2024 (SAM 2), Wang et al. 2025 (YOLOE),
Ultralytics YOLO26 (Jocher et al., 2026). See docs/REFERENCES.md.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Sequence

import numpy as np

from ..geometry import clip_polygons, mask_to_polygons, polygons_bbox, xyxy_to_xywh
from .base import Detection, Exemplars, SegmentResult, TrainResult

log = logging.getLogger(__name__)


def _results_to_detections(result, conf: float, class_map=None) -> list[Detection]:
    """Convert an ultralytics Results object to Detections with simplified polygons."""
    dets: list[Detection] = []
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return dets
    h, w = result.orig_shape
    xyxy = boxes.xyxy.cpu().numpy()
    scores = boxes.conf.cpu().numpy()
    classes = boxes.cls.cpu().numpy().astype(int)
    masks = None
    if getattr(result, "masks", None) is not None and result.masks is not None:
        # masks.data is at network resolution; masks.xy are contours in original pixels. We rebuild a
        # full-resolution mask from masks.xy and re-simplify so every model yields comparable polygons.
        masks = result.masks.xy
    for i in range(len(xyxy)):
        if scores[i] < conf:
            continue
        ci = int(classes[i]) if class_map is None else class_map.get(int(classes[i]), -1)
        if ci < 0:
            continue
        polys = []
        if masks is not None and i < len(masks) and len(masks[i]) >= 3:
            ring = [float(v) for v in np.asarray(masks[i]).reshape(-1)]
            polys = _resimplify([ring], h, w)
        bbox = polygons_bbox(polys) if polys else xyxy_to_xywh(xyxy[i].tolist())
        dets.append(Detection(class_index=ci, score=float(scores[i]), bbox=bbox, polygons=polys))
    return dets


def tile_windows(width: int, height: int, grid: int, overlap: float = 0.25) -> list[tuple[int, int, int, int]]:
    """Overlapping grid x grid windows covering the image (x0, y0, x1, y1)."""
    if grid <= 1:
        return []
    tw = width / (grid - (grid - 1) * overlap)
    th = height / (grid - (grid - 1) * overlap)
    out = []
    for gy in range(grid):
        for gx in range(grid):
            x0 = int(round(gx * tw * (1 - overlap)))
            y0 = int(round(gy * th * (1 - overlap)))
            out.append((x0, y0, min(width, int(round(x0 + tw))), min(height, int(round(y0 + th)))))
    return out


def _offset(dets: list[Detection], dx: float, dy: float) -> list[Detection]:
    for d in dets:
        d.bbox = [d.bbox[0] + dx, d.bbox[1] + dy, d.bbox[2], d.bbox[3]]
        d.polygons = [[v + (dx if k % 2 == 0 else dy) for k, v in enumerate(r)] for r in d.polygons]
    return dets


def merge_sliced(full: list[Detection], tiled: list[tuple[tuple[int, int, int, int], list[Detection]]],
                 width: int, height: int, ios_thr: float = 0.6, edge: int = 4) -> list[Detection]:
    """Merge full-image and per-tile detections (Slicing Aided Hyper Inference, Akyon et al., 2022).

    Tiles give small objects ~grid x more pixels; the full-image pass keeps large objects whole. A tile
    detection cut by an inner tile border is a fragment of a larger object, so it is dropped (the full
    pass or a neighbouring tile has it). Remaining same-class duplicates are removed greedily by score
    with intersection-over-smaller-box (two views of one object rarely have a high IoU when one is cropped).
    """
    cand = list(full)
    for (x0, y0, x1, y1), dets in tiled:
        for d in dets:
            bx0, by0, bw, bh = d.bbox
            cut = ((bx0 <= x0 + edge and x0 > 0) or (by0 <= y0 + edge and y0 > 0)
                   or (bx0 + bw >= x1 - edge and x1 < width) or (by0 + bh >= y1 - edge and y1 < height))
            if not cut:
                cand.append(d)
    cand.sort(key=lambda d: -d.score)
    keep: list[Detection] = []
    for d in cand:
        dx0, dy0, dw, dh = d.bbox
        ok = True
        for k in keep:
            if k.class_index != d.class_index:  # different classes may nest (a cap on a bottle)
                continue
            kx0, ky0, kw, kh = k.bbox
            iw = max(0.0, min(dx0 + dw, kx0 + kw) - max(dx0, kx0))
            ih = max(0.0, min(dy0 + dh, ky0 + kh) - max(dy0, ky0))
            small = min(dw * dh, kw * kh)
            if small > 0 and iw * ih / small >= ios_thr:
                ok = False
                break
        if ok:
            keep.append(d)
    return keep


def predict_sliced(model, image_path: str, grid: int, conf: float, device: str, class_map=None) -> list[Detection]:
    """Run an Ultralytics model on the full image plus grid x grid overlapping tiles, in one batch."""
    import cv2

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    H, W = img.shape[:2]
    wins = tile_windows(W, H, grid)
    batch = [img] + [np.ascontiguousarray(img[y0:y1, x0:x1]) for x0, y0, x1, y1 in wins]
    results = model.predict(batch, conf=min(conf, 0.05), device=device, verbose=False, retina_masks=True)
    full = _results_to_detections(results[0], conf, class_map=class_map)
    tiled = [(win, _offset(_results_to_detections(r, conf, class_map=class_map), win[0], win[1]))
             for win, r in zip(wins, results[1:])]
    return merge_sliced(full, tiled, W, H)


def _resimplify(polys, h, w):
    from ..geometry import polygons_to_mask

    m = polygons_to_mask(polys, h, w)
    out = mask_to_polygons(m)
    return clip_polygons(out, w, h) if out else polys


class UltralyticsZeroShot:
    """Text-prompted open-vocabulary instance segmentation (SAM 3 if available, else YOLOE-26)."""

    def __init__(self, model_path: str, device: str, tiles: int = 1, exemplar_blend: float = 0.5,
                 max_exemplar_images: int = 16):
        self.model_path = model_path
        self.device = device
        self.exemplar_blend = exemplar_blend  # weight of the visual prototype vs. the text prompt
        self.max_exemplar_images = max_exemplar_images
        self._vp = None  # YOLOE visual-prompt predictor, created on first use
        self._emb_key = None
        self.is_sam3 = Path(model_path).name.startswith("sam3")
        self.tiles = 1 if self.is_sam3 else tiles  # sliced inference for YOLOE (SAM 3 is too heavy to tile)
        self.name = Path(model_path).stem + (f"+tiles{tiles}" if self.tiles > 1 else "")
        self._lock = threading.Lock()
        self._model = None
        self._prompts: tuple[str, ...] | None = None

    def _load(self):
        if self._model is not None:
            return
        if self.is_sam3:
            from ultralytics.models.sam import SAM3SemanticPredictor

            self._model = SAM3SemanticPredictor(
                overrides=dict(
                    conf=0.05,
                    task="segment",
                    mode="predict",
                    model=self.model_path,
                    device=self.device,
                    **({"quantize": 16} if self.device != "cpu" else {}),  # FP16 on GPU
                    verbose=False,
                    save=False,
                )
            )
        else:
            from ultralytics import YOLOE

            self._model = YOLOE(self.model_path)

    @staticmethod
    def _synonyms(prompt: str) -> list[str]:
        return [s.strip() for s in prompt.split("|") if s.strip()] or [prompt.strip() or "object"]

    def _visual_prototypes(self, exemplars: Exemplars, n_classes: int):
        """One embedding per class from the user's labelled examples (YOLOE visual prompts).

        Each reference image gives one visual-prompt embedding per class present in it (YOLOE pools all
        boxes of a class in that image); a class's prototype is the normalised mean over its images.
        Returns {class index: tensor (D,)}.
        """
        import torch
        from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

        if self._vp is None:
            self._vp = YOLOEVPSegPredictor(overrides=dict(task="segment", mode="predict", save=False, batch=1,
                                                          verbose=False, device=self.device))
        sums: dict[int, "torch.Tensor"] = {}
        for path, objs in list(exemplars)[: self.max_exemplar_images]:
            present = sorted({ci for ci, _ in objs if 0 <= ci < n_classes})
            if not present:
                continue
            local = {ci: i for i, ci in enumerate(present)}
            boxes = np.array([b for ci, b in objs if ci in local], dtype=np.float32)
            cls = np.array([local[ci] for ci, _ in objs if ci in local])
            self._vp.set_prompts(dict(bboxes=boxes, cls=cls))
            if self._vp.model is None:
                self._vp.setup_model(model=self._model.model, verbose=False)
            try:
                vpe = self._vp.get_vpe(path)  # (1, len(present), D)
            except Exception as e:  # unreadable image, degenerate box: skip this example
                log.warning("visual prompt from %s failed: %s", path, e)
                continue
            vpe = torch.nn.functional.normalize(vpe[0].float(), dim=-1)
            for ci, i in local.items():
                sums[ci] = sums.get(ci, 0) + vpe[i]
        return {ci: torch.nn.functional.normalize(v, dim=-1) for ci, v in sums.items()}

    def _set_class_embeddings(self, prompts: Sequence[str], exemplars: Exemplars) -> dict[int, int]:
        """Point YOLOE at the project's classes. A class with labelled examples gets one embedding that
        blends its visual prototype with its text prompt; a class without examples keeps one text
        embedding per synonym. Returns {model class index: project class index}."""
        import torch

        key = (tuple(prompts), tuple((p, tuple((c, tuple(round(v) for v in b)) for c, b in o)) for p, o in exemplars),
               self.exemplar_blend)
        if self._emb_key == key:
            return self._owner
        protos = self._visual_prototypes(exemplars, len(prompts))
        param = next(self._model.model.parameters())
        names, embs, owner = [], [], {}
        for ci, prompt in enumerate(prompts):
            syns = self._synonyms(prompt)
            text = torch.nn.functional.normalize(self._model.get_text_pe(syns)[0].float(), dim=-1)  # (S, D)
            if ci in protos:
                t = torch.nn.functional.normalize(text.mean(0), dim=-1).to(protos[ci].device)
                e = torch.nn.functional.normalize(self.exemplar_blend * protos[ci] + (1 - self.exemplar_blend) * t, dim=-1)
                rows = [e]
            else:
                rows = list(text)
            for r in rows:
                owner[len(names)] = ci
                names.append(f"class{ci}_{len(names)}")
                embs.append(r.to(param.device))
        self._model.set_classes(names, torch.stack(embs)[None].to(param.dtype))
        self._emb_key, self._owner, self._prompts = key, owner, None
        return owner

    def predict(self, image_path: str, prompts: Sequence[str], conf: float,
                exemplars: Exemplars | None = None) -> list[Detection]:
        # Prompt ensembles: a class prompt may list synonyms separated by "|" ("plastic bottle | glass
        # bottle | crushed bottle"). Each synonym is its own text class; detections map back to the class.
        flat: list[str] = []
        owner: dict[int, int] = {}
        for ci, p in enumerate(prompts):
            for syn in self._synonyms(p):
                owner[len(flat)] = ci
                flat.append(syn)
        key = tuple(flat)
        with self._lock:
            self._load()
            if self.is_sam3:
                self._model.set_image(image_path)
                results = self._model(text=list(flat))
            else:
                if exemplars and self.exemplar_blend > 0:
                    # Few-shot: the user's labelled objects become visual prompts, so classes that words
                    # describe badly (a polyp, a defect, a cell type) are still found before any training.
                    owner = self._set_class_embeddings(prompts, exemplars)
                elif self._prompts != key:
                    self._model.set_classes(list(flat))
                    self._prompts, self._emb_key = key, None
                if self.tiles > 1:
                    dets = predict_sliced(self._model, image_path, self.tiles, conf, self.device, class_map=owner)
                    return _cross_class_nms(dets)
                results = self._model.predict(
                    image_path, conf=min(conf, 0.05), device=self.device, verbose=False, retina_masks=True
                )
        # duplicates across synonyms or related classes are merged by score (cross-class NMS)
        return _cross_class_nms(_results_to_detections(results[0], conf, class_map=owner))


def _cross_class_nms(dets: list[Detection], iou_thr: float = 0.7) -> list[Detection]:
    """Open-vocab models often fire twice on one object with two related prompts (e.g. "cup" and
    "carton"). Keep the higher-scoring one so the user doesn't have to delete duplicates."""
    from ..geometry import box_iou_xywh

    dets = sorted(dets, key=lambda d: -d.score)
    keep: list[Detection] = []
    for d in dets:
        if all(box_iou_xywh(d.bbox, k.bbox) < iou_thr for k in keep):
            keep.append(d)
    return keep


class UltralyticsSAM:
    """SAM 2.1 (or SAM 3 geometry prompts) with image-embedding caching and zoom-in for small objects.

    Zoom-in: SAM encodes every image at 1024 px, so on a 2048 px photo a 20 px cigarette butt becomes a
    10 px blob and its outline is off by whole pixels - on TACO, click-to-segment failed to reach
    IoU 0.85 within 20 clicks on 90% of small objects. When the object (the prompt box, or the first
    mask) is small, we crop a square around it with context, upscale the crop to 1024 px and run SAM
    on that, then map the outline back with sub-pixel precision. This is the "zoom-in" idea of
    focus-view refinement in interactive segmentation (e.g. FocalClick, Chen et al., CVPR 2022).
    """

    ZOOM_MAX_FRAC = 0.2  # zoom when the object's longest side is below 20% of the image's longest side
    ZOOM_CONTEXT = 3.0  # crop side = 3x the object's longest side ...
    ZOOM_MIN_CROP = 160  # ... but at least 160 px

    def __init__(self, model_path: str, device: str, zoom: bool = True):
        self.model_path = model_path
        self.device = device
        self.zoom = zoom
        self.name = Path(model_path).stem + ("+zoom" if zoom else "")
        self._lock = threading.Lock()
        self._predictor = None
        self._current_key: str | None = None
        self._img_cache: tuple[str, np.ndarray] | None = None
        self._last_crop: tuple[str, tuple[int, int, int, int]] | None = None

    def _load(self):
        if self._predictor is not None:
            return
        from ultralytics.models.sam import SAM2Predictor, SAM3Predictor

        cls = SAM3Predictor if Path(self.model_path).name.startswith("sam3") else SAM2Predictor
        self._predictor = cls(
            overrides=dict(
                # conf=0: never drop the user's mask. SAM's quality score for a single click is often
                # low (the click is ambiguous), but the user asked for *this* object.
                conf=0.0,
                task="segment",
                mode="predict",
                imgsz=1024,
                model=self.model_path,
                device=self.device,
                verbose=False,
                save=False,
            )
        )

    def _image(self, key: str, path: str) -> np.ndarray:
        import cv2

        if self._img_cache is None or self._img_cache[0] != key:
            img = cv2.imread(path)
            if img is None:
                raise FileNotFoundError(path)
            self._img_cache = (key, img)
        return self._img_cache[1]

    def _infer(self, key, src, points, labels, box):
        """One SAM call on `src` (path or BGR array). Returns (mask at src resolution, score) or None."""
        if self._current_key != key:
            # Encoding is the expensive step (~0.1 s GPU / ~1 s CPU); later prompts on the same image or
            # crop only run the light mask decoder.
            self._predictor.set_image(src)
            self._current_key = key
        kwargs = {}
        if box is not None:
            kwargs["bboxes"] = [list(map(float, box))]
        if points:
            kwargs["points"] = [[list(map(float, p)) for p in points]]
            kwargs["labels"] = [list(map(int, labels or [1] * len(points)))]
        if not kwargs:
            return None
        # A single click is ambiguous (part / object / group): ask SAM for 3 candidates and keep the one it
        # scores best, as in the original SAM demo (Kirillov et al., 2023).
        multi = box is None and len(points or []) == 1
        results = self._predictor(**kwargs, multimask_output=multi)
        if not results or results[0].masks is None or len(results[0].masks) == 0:
            return None
        r = results[0]
        h, w = r.orig_shape
        masks = r.masks.data.cpu().numpy() > 0.5
        scores = r.boxes.conf.cpu().numpy() if r.boxes is not None and len(r.boxes) else np.ones(len(masks))
        best = int(scores.argmax())
        if multi and len(masks) > 1:
            # Prefer candidates that contain the clicked pixel: on cluttered ground SAM sometimes scores
            # "everything around the object" highest, which is never what a click on the object means.
            mh, mw = masks.shape[1:]
            px = min(max(int(points[0][0] * mw / w), 0), mw - 1)
            py = min(max(int(points[0][1] * mh / h), 0), mh - 1)
            hit = [i for i in range(len(masks)) if masks[i, py, px]]
            if hit:
                best = max(hit, key=lambda i: scores[i])
        mask = masks[best]
        if mask.shape != (h, w):
            import cv2

            mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        return mask, float(scores[best])

    def _crop_rect(self, roi, W, H):
        x0, y0, x1, y1 = roi
        side = max(self.ZOOM_MIN_CROP, self.ZOOM_CONTEXT * max(x1 - x0, y1 - y0, 1))
        side = min(side, max(W, H))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        cx0 = int(round(min(max(cx - side / 2, 0), max(W - side, 0))))
        cy0 = int(round(min(max(cy - side / 2, 0), max(H - side, 0))))
        return cx0, cy0, int(min(W, cx0 + side)), int(min(H, cy0 + side))

    def _zoomed(self, image_key, img, rect, points, labels, box):
        import cv2

        x0, y0, x1, y1 = rect
        crop = img[y0:y1, x0:x1]
        s = 1024 / max(crop.shape[:2])
        if s > 1:
            crop = cv2.resize(crop, (round(crop.shape[1] * s), round(crop.shape[0] * s)), interpolation=cv2.INTER_CUBIC)
        else:
            s = 1.0
        pts = [[(p[0] - x0) * s, (p[1] - y0) * s] for p in points] if points else None
        bx = [(box[0] - x0) * s, (box[1] - y0) * s, (box[2] - x0) * s, (box[3] - y0) * s] if box is not None else None
        out = self._infer(f"{image_key}@{rect}", crop, pts, labels, bx)
        if out is None:
            return None
        mask, score = out
        # outline at the upscaled resolution, mapped back: sub-pixel accurate on tiny objects
        polys = [[(v / s + (x0 if k % 2 == 0 else y0)) for k, v in enumerate(ring)]
                 for ring in mask_to_polygons(mask, epsilon_frac=0.002)]
        return polys, score

    @staticmethod
    def _inside(points, box, rect, margin=0.1):
        x0, y0, x1, y1 = rect
        mx, my = (x1 - x0) * margin, (y1 - y0) * margin
        coords = list(points or [])
        if box is not None:
            coords += [box[:2], box[2:]]
        return all(x0 + mx <= x <= x1 - mx and y0 + my <= y <= y1 - my for x, y in coords)

    def segment(self, image_key, image_path, points, labels, box_xyxy) -> SegmentResult | None:
        with self._lock:
            self._load()
            img = self._image(image_key, image_path)
            H, W = img.shape[:2]
            thr = self.ZOOM_MAX_FRAC * max(W, H)
            polys, score = None, 1.0
            zoom_rect = None
            if self.zoom:
                if box_xyxy is not None and max(box_xyxy[2] - box_xyxy[0], box_xyxy[3] - box_xyxy[1]) < thr:
                    zoom_rect = self._crop_rect(box_xyxy, W, H)
                elif (box_xyxy is None and points and len(points) > 1 and self._last_crop
                      and self._last_crop[0] == image_key and self._inside(points, None, self._last_crop[1])):
                    zoom_rect = self._last_crop[1]  # corrective clicks on the object we zoomed into
            if zoom_rect is None:
                out = self._infer(image_key, image_path, points, labels, box_xyxy)
                if out is None:
                    return None
                mask, score = out
                polys = mask_to_polygons(mask)  # full-view result, kept if zooming does not apply or fails
                self._last_crop = None
                if self.zoom and box_xyxy is None and mask.any():
                    ys, xs = np.nonzero(mask)
                    roi = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
                    pos = [p for p, l in zip(points or [], labels or [1] * len(points or [])) if l == 1]
                    for px, py in pos:  # make sure the crop also contains every positive click
                        roi = [min(roi[0], px), min(roi[1], py), max(roi[2], px), max(roi[3], py)]
                    if max(roi[2] - roi[0], roi[3] - roi[1]) < thr:
                        zoom_rect = self._crop_rect(roi, W, H)
            if zoom_rect is not None:
                z = self._zoomed(image_key, img, zoom_rect, points, labels, box_xyxy)
                if z is not None:
                    polys, score = z
                    self._last_crop = (image_key, zoom_rect)
                elif polys is None and zoom_rect is not None and box_xyxy is not None:
                    return None
        if not polys:
            return None
        polys = clip_polygons(polys, W, H)
        if not polys:
            return None
        return SegmentResult(polygons=polys, bbox=polygons_bbox(polys), score=score)


class UltralyticsLearner:
    """Closed-set model fine-tuned in the background worker on confirmed annotations.

    Two bases are supported:
      * YOLO26-seg (COCO-pretrained): a new class head, learned from scratch on the user's labels;
      * YOLOE-26-seg ("warm start"): the class head is initialised from the text embeddings of the
        class prompts, i.e. training starts exactly at the zero-shot model and improves from there
        (Ultralytics YOLOEPESegTrainer; all layers trainable).
    """

    def __init__(self, base_model: str, device: str, mode: str = "full", lr0: float | None = None, tiles: int = 1):
        self.base_model = base_model
        self.device = device
        self.tiles = tiles
        self.warm_start = Path(base_model).name.startswith("yoloe")
        # "linear": YOLOE linear probing - only the last layer of each classification branch trains, so
        # the open-vocabulary features cannot be forgotten. "full": every layer trains.
        self.mode = mode if self.warm_start else "full"
        self.lr0 = lr0
        self.name = Path(base_model).stem + ("-linear" if self.mode == "linear" else "")
        self._lock = threading.Lock()
        self._cache: dict[str, object] = {}

    def _get(self, weights: str):
        if weights not in self._cache:
            from ultralytics import YOLO, YOLOE

            self._cache.clear()  # keep only the newest version in memory
            self._cache[weights] = YOLOE(weights) if self.warm_start else YOLO(weights)
        return self._cache[weights]

    def predict(self, weights, image_path, conf, n_classes) -> list[Detection]:
        with self._lock:
            model = self._get(weights)
            if self.tiles > 1:
                dets = predict_sliced(model, image_path, self.tiles, conf, self.device)
            else:
                results = model.predict(
                    image_path, conf=min(conf, 0.05), device=self.device, verbose=False, retina_masks=True
                )
                dets = _results_to_detections(results[0], conf)
        return [d for d in dets if d.class_index < n_classes]

    def train(self, data_yaml: Path, out_dir: Path, epochs: int, imgsz: int, progress_cb=None, batch: int = 0) -> TrainResult:
        from ultralytics import YOLO, YOLOE

        extra = {}
        if self.warm_start:
            from ultralytics.models.yolo.yoloe import YOLOEPESegTrainer

            model = YOLOE(self.base_model)
            extra["trainer"] = YOLOEPESegTrainer
            if self.mode == "linear":
                # Ultralytics' recipe for YOLOE linear probing: freeze the backbone, neck and every head
                # branch except the classification branch's final layers.
                head = len(model.model.model) - 1
                freeze = [str(i) for i in range(head)]
                for name, _ in model.model.model[-1].named_children():
                    if "cv3" not in name:
                        freeze.append(f"{head}.{name}")
                freeze += [f"{head}.{br}.{i}.{j}" for br in ("cv3", "one2one_cv3") for i in range(3) for j in range(2)]
                extra["freeze"] = freeze
        else:
            model = YOLO(self.base_model)
        if progress_cb is not None:

            def _on_epoch_end(trainer):
                progress_cb(min(1.0, (trainer.epoch + 1) / max(1, trainer.epochs)))

            model.add_callback("on_fit_epoch_end", _on_epoch_end)
        # Small-data regime: strong augmentation is on by default; patience stops early once the
        # validation mAP plateaus so a round finishes in minutes, not hours.
        model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            device=self.device,
            # 0 = auto. On small GPUs (4 GB, no AMP on GTX 16xx cards) AutoBatch can spill into shared
            # system memory on Windows and crawl, so a fixed batch (LL_LEARNER_BATCH) is safer there.
            batch=batch if batch > 0 else (-1 if self.device != "cpu" else 4),
            patience=15,
            project=str(out_dir),
            name="train",
            exist_ok=True,
            verbose=False,
            plots=False,
            workers=2,
            seed=0,
            deterministic=True,
            **({"optimizer": "AdamW", "lr0": self.lr0} if self.lr0 else {}),
            **extra,
        )
        best = out_dir / "train" / "weights" / "best.pt"
        return TrainResult(weights_path=best, metrics={})


class UltralyticsClassDiscovery:
    """Suggest class names from a sample of the user's images.

    Uses a prompt-free YOLOE model, which carries a built-in vocabulary of several thousand object
    names (Wang et al., 2025, "lazy region-prompt contrast"). Each name is scored by how many sampled
    images contain it and how confident the detections are; the user picks which ones to keep.
    """

    def __init__(self, model_path: str, device: str):
        self.model_path = model_path
        self.device = device
        self.name = Path(model_path).stem
        self._lock = threading.Lock()
        self._model = None

    def discover(self, image_paths: Sequence[str], conf: float = 0.3, top: int = 15) -> list[dict]:
        from ultralytics import YOLOE

        stats: dict[str, dict] = {}
        with self._lock:
            if self._model is None:
                self._model = YOLOE(self.model_path)
            for path in image_paths:
                r = self._model.predict(path, conf=conf, device=self.device, verbose=False)[0]
                boxes = getattr(r, "boxes", None)
                if boxes is None or len(boxes) == 0:
                    continue
                seen = set()
                for c, sc, xyxy in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()):
                    n = str(r.names[int(c)])
                    st = stats.setdefault(n, {"name": n, "images": 0, "objects": 0, "conf_sum": 0.0, "example": None})
                    st["objects"] += 1
                    st["conf_sum"] += float(sc)
                    if n not in seen:
                        st["images"] += 1
                        seen.add(n)
                    if st["example"] is None or sc > st["example"]["score"]:
                        st["example"] = {"path": path, "bbox": xyxy_to_xywh(xyxy), "score": float(sc)}
        out = []
        for st in stats.values():
            mean = st.pop("conf_sum") / st["objects"]
            st["mean_conf"] = round(mean, 3)
            # images matter most (a class should recur), confidence breaks ties
            st["score"] = round(st["images"] / max(1, len(image_paths)) * (0.5 + mean), 4)
            out.append(st)
        out.sort(key=lambda d: -d["score"])
        return out[:top]
