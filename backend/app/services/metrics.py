"""COCO-style detection/segmentation metrics (pycocotools; Lin et al., 2014).

Shared by the in-app champion/challenger check and the offline evaluation scripts so the numbers in
the UI and in the report are computed by exactly the same code.
"""
from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class GTImage:
    image_id: int
    width: int
    height: int
    anns: list[dict]  # {"category_id", "bbox" [xywh], "segmentation" [rings]}


@dataclass
class PredImage:
    image_id: int
    dets: list[dict]  # {"category_id", "bbox", "segmentation" [rings], "score"}


def _rle(rings, h, w):
    from pycocotools import mask as mu

    rings = [r for r in rings if len(r) >= 6]
    if not rings:
        return None
    rles = mu.frPyObjects(rings, h, w)
    rle = mu.merge(rles)
    rle["counts"] = rle["counts"].decode("ascii") if isinstance(rle["counts"], bytes) else rle["counts"]
    return rle


def coco_eval(
    gts: Sequence[GTImage],
    preds: Sequence[PredImage],
    category_ids: Sequence[int],
    iou_types: Sequence[str] = ("bbox", "segm"),
    per_class: bool = False,
) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt_json = {
        "images": [{"id": g.image_id, "width": g.width, "height": g.height} for g in gts],
        "categories": [{"id": c, "name": str(c)} for c in category_ids],
        "annotations": [],
    }
    sizes = {g.image_id: (g.height, g.width) for g in gts}
    aid = 1
    for g in gts:
        for a in g.anns:
            seg = [r for r in a.get("segmentation", []) if len(r) >= 6]
            if not seg:
                x, y, w, h = a["bbox"]
                seg = [[x, y, x + w, y, x + w, y + h, x, y + h]]
            from ..geometry import polygon_area

            gt_json["annotations"].append(
                {
                    "id": aid,
                    "image_id": g.image_id,
                    "category_id": a["category_id"],
                    "bbox": list(map(float, a["bbox"])),
                    "segmentation": seg,
                    "area": float(polygon_area(seg)),
                    "iscrowd": 0,
                }
            )
            aid += 1

    dets = []
    for p in preds:
        h, w = sizes[p.image_id]
        for d in p.dets:
            seg = d.get("segmentation") or []
            if not [r for r in seg if len(r) >= 6]:
                x, y, bw, bh = d["bbox"]
                seg = [[x, y, x + bw, y, x + bw, y + bh, x, y + bh]]
            rle = _rle(seg, h, w)
            if rle is None:
                continue
            dets.append(
                {
                    "image_id": p.image_id,
                    "category_id": d["category_id"],
                    "bbox": list(map(float, d["bbox"])),
                    "segmentation": rle,
                    "score": float(d["score"]),
                }
            )

    out: dict = {"n_images": len(gts), "n_gt": len(gt_json["annotations"]), "n_det": len(dets)}
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt_json
        coco_gt.createIndex()
        for iou_type in iou_types:
            key = "box" if iou_type == "bbox" else "mask"
            if not dets or not gt_json["annotations"]:
                out.update({f"{key}_map": 0.0, f"{key}_map50": 0.0, f"{key}_map75": 0.0, f"{key}_mar100": 0.0})
                continue
            dets_t = [dict(d) for d in dets]
            if iou_type == "bbox":
                for d in dets_t:
                    d.pop("segmentation", None)
            coco_dt = coco_gt.loadRes(dets_t)
            ev = COCOeval(coco_gt, coco_dt, iou_type)
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
            st = ev.stats
            out.update(
                {
                    f"{key}_map": float(st[0]),
                    f"{key}_map50": float(st[1]),
                    f"{key}_map75": float(st[2]),
                    f"{key}_map_small": float(st[3]),
                    f"{key}_map_medium": float(st[4]),
                    f"{key}_map_large": float(st[5]),
                    f"{key}_mar100": float(st[8]),
                }
            )
            if per_class:
                prec = ev.eval["precision"]  # [T, R, K, A, M]
                pc = {}
                for k, cid in enumerate(ev.params.catIds):
                    p = prec[:, :, k, 0, -1]
                    p50 = prec[0, :, k, 0, -1]
                    pc[int(cid)] = {
                        "ap": float(np.mean(p[p > -1])) if (p > -1).any() else None,
                        "ap50": float(np.mean(p50[p50 > -1])) if (p50 > -1).any() else None,
                    }
                out[f"{key}_per_class"] = pc
    for k, v in list(out.items()):
        # pycocotools uses -1 for "no GT in this bucket"; store None so results stay valid JSON
        if isinstance(v, float) and (v < 0 or v != v):
            out[k] = None
    return out
