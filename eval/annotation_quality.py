"""Quality of the dataset we annotated with LabelLoop, measured against TACO's expert labels.

Speed only matters if the labels are good. This compares a COCO export from the app with TACO's
ground truth for the same images (matched by file name):
  precision / recall of objects at mask IoU >= 0.5, mean mask IoU of matched pairs, class agreement,
  and the share of final labels that came straight from an AI suggestion without any edit.

  python eval/annotation_quality.py path/to/LabelLoop-coco-export.zip
"""
from __future__ import annotations

import argparse
import io
import json
import statistics
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RESULTS, load_json, save_json  # noqa: E402

from app.geometry import mask_iou, polygons_to_mask  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("export", type=Path, help="COCO zip downloaded from the Export tab")
    ap.add_argument("--gt", type=Path, default=DATA / "all.json")
    args = ap.parse_args()
    with zipfile.ZipFile(args.export) as zf:
        ours = json.load(io.TextIOWrapper(zf.open("annotations.json")))
    gt = load_json(args.gt)
    gt_by_name = {im["file_name"]: im for im in gt["images"]}
    gt_anns: dict[int, list] = {}
    for a in gt["annotations"]:
        gt_anns.setdefault(a["image_id"], []).append(a)
    gt_cat = {c["id"]: c["name"] for c in gt["categories"]}
    our_cat = {c["id"]: c["name"] for c in ours["categories"]}
    our_anns: dict[int, list] = {}
    for a in ours["annotations"]:
        our_anns.setdefault(a["image_id"], []).append(a)

    from scipy.optimize import linear_sum_assignment

    tp = fp = fn = same_class = 0
    from collections import defaultdict

    by_gt = defaultdict(lambda: [0, 0])  # GT class -> [matched, total]
    by_ours = defaultdict(lambda: [0, 0])  # our class -> [matched, total]
    by_size = defaultdict(lambda: [0, 0])  # GT size bucket -> [matched, total]
    size_of = lambda m: "small" if m.sum() < 32 ** 2 else "medium" if m.sum() < 96 ** 2 else "large"  # noqa: E731
    ious, unchanged, sources = [], 0, {}
    n_img = 0
    for im in ours["images"]:
        g = gt_by_name.get(Path(im["file_name"]).name)
        if g is None:
            continue
        n_img += 1
        if (g["width"], g["height"]) != (im["width"], im["height"]):
            print(f"warning: size differs for {im['file_name']}; skipped")
            continue
        h, w = im["height"], im["width"]
        A = our_anns.get(im["id"], [])
        B = gt_anns.get(g["id"], [])
        for a in A:
            attr = a.get("attributes", {})
            unchanged += bool(attr.get("unchanged_proposal"))
            sources[attr.get("source", "?")] = sources.get(attr.get("source", "?"), 0) + 1
        ma = [polygons_to_mask(a["segmentation"], h, w) if a["segmentation"] else polygons_to_mask(
            [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1], a["bbox"][0] + a["bbox"][2],
              a["bbox"][1] + a["bbox"][3], a["bbox"][0], a["bbox"][1] + a["bbox"][3]]], h, w) for a in A]
        mb = [polygons_to_mask(b["segmentation"], h, w) for b in B]
        iou = np.array([[mask_iou(x, y) for y in mb] for x in ma]).reshape(len(A), len(B))
        pairs = []
        if iou.size:
            r, c = linear_sum_assignment(-iou)
            pairs = [(i, j) for i, j in zip(r, c) if iou[i, j] >= 0.5]
        tp += len(pairs)
        fp += len(A) - len(pairs)
        fn += len(B) - len(pairs)
        matched_gt = {j for _, j in pairs}
        matched_ours = {i for i, _ in pairs}
        for j, b in enumerate(B):
            by_gt[gt_cat[b["category_id"]]][1] += 1
            by_gt[gt_cat[b["category_id"]]][0] += j in matched_gt
            by_size[size_of(mb[j])][1] += 1
            by_size[size_of(mb[j])][0] += j in matched_gt
        for i, a in enumerate(A):
            by_ours[our_cat[a["category_id"]]][1] += 1
            by_ours[our_cat[a["category_id"]]][0] += i in matched_ours
        for i, j in pairs:
            ious.append(float(iou[i, j]))
            same_class += our_cat[A[i]["category_id"]] == gt_cat[B[j]["category_id"]]
    n_ours = sum(len(v) for v in our_anns.values())
    res = {
        "images_compared": n_img,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "mean_mask_iou_matched": statistics.fmean(ious) if ious else None,
        "median_mask_iou_matched": statistics.median(ious) if ious else None,
        "class_agreement": same_class / max(1, tp),
        "labels_from_unedited_suggestions": unchanged / max(1, n_ours),
        "label_sources": sources,
        "note": "TACO labels everything in its taxonomy; objects outside our 6 classes are not in either file.",
        "recall_by_taco_class": {k: {"recall": v[0] / v[1], "taco_objects": v[1]} for k, v in sorted(by_gt.items())},
        "precision_by_our_class": {k: {"precision": v[0] / v[1], "our_labels": v[1]} for k, v in sorted(by_ours.items())},
        "recall_by_size": {k: {"recall": v[0] / v[1], "taco_objects": v[1]} for k, v in sorted(by_size.items())},
    }
    save_json(res, RESULTS / "annotation_quality.json")
    for k, v in res.items():
        if isinstance(v, dict) and k.endswith(("class", "size")):
            print(k)
            for name, d in v.items():
                print("   " + f"{name:24s} " + "  ".join(f"{a}={b:.2f}" if isinstance(b, float) else f"{a}={b}" for a, b in d.items()))
        else:
            print(f"{k:34s} {v:.3f}" if isinstance(v, float) else f"{k:34s} {v}")


if __name__ == "__main__":
    main()
