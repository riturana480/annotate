"""How good are the suggestions themselves, before any human touches them?

For each prediction file and each confidence threshold, matched one-to-one to the test ground truth
(class-agnostic, Hungarian on mask IoU):
  recall@0.5      share of GT objects that get a suggestion overlapping them (IoU >= 0.5)
  accept-ready    share of GT objects whose suggestion is already good enough to accept (IoU >= 0.85 / 0.90)
  class correct   share of matched suggestions with the right class
  mean IoU        mean mask IoU of matched pairs
  per image       suggestions shown per image (what the annotator has to review)
With --sam-refine, every suggestion is also redrawn by SAM from its own box (as the app does), so the
gain from sharpening is measured directly.

  python eval/proposal_quality.py --sources zeroshot_yoloe-26s-seg --sam-refine --segmenter sam2.1_s.pt
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RESULTS, Coco, load_json, save_json  # noqa: E402

from app.geometry import mask_iou, polygons_to_mask  # noqa: E402

CONFS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]


def box_ring(b):
    x, y, w, h = b
    return [[x, y, x + w, y, x + w, y + h, x, y + h]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--sam-refine", action="store_true")
    ap.add_argument("--segmenter", default="sam2.1_s.pt")
    ap.add_argument("--max-per-image", type=int, default=30, help="cap on suggestions per image (highest scores)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from scipy.optimize import linear_sum_assignment

    test = Coco.load(DATA / "test.json", DATA / "images")
    ids = sorted(test.images)[: args.limit or None]
    seg = None
    if args.sam_refine:
        from simulate_annotator import get_segmenter

        seg = get_segmenter(args.segmenter)
    out = {}
    for src in args.sources:
        preds = load_json(RESULTS / "preds" / f"{src}.json")
        by: dict[int, list] = {}
        for p in preds:
            if p["score"] >= min(CONFS):
                by.setdefault(p["image_id"], []).append(p)
        variants = {src: {}, f"{src}+sam": {}} if seg else {src: {}}
        for n, iid in enumerate(ids):
            im = test.images[iid]
            h, w = im["height"], im["width"]
            ps = sorted(by.get(iid, []), key=lambda p: -p["score"])[: args.max_per_image]
            variants[src][iid] = ps
            if seg:
                from app.services.proposals import sam_refine

                ref = []
                for p in ps:
                    r = sam_refine(seg, f"pq{iid}", test.path(iid), p["segmentation"], p["bbox"], h, w)
                    ref.append({**p, "segmentation": r[0], "bbox": r[1], "refined": True} if r else {**p, "refined": False})
                variants[f"{src}+sam"][iid] = ref
            if n % 25 == 0:
                print(f"{src}: {n + 1}/{len(ids)}")
        for name, per_img in variants.items():
            rows = []
            for conf in CONFS:
                n_gt = n_match = n85 = n90 = n_cls = n_shown = n_ref = 0
                ious = []
                for iid in ids:
                    im = test.images[iid]
                    h, w = im["height"], im["width"]
                    gts = test.anns[iid]
                    ps = [p for p in per_img.get(iid, []) if p["score"] >= conf]
                    n_gt += len(gts)
                    n_shown += len(ps)
                    n_ref += sum(1 for p in ps if p.get("refined"))
                    if not ps or not gts:
                        continue
                    gm = [polygons_to_mask(a["segmentation"], h, w) for a in gts]
                    pm = [polygons_to_mask(p["segmentation"] or box_ring(p["bbox"]), h, w) for p in ps]
                    iou = np.array([[mask_iou(a, b) for b in gm] for a in pm])
                    r, c = linear_sum_assignment(-iou)
                    for i, j in zip(r, c):
                        if iou[i, j] >= 0.5:
                            n_match += 1
                            ious.append(float(iou[i, j]))
                            n85 += iou[i, j] >= 0.85
                            n90 += iou[i, j] >= 0.90
                            n_cls += ps[i]["category_id"] == gts[j]["category_id"]
                rows.append({
                    "conf": conf,
                    "recall50": n_match / max(1, n_gt),
                    "accept_ready85": n85 / max(1, n_gt),
                    "accept_ready90": n90 / max(1, n_gt),
                    "class_correct": n_cls / max(1, n_match),
                    "mean_iou_matched": statistics.fmean(ious) if ious else None,
                    "shown_per_image": n_shown / max(1, len(ids)),
                    "share_refined": (n_ref / n_shown) if n_shown and name.endswith("+sam") else None,
                })
            out[name] = rows
    save_json(out, RESULTS / "proposal_quality.json")
    for name, rows in out.items():
        print(f"\n{name}")
        print(f"  {'conf':>5} {'recall@.5':>9} {'ready@.85':>9} {'ready@.90':>9} {'class ok':>8} {'mIoU':>6} {'shown/img':>9} {'refined':>8}")
        for r in rows:
            miou = f"{r['mean_iou_matched']:.3f}" if r["mean_iou_matched"] is not None else "  -  "
            ref = f"{r['share_refined']:.0%}" if r["share_refined"] is not None else "-"
            print(f"  {r['conf']:>5.2f} {r['recall50']:>9.1%} {r['accept_ready85']:>9.1%} {r['accept_ready90']:>9.1%} "
                  f"{r['class_correct']:>8.1%} {miou:>6} {r['shown_per_image']:>9.1f} {ref:>8}")


if __name__ == "__main__":
    main()
