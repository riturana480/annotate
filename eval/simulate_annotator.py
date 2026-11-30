"""Simulated annotator: how many actions does each object cost, manually vs. with LabelLoop's assistance?

This is the reproducible half of the effort evidence (the user study is the other half). For every
ground-truth object in the held-out test split we compute the cheapest action sequence that reaches a
target mask IoU (tau = 0.85 and 0.90) under four workflows:

  manual polygon   vertices a perfect annotator needs: the fewest Douglas-Peucker vertices of the
                   GT contour reaching tau (a lower bound, i.e. favourable to the manual baseline) + 1
                   class selection
  manual box       2 corner actions + 1 class selection (box-only datasets)
  click (SAM)      interactive segmentation from scratch, standard robot-user protocol (Xu et al. 2016;
                   Sofiiuk et al. 2022): each click goes to the interior point of the largest error
                   region, positive for missed pixels and negative for extra pixels. NoC@tau = clicks
                   until IoU >= tau (max 20; a failure falls back to a manual polygon)
  assisted         the full LabelLoop flow with proposals from a given model (zero-shot or learner):
                   good proposal -> 1 accept; poor proposal -> the cheaper of 1 refine + corrective SAM
                   clicks, or ignoring it and clicking the object from scratch;
                   wrong class -> +1; missed object -> click (SAM) cost; false positives cost one
                   delete each if the annotator used "accept all". Per image we take the cheaper of
                   "accept one by one" and "accept all, then delete false positives".

Usage
  python eval/simulate_annotator.py --sources zeroshot_yoloe-26l-seg learner_uncertainty_s0_n200
  python eval/simulate_annotator.py --segmenter grabcut --limit 10   # CPU smoke test
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RESULTS, Coco, load_json, save_json  # noqa: E402

from app.geometry import mask_iou, polygons_to_mask, simplify_ring_to_iou  # noqa: E402

MAX_CLICKS = 20


def next_click(gt: np.ndarray, pred: np.ndarray | None) -> tuple[tuple[float, float], int]:
    """Robot user: click the interior-most pixel of the largest error region."""
    fn = gt if pred is None else (gt & ~pred)
    fp = np.zeros_like(gt) if pred is None else (pred & ~gt)

    def deepest(m):
        if not m.any():
            return 0.0, None
        pad = np.pad(m.astype(np.uint8), 1)
        dt = cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
        y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
        return float(dt[y, x]), (float(x), float(y))

    dn, pn = deepest(fn)
    dp, pp = deepest(fp)
    if pn is None and pp is None:
        h, w = gt.shape
        return (w / 2, h / 2), 1
    return (pn, 1) if dn >= dp else (pp, 0)


class ClickSim:
    def __init__(self, segmenter):
        self.seg = segmenter

    def _mask(self, res, h, w):
        if res is None or not res.polygons:
            return np.zeros((h, w), bool)
        return polygons_to_mask(res.polygons, h, w)

    def run(self, key, path, gt, tau, box=None, max_clicks=MAX_CLICKS):
        """Returns (clicks or None if never reached tau, iou after each click [k=0 is the box-only result])."""
        h, w = gt.shape
        pred, ious = None, []
        if box is not None:
            pred = self._mask(self.seg.segment(key, path, None, None, box), h, w)
            ious.append(mask_iou(pred, gt))
            if ious[-1] >= tau:
                return 0, ious
        pts, lbs = [], []
        for k in range(max_clicks):
            p, l = next_click(gt, pred)
            pts.append(p)
            lbs.append(l)
            pred = self._mask(self.seg.segment(key, path, pts, lbs, box), h, w)
            ious.append(mask_iou(pred, gt))
            if ious[-1] >= tau:
                return k + 1, ious
        return None, ious


def hungarian(iou: np.ndarray, thr: float = 0.5):
    from scipy.optimize import linear_sum_assignment

    if iou.size == 0:
        return []
    r, c = linear_sum_assignment(-iou)
    return [(i, j) for i, j in zip(r, c) if iou[i, j] >= thr]


def manual_polygon_cost(gt_ann, h, w, tau) -> int:
    rings = [r for r in gt_ann["segmentation"] if len(r) >= 6]
    return sum(simplify_ring_to_iou(r, tau, h, w) for r in rings) + 1


def get_segmenter(name: str, zoom: bool = True):
    from common import device

    if name == "grabcut":
        from app.ml.lite import GrabCutSegmenter

        return GrabCutSegmenter()
    from app.ml.ultra import UltralyticsSAM

    return UltralyticsSAM(name, device(), zoom=zoom)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*", default=[], help="prediction files in results/preds (without .json)")
    ap.add_argument("--segmenter", default="sam2.1_b.pt")
    ap.add_argument("--taus", nargs="+", type=float, default=[0.85, 0.90])
    ap.add_argument("--conf", type=float, default=0.3, help="suggestion threshold shown in the UI")
    ap.add_argument("--no-zoom", action="store_true", help="disable zoom-in for small objects (ablation)")
    ap.add_argument("--sam-refine", action="store_true",
                    help="also simulate proposals sharpened by SAM (box prompt), as the app does by default")
    ap.add_argument("--limit", type=int, default=0, help="only the first N test images (smoke tests)")
    ap.add_argument("--data", type=Path, default=DATA / "test.json")
    ap.add_argument("--images", type=Path, default=DATA / "images")
    ap.add_argument("--out", type=Path, default=None, help="default: results/sim (or results/sim_nozoom)")
    args = ap.parse_args()

    if args.out is None:
        args.out = RESULTS / ("sim_nozoom" if args.no_zoom else "sim")
    test = Coco.load(args.data, args.images)
    img_ids = sorted(test.images)[: args.limit or None]
    sim = ClickSim(get_segmenter(args.segmenter, zoom=not args.no_zoom))
    preds = {s: load_json(RESULTS / "preds" / f"{s}.json") for s in args.sources}
    preds_by = {s: {} for s in preds}
    for s, rows in preds.items():
        for r in rows:
            if r["score"] >= args.conf:
                preds_by[s].setdefault(r["image_id"], []).append(r)

    rows, curves = [], {tau: [] for tau in args.taus}
    t0 = time.time()
    for n, iid in enumerate(img_ids):
        im = test.images[iid]
        h, w = im["height"], im["width"]
        path = test.path(iid)
        key = f"test{iid}"
        gts = test.anns[iid]
        gmasks = [polygons_to_mask(a["segmentation"], h, w) for a in gts]
        variants: dict[str, list] = {}
        for s in preds:
            props = preds_by[s].get(iid, [])
            variants[f"assisted:{s}"] = props
            if args.sam_refine:
                from app.services.proposals import sam_refine

                refined = []
                for p in props:
                    out = sam_refine(sim.seg, key, path, p["segmentation"], p["bbox"], h, w)
                    refined.append({**p, "segmentation": out[0], "bbox": out[1]} if out else p)
                variants[f"assisted:{s}+sam"] = refined
        for tau in args.taus:
            # baselines per object
            base = []
            for a, gm in zip(gts, gmasks):
                noc, ious = sim.run(key, path, gm, tau)
                curves[tau].append(ious + [ious[-1]] * (MAX_CLICKS - len(ious)) if ious else [0.0] * MAX_CLICKS)
                poly = manual_polygon_cost(a, h, w, tau)
                base.append({"poly": poly, "box": 3, "sam_noc": noc, "sam_cost": (noc + 1) if noc is not None else poly})
            for j, a in enumerate(gts):
                rows.append({"image_id": iid, "gt_id": a["id"], "class": test.names[test.cat_ids.index(a["category_id"])],
                             "area": float(gmasks[j].sum()), "tau": tau, "workflow": "manual_polygon", "actions": base[j]["poly"],
                             "outcome": "drawn"})
                rows.append({**rows[-1], "workflow": "manual_box", "actions": base[j]["box"]})
                rows.append({**rows[-1], "workflow": "click_sam", "actions": base[j]["sam_cost"], "noc": base[j]["sam_noc"],
                             "outcome": "clicked" if base[j]["sam_noc"] is not None else "fallback_polygon"})
            # assisted workflows
            for s, props in variants.items():
                pmasks = [polygons_to_mask(p["segmentation"] or [[p["bbox"][0], p["bbox"][1], p["bbox"][0] + p["bbox"][2], p["bbox"][1],
                                                                   p["bbox"][0] + p["bbox"][2], p["bbox"][1] + p["bbox"][3], p["bbox"][0], p["bbox"][1] + p["bbox"][3]]], h, w)
                          for p in props]
                iou = np.array([[mask_iou(pm, gm) for gm in gmasks] for pm in pmasks]) if props and gts else np.zeros((len(props), len(gts)))
                match = {j: i for i, j in hungarian(iou)}
                per_obj, n_fp = [], len(props) - len(match)
                for j, a in enumerate(gts):
                    if j in match:
                        i = match[j]
                        cls_fix = int(props[i]["category_id"] != a["category_id"])
                        if iou[i, j] >= tau:
                            cost, outcome, accept_all_cost = 1 + cls_fix, "accepted", cls_fix
                        else:
                            # A poor proposal: the annotator either refines it (R + corrective clicks, box as
                            # prompt) or ignores it and clicks the object from scratch - whichever is cheaper.
                            x, y, bw, bh = props[i]["bbox"]
                            noc, _ = sim.run(key, path, gmasks[j], tau, box=[x, y, x + bw, y + bh])
                            refine = (1 + noc + cls_fix) if noc is not None else float("inf")
                            cost = min(refine, base[j]["sam_cost"])
                            outcome = ("refined" if refine <= base[j]["sam_cost"] else
                                       "clicked_instead" if base[j]["sam_noc"] is not None else "fallback_polygon")
                            accept_all_cost = cost + 1  # also delete the accepted bad shape
                        per_obj.append((cost, accept_all_cost, outcome, float(iou[i, j])))
                    else:
                        c = base[j]["sam_cost"]
                        per_obj.append((c, c, "missed_clicked" if base[j]["sam_noc"] is not None else "missed_fallback", 0.0))
                one_by_one = sum(p[0] for p in per_obj)
                accept_all = (1 + n_fp + sum(p[1] for p in per_obj)) if props else one_by_one
                use_all = accept_all < one_by_one
                for j, a in enumerate(gts):
                    rows.append({"image_id": iid, "gt_id": a["id"], "class": test.names[test.cat_ids.index(a["category_id"])],
                                 "area": float(gmasks[j].sum()), "tau": tau, "workflow": s,
                                 "actions": per_obj[j][1] if use_all else per_obj[j][0], "outcome": per_obj[j][2],
                                 "proposal_iou": per_obj[j][3]})
                # false-positive deletions are charged to the image, spread evenly over its objects
                if use_all and n_fp and gts:
                    extra = (1 + n_fp) / len(gts)
                    for r in rows[-len(gts):]:
                        r["actions"] += extra
        if n % 10 == 0:
            print(f"{n + 1}/{len(img_ids)} images ({time.time() - t0:.0f}s)")

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "per_object.csv", "w", newline="") as f:
        cols = ["image_id", "gt_id", "class", "area", "tau", "workflow", "actions", "outcome", "noc", "proposal_iou"]
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in cols})

    summary = {"n_images": len(img_ids), "conf": args.conf, "segmenter": args.segmenter, "zoom": not args.no_zoom,
               "by_tau": {}}
    for tau in args.taus:
        rs = [r for r in rows if r["tau"] == tau]
        out = {}
        for wf in sorted({r["workflow"] for r in rs}):
            xs = [r for r in rs if r["workflow"] == wf]
            acts = [r["actions"] for r in xs]
            outcomes = {}
            for r in xs:
                outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
            out[wf] = {"n_objects": len(xs), "actions_per_object": statistics.fmean(acts),
                       "median_actions": statistics.median(acts), "outcomes": outcomes}
        mp = out["manual_polygon"]["actions_per_object"]
        for wf, v in out.items():
            v["saving_vs_manual_polygon"] = 1 - v["actions_per_object"] / mp
        nocs = [r["noc"] for r in rs if r["workflow"] == "click_sam"]
        out["click_sam"]["NoC"] = statistics.fmean([n if n is not None else MAX_CLICKS for n in nocs])
        out["click_sam"]["failure_rate"] = sum(n is None for n in nocs) / max(1, len(nocs))
        out["miou_at_k"] = np.mean(np.array(curves[tau]), axis=0).tolist() if curves[tau] else []
        summary["by_tau"][str(tau)] = out
    save_json(summary, args.out / "summary.json")
    for tau, out in summary["by_tau"].items():
        print(f"\nIoU target {tau}")
        for wf, v in out.items():
            if isinstance(v, dict):
                print(f"  {wf:45s} {v['actions_per_object']:6.2f} actions/object  ({v['saving_vs_manual_polygon']:.0%} fewer than manual polygon)")


if __name__ == "__main__":
    main()
