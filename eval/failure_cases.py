from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RESULTS, Coco, load_json, save_json  # noqa: E402

from app.geometry import mask_iou, polygons_to_mask  # noqa: E402

GREEN, YELLOW, RED = (60, 180, 75), (48, 194, 242), (69, 69, 214)  # BGR


def dashed(img, ring, color, thick):
    pts = np.asarray(ring, np.float32).reshape(-1, 2)
    for a, b in zip(pts, np.roll(pts, -1, 0)):
        d = float(np.linalg.norm(b - a))
        n = max(1, int(d // 10))
        for k in range(0, n, 2):
            p = a + (b - a) * (k / n)
            q = a + (b - a) * (min(k + 1, n) / n)
            cv2.line(img, tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)), color, thick, cv2.LINE_AA)


def crop(img, bbox, margin=0.6, size=360):
    h, w = img.shape[:2]
    x, y, bw, bh = bbox
    m = max(bw, bh) * margin + 20
    x0, y0 = int(max(0, x - m)), int(max(0, y - m))
    x1, y1 = int(min(w, x + bw + m)), int(min(h, y + bh + m))
    c = img[y0:y1, x0:x1]
    s = size / max(c.shape[:2])
    return cv2.resize(c, (int(c.shape[1] * s), int(c.shape[0] * s)))


def size_bucket(area):
    return "small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--per-kind", type=int, default=8)
    args = ap.parse_args()

    test = Coco.load(DATA / "test.json", DATA / "images")
    preds = [p for p in load_json(RESULTS / "preds" / f"{args.source}.json") if p["score"] >= args.conf]
    by_img: dict[int, list] = {}
    for p in preds:
        by_img.setdefault(p["image_id"], []).append(p)
    names = {c["id"]: c["name"] for c in test.cats}
    K = len(test.cat_ids)
    confusion = np.zeros((K + 1, K + 1), int)  # rows GT class (+missed col), cols predicted class (+background row)
    idx = {cid: i for i, cid in enumerate(test.cat_ids)}
    stats = {"size": {b: [0, 0] for b in ("small", "medium", "large")}, "class": {n: [0, 0] for n in names.values()}}
    examples = {"missed": [], "false_positive": [], "poor_outline": [], "wrong_class": []}

    from scipy.optimize import linear_sum_assignment

    for iid, im in test.images.items():
        h, w = im["height"], im["width"]
        gts = test.anns[iid]
        ps = by_img.get(iid, [])
        gm = [polygons_to_mask(a["segmentation"], h, w) for a in gts]
        pm = [polygons_to_mask(p["segmentation"] or [], h, w) if p["segmentation"] else np.zeros((h, w), bool) for p in ps]
        iou = np.array([[mask_iou(a, b) for b in gm] for a in pm]).reshape(len(ps), len(gts))
        matched_g, matched_p = {}, set()
        if iou.size:
            r, c = linear_sum_assignment(-iou)
            for i, j in zip(r, c):
                if iou[i, j] >= 0.5:
                    matched_g[j] = i
                    matched_p.add(i)
        for j, a in enumerate(gts):
            area = float(gm[j].sum())
            ok = j in matched_g and ps[matched_g[j]]["category_id"] == a["category_id"]
            stats["size"][size_bucket(area)][0] += ok
            stats["size"][size_bucket(area)][1] += 1
            stats["class"][names[a["category_id"]]][0] += ok
            stats["class"][names[a["category_id"]]][1] += 1
            if j not in matched_g:
                confusion[idx[a["category_id"]], K] += 1
                examples["missed"].append((area, iid, a, None))
            else:
                p = ps[matched_g[j]]
                confusion[idx[a["category_id"]], idx[p["category_id"]]] += 1
                if p["category_id"] != a["category_id"]:
                    examples["wrong_class"].append((p["score"], iid, a, p))
                elif iou[matched_g[j], j] < 0.75:
                    examples["poor_outline"].append((-iou[matched_g[j], j], iid, a, p))
        for i, p in enumerate(ps):
            if i not in matched_p:
                confusion[K, idx[p["category_id"]]] += 1
                examples["false_positive"].append((p["score"], iid, None, p))

    out = RESULTS / "failures" / args.source
    out.mkdir(parents=True, exist_ok=True)
    md = [f"# Failure cases: {args.source} (suggestions with confidence >= {args.conf})", "",
          "Ground truth solid green, model output dashed yellow.", ""]
    order = {"missed": lambda t: -t[0], "false_positive": lambda t: -t[0], "poor_outline": lambda t: t[0], "wrong_class": lambda t: -t[0]}
    for kind, items in examples.items():
        items.sort(key=order[kind])
        md += [f"## {kind.replace('_', ' ').capitalize()} ({len(items)})", ""]
        for k, (_, iid, a, p) in enumerate(items[: args.per_kind]):
            img = cv2.imread(test.path(iid))
            if a is not None:
                for r in a["segmentation"]:
                    cv2.polylines(img, [np.round(np.asarray(r).reshape(-1, 2)).astype(np.int32)], True, GREEN, 3, cv2.LINE_AA)
            if p is not None:
                for r in (p["segmentation"] or []):
                    dashed(img, r, YELLOW, 3)
            bbox = (a or p)["bbox"]
            label = (f"GT {names[a['category_id']]}" if a else "") + (f" | pred {names[p['category_id']]} {p['score']:.2f}" if p else "")
            c = crop(img, bbox)
            cv2.rectangle(c, (0, 0), (c.shape[1], 24), (30, 30, 30), -1)
            cv2.putText(c, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            f = f"{kind}_{k:02d}.jpg"
            cv2.imwrite(str(out / f), c)
            md.append(f"![{label}]({f}) ")
        md.append("")
    recall = {k: {b: (v[0] / v[1] if v[1] else None, v[1]) for b, v in d.items()} for k, d in stats.items()}
    md += ["## Recall at IoU 0.5 (correct class)", "", "| group | recall | objects |", "|---|---|---|"]
    for k, d in recall.items():
        for b, (r, n) in d.items():
            md.append(f"| {k}: {b} | {'-' if r is None else f'{r:.2f}'} | {n} |")
    labels = [names[c] for c in test.cat_ids]
    md += ["", "## Confusion (rows: ground truth, columns: prediction)", "",
           "| | " + " | ".join(labels + ["missed"]) + " |", "|" + "---|" * (K + 2)]
    for i, row in enumerate(confusion):
        md.append(f"| {(labels + ['false positive'])[i]} | " + " | ".join(str(v) for v in row) + " |")
    (out / "README.md").write_text("\n".join(md))
    save_json({"recall": recall, "confusion": confusion.tolist(), "labels": labels,
               "counts": {k: len(v) for k, v in examples.items()}}, out / "stats.json")
    print(f"wrote {out / 'README.md'}")
    for k, d in recall.items():
        print(k, {b: (None if r is None else round(r, 3)) for b, (r, _) in d.items()})


if __name__ == "__main__":
    main()
