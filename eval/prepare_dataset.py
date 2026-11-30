"""Turn any segmentation dataset into the evaluation layout, so every eval script runs on a new domain.

The evaluation scripts read EVAL_DATA/{images/, test.json, pool.json} (COCO, categories carry a
"prompt"). TACO has its own script (prepare_taco.py); this one handles everything else:

  masks : a folder of images and a folder of mask images (same file stem, optional suffix).
          --instances : each object has its own grey value (e.g. Penn-Fudan PedMasks)
          default     : binary masks; every connected region is one object (e.g. Kvasir-SEG)
  coco  : an existing COCO instance-segmentation file with polygon annotations.

Examples (Windows PowerShell uses the same arguments):

  # medical: Kvasir-SEG polyps (Jha et al., 2020)
  python eval/prepare_dataset.py masks --images kvasir-seg/Kvasir-SEG/images \
      --masks kvasir-seg/Kvasir-SEG/masks --class polyp --prompt "polyp" --out kvasir
  # street scenes: Penn-Fudan pedestrians (Wang et al., 2007)
  python eval/prepare_dataset.py masks --images PennFudanPed/PNGImages --masks PennFudanPed/PedMasks \
      --mask-suffix _mask --instances --class pedestrian --prompt "person | pedestrian" --out pennfudan --test-size 50
  # any COCO dataset, with prompts per class from a JSON file {"class": "prompt"}
  python eval/prepare_dataset.py coco --json annotations.json --images imgs/ --prompts prompts.json --out mydata

Then run any eval script with EVAL_DATA=eval/data/<out> and EVAL_RESULTS=eval/results_<out>.
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_json, save_json  # noqa: E402

from app.geometry import mask_to_polygons  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _save_image(src: Path, dst_dir: Path, max_side: int) -> tuple[str, int, int, float]:
    """Copy as EXIF-corrected 8-bit RGB JPEG, capped at max_side; returns (name, w, h, scale)."""
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        s = min(1.0, max_side / max(w, h))
        if s < 1:
            im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
        name = src.stem + ".jpg"
        im.save(dst_dir / name, quality=95)
        return name, im.size[0], im.size[1], s


def _objects_from_mask(mask_path: Path, size: tuple[int, int], instances: bool, min_area: int):
    m = Image.open(mask_path)
    if m.size != size:
        m = m.resize(size, Image.NEAREST)
    a = np.asarray(m.convert("L") if not instances else m)
    if a.ndim == 3:
        a = a[..., 0]
    if instances:
        for v in sorted(set(np.unique(a).tolist()) - {0}):
            yield a == v
    else:
        import cv2

        binary = (a > 127).astype(np.uint8)
        n, lab = cv2.connectedComponents(binary)
        for v in range(1, n):
            comp = lab == v
            if comp.sum() >= min_area:
                yield comp


def from_masks(args) -> dict:
    out_img = args.out_dir / "images"
    out_img.mkdir(parents=True, exist_ok=True)
    masks = {}
    for p in Path(args.masks).iterdir():
        if p.suffix.lower() in IMG_EXT:
            stem = p.stem[: -len(args.mask_suffix)] if args.mask_suffix and p.stem.endswith(args.mask_suffix) else p.stem
            masks[stem] = p
    images, anns, aid = [], [], 1
    srcs = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMG_EXT)
    for k, src in enumerate(srcs):
        if src.stem not in masks:
            continue
        name, w, h, _ = _save_image(src, out_img, args.max_side)
        iid = len(images) + 1
        images.append({"id": iid, "file_name": name, "width": w, "height": h})
        for obj in _objects_from_mask(masks[src.stem], (w, h), args.instances, args.min_area):
            rings = mask_to_polygons(obj.astype(np.uint8), min_area_frac=0.0)
            rings = [r for r in rings if len(r) >= 6]
            if not rings:
                continue
            ys, xs = np.nonzero(obj)
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            anns.append({"id": aid, "image_id": iid, "category_id": 1, "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                         "area": float(obj.sum()), "segmentation": rings, "iscrowd": 0})
            aid += 1
        if k % 100 == 0:
            print(f"  {k}/{len(srcs)}")
    cats = [{"id": 1, "name": args.class_name, "supercategory": args.out, "prompt": args.prompt or args.class_name}]
    return {"images": images, "annotations": anns, "categories": cats}


def from_coco(args) -> dict:
    d = load_json(args.json)
    prompts = load_json(args.prompts) if args.prompts else {}
    out_img = args.out_dir / "images"
    out_img.mkdir(parents=True, exist_ok=True)
    cat_ids = sorted(c["id"] for c in d["categories"])
    remap = {cid: i + 1 for i, cid in enumerate(cat_ids)}
    cats = [{"id": remap[c["id"]], "name": c["name"], "supercategory": c.get("supercategory", ""),
             "prompt": prompts.get(c["name"], c["name"])} for c in sorted(d["categories"], key=lambda c: c["id"])]
    by_img: dict[int, list] = {}
    for a in d["annotations"]:
        if isinstance(a.get("segmentation"), list) and a["segmentation"] and not a.get("iscrowd"):
            by_img.setdefault(a["image_id"], []).append(a)
    images, anns, aid = [], [], 1
    for im in d["images"]:
        if im["id"] not in by_img:
            continue
        src = Path(args.images) / im["file_name"]
        if not src.exists():
            continue
        with Image.open(src) as pil:
            raw = pil.size
            exif_size = ImageOps.exif_transpose(pil).size
        if exif_size != (im["width"], im["height"]) and raw == (im["width"], im["height"]):
            print(f"  {src.name}: labels on raw pixels, EXIF rotation ignored")
        name, w, h, s = _save_image(src, out_img, args.max_side)
        images.append({"id": im["id"], "file_name": name, "width": w, "height": h})
        for a in by_img[im["id"]]:
            seg = [[v * s for v in ring] for ring in a["segmentation"] if len(ring) >= 6]
            if seg:
                x, y, bw, bh = (v * s for v in a["bbox"])
                anns.append({"id": aid, "image_id": im["id"], "category_id": remap[a["category_id"]], "bbox": [x, y, bw, bh],
                             "area": a.get("area", bw * bh) * s * s, "segmentation": seg, "iscrowd": 0})
                aid += 1
    return {"images": images, "annotations": anns, "categories": cats}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="kind", required=True)
    m = sub.add_parser("masks")
    m.add_argument("--images", required=True)
    m.add_argument("--masks", required=True)
    m.add_argument("--mask-suffix", default="", help="e.g. _mask when masks are named <stem>_mask.png")
    m.add_argument("--instances", action="store_true", help="mask grey values are instance ids")
    m.add_argument("--min-area", type=int, default=64, help="drop binary-mask regions smaller than this (pixels)")
    m.add_argument("--class", dest="class_name", required=True)
    m.add_argument("--prompt", default="")
    c = sub.add_parser("coco")
    c.add_argument("--json", required=True)
    c.add_argument("--images", required=True)
    c.add_argument("--prompts", help="JSON {class name: prompt}")
    for p in (m, c):
        p.add_argument("--out", required=True, help="dataset name: writes eval/data/<out>/")
        p.add_argument("--test-size", type=int, default=150)
        p.add_argument("--max-side", type=int, default=2048)
        p.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out_dir = ROOT / "eval" / "data" / args.out
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    full = from_masks(args) if args.kind == "masks" else from_coco(args)
    if not full["images"]:
        sys.exit("no images with labels found - check the folders and --mask-suffix")
    ids = sorted(im["id"] for im in full["images"])
    random.Random(args.seed).shuffle(ids)
    test_ids = set(ids[: args.test_size])

    def subset(keep):
        return {**full, "images": [i for i in full["images"] if i["id"] in keep],
                "annotations": [a for a in full["annotations"] if a["image_id"] in keep]}

    save_json(full, args.out_dir / "all.json")
    save_json(subset(test_ids), args.out_dir / "test.json")
    save_json(subset(set(ids) - test_ids), args.out_dir / "pool.json")
    n_obj = len(full["annotations"])
    print(f"{len(full['images'])} images, {n_obj} objects, classes {[c['name'] for c in full['categories']]}")
    print(f"test {len(test_ids)} / pool {len(ids) - len(test_ids)} images -> {args.out_dir}")


if __name__ == "__main__":
    main()
