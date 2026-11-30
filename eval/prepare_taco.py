from __future__ import annotations

import argparse
import random
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, save_json, load_json  # noqa: E402

ZENODO_URL = "https://zenodo.org/records/3587843/files/TACO.zip?download=1"  # TACO v1.0, CC BY 4.0

# our class -> TACO supercategory (exact names from TACO's taxonomy, matched case-insensitively)
CLASS_MAP = {
    "bottle": "Bottle",
    "bottle cap": "Bottle cap",
    "can": "Can",
    "carton": "Carton",
    "cigarette": "Cigarette",
    "plastic bag & wrapper": "Plastic bag & wrapper",
}
PROMPTS = {
    "bottle": "plastic or glass bottle",
    "bottle cap": "bottle cap",
    "can": "drink can",
    "carton": "drink carton or paper box",
    "cigarette": "cigarette butt",
    "plastic bag & wrapper": "plastic bag or snack wrapper",
}


def download(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    z = dest / "TACO.zip"
    if not z.exists():
        print(f"downloading {ZENODO_URL} -> {z} (2.7 GB)")
        urllib.request.urlretrieve(ZENODO_URL, z)
    out = dest / "TACO"
    if not out.exists():
        with zipfile.ZipFile(z) as zf:
            zf.extractall(out)
    return out


def find_annotations(root: Path) -> Path:
    cands = [p for p in root.rglob("annotations.json") if "unofficial" not in p.name]
    if not cands:
        sys.exit(f"annotations.json not found under {root}")
    return sorted(cands, key=lambda p: len(p.parts))[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--taco-dir", type=Path)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", type=Path, default=DATA)
    ap.add_argument("--max-side", type=int, default=2048)
    ap.add_argument("--test-size", type=int, default=150)
    ap.add_argument("--annotate-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.download:
        root = download(args.out.parent / "raw")
    elif args.taco_dir:
        root = args.taco_dir
    else:
        sys.exit("give --taco-dir or --download")
    ann_path = find_annotations(root)
    base = ann_path.parent
    taco = load_json(ann_path)
    print(f"TACO: {len(taco['images'])} images, {len(taco['annotations'])} annotations ({ann_path})")

    supers = {c["id"]: c["supercategory"].strip().lower() for c in taco["categories"]}
    available = sorted(set(supers.values()))
    want = {v.lower(): i + 1 for i, v in enumerate(CLASS_MAP.values())}
    missing = [k for k in want if k not in available]
    if missing:
        sys.exit(f"supercategories not found: {missing}\navailable: {available}")
    cat_map = {cid: want[s] for cid, s in supers.items() if s in want}

    anns_by_img: dict[int, list] = {}
    for a in taco["annotations"]:
        if a["category_id"] in cat_map:
            anns_by_img.setdefault(a["image_id"], []).append(a)
    images = [im for im in taco["images"] if im["id"] in anns_by_img]
    print(f"{len(images)} images contain at least one of {list(CLASS_MAP)}")

    out_img = args.out / "images"
    out_img.mkdir(parents=True, exist_ok=True)
    new_images, new_anns = [], []
    aid = 1
    rotated_mismatch = 0
    for k, im in enumerate(images):
        src = base / im["file_name"]
        if not src.exists():
            print(f"  missing {src}, skipped")
            continue
        name = im["file_name"].replace("/", "_").replace("\\", "_")
        name = str(Path(name).with_suffix(".jpg"))
        with Image.open(src) as pil:
            raw_size = pil.size
            pil = ImageOps.exif_transpose(pil).convert("RGB")
            w, h = pil.size
            # TACO labels are in the EXIF-corrected frame; check that, so a silent 90 degree error can't slip in.
            if (w, h) != (im["width"], im["height"]):
                if (h, w) == (im["width"], im["height"]) and raw_size == (im["width"], im["height"]):
                    pil = Image.open(src).convert("RGB")  # labels were made on the raw pixels
                    w, h = pil.size
                    rotated_mismatch += 1
                else:
                    print(f"  size mismatch for {name}: image {w}x{h}, labels {im['width']}x{im['height']}; skipped")
                    continue
            s = min(1.0, args.max_side / max(w, h))
            if s < 1:
                pil = pil.resize((round(w * s), round(h * s)), Image.LANCZOS)
            pil.save(out_img / name, quality=95)
        nw, nh = pil.size
        new_images.append({"id": im["id"], "file_name": name, "width": nw, "height": nh})
        for a in anns_by_img[im["id"]]:
            seg = a.get("segmentation")
            if not isinstance(seg, list):
                continue  # TACO uses polygons; skip anything else
            seg = [[v * s for v in ring] for ring in seg if len(ring) >= 6]
            if not seg:
                continue
            x, y, bw, bh = (v * s for v in a["bbox"])
            new_anns.append({"id": aid, "image_id": im["id"], "category_id": cat_map[a["category_id"]],
                             "bbox": [x, y, bw, bh], "area": a.get("area", bw * bh) * s * s,
                             "segmentation": seg, "iscrowd": 0})
            aid += 1
        if k % 100 == 0:
            print(f"  {k}/{len(images)}")
    if rotated_mismatch:
        print(f"note: {rotated_mismatch} images had labels on raw (un-rotated) pixels; kept raw orientation")

    cats = [{"id": i + 1, "name": n, "supercategory": "litter", "prompt": PROMPTS[n]} for i, n in enumerate(CLASS_MAP)]
    full = {"info": {"description": "TACO v1.0 subset (6 classes), CC BY 4.0, Proenca & Simoes 2020"},
            "licenses": [{"name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/"}],
            "images": new_images, "annotations": new_anns, "categories": cats}

    ids = sorted(im["id"] for im in new_images)
    random.Random(args.seed).shuffle(ids)
    test_ids = set(ids[: args.test_size])
    pool_ids = ids[args.test_size:]
    annotate_ids = set(pool_ids[: args.annotate_size])

    def sub(keep):
        return {**full, "images": [i for i in new_images if i["id"] in keep],
                "annotations": [a for a in new_anns if a["image_id"] in keep]}

    save_json(full, args.out / "all.json")
    save_json(sub(test_ids), args.out / "test.json")
    save_json(sub(set(pool_ids)), args.out / "pool.json")
    save_json(sub(annotate_ids), args.out / "annotate_gt.json")

    with zipfile.ZipFile(args.out / "annotate_upload.zip", "w") as zf:
        for im in new_images:
            if im["id"] in annotate_ids:
                zf.write(out_img / im["file_name"], im["file_name"])

    cnt = Counter(cats[a["category_id"] - 1]["name"] for a in new_anns)
    print(f"done: test={len(test_ids)} pool={len(pool_ids)} annotate={len(annotate_ids)} images")
    print("instances per class:", dict(cnt))
    print(f"upload {args.out / 'annotate_upload.zip'} into a LabelLoop project to create the submitted dataset")


if __name__ == "__main__":
    main()
