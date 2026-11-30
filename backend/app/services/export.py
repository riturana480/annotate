"""Exporters: COCO (instance segmentation), YOLO (segment or detect) and Pascal VOC (detection).

Each export is a self-contained zip with the images, so the dataset can be used without the app.
"""
from __future__ import annotations

import json
import random
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import Image, Project
from ..geometry import polygon_area

FORMATS = ("coco", "yolo-seg", "yolo-det", "voc")


def _images(project: Project, include_unfinished: bool) -> list[Image]:
    imgs = [i for i in project.images if include_unfinished or i.status == "done"]
    return sorted(imgs, key=lambda i: i.id)


def _export_names(images: list[Image]) -> dict[int, str]:
    """Keep original file names when unique (nicer for the user); prefix the id on collisions."""
    names: dict[int, str] = {}
    seen: set[str] = set()
    for im in images:
        base = Path(im.filename).name
        stem, ext = Path(base).stem, Path(im.path).suffix
        name = f"{stem}{ext}"
        if name.lower() in seen:
            name = f"{im.id:06d}_{stem}{ext}"
        seen.add(name.lower())
        names[im.id] = name
    return names


def build_coco(project: Project, images: list[Image], names: dict[int, str]) -> dict:
    cats = [{"id": i + 1, "name": c.name, "supercategory": "object"} for i, c in enumerate(project.classes)]
    cat_of = {c.id: i + 1 for i, c in enumerate(project.classes)}
    out_imgs, anns = [], []
    aid = 1
    for im in images:
        out_imgs.append({"id": im.id, "file_name": names[im.id], "width": im.width, "height": im.height})
        for a in im.annotations:
            seg = [r for r in (a.polygons or []) if len(r) >= 6]
            area = polygon_area(seg) if seg else float(a.bbox[2] * a.bbox[3])
            anns.append(
                {
                    "id": aid,
                    "image_id": im.id,
                    "category_id": cat_of[a.class_id],
                    "bbox": [round(float(v), 2) for v in a.bbox],
                    "area": round(area, 2),
                    "segmentation": [[round(float(v), 2) for v in r] for r in seg],
                    "iscrowd": 0,
                    "attributes": {"source": a.source, "unchanged_proposal": bool(a.unchanged)},
                }
            )
            aid += 1
    return {
        "info": {
            "description": f"{project.name} - exported from LabelLoop",
            "date_created": datetime.now(timezone.utc).isoformat(),
            "version": "1.0",
        },
        "licenses": [],
        "images": out_imgs,
        "annotations": anns,
        "categories": cats,
    }


def write_yolo(
    root: Path,
    project: Project,
    images: list[Image],
    names: dict[int, str],
    task: str,
    val_fraction: float,
    seed: int = 0,
    copy_images: bool = True,
    val_ids: set[int] | None = None,
    class_names: list[str] | None = None,
) -> Path:
    """Write a YOLO dataset (train/val split) and return the data.yaml path. Also used by the trainer.

    val_ids forces an explicit split (the trainer uses a stable hash split so an image never moves
    between train and val across active-learning rounds)."""
    idx = {c.id: i for i, c in enumerate(project.classes)}
    ims = list(images)
    if val_ids is not None:
        splits = {"val": [i for i in ims if i.id in val_ids], "train": [i for i in ims if i.id not in val_ids]}
    else:
        random.Random(seed).shuffle(ims)
        n = max(1, int(round(len(ims) * val_fraction))) if len(ims) > 1 and val_fraction > 0 else 0
        splits = {"val": ims[:n], "train": ims[n:]}
    n_val = len(splits["val"])
    for split, items in splits.items():
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for im in items:
            dst = root / "images" / split / names[im.id]
            if copy_images:
                shutil.copy2(im.path, dst)
            else:
                try:
                    dst.symlink_to(Path(im.path).resolve())
                except OSError:
                    shutil.copy2(im.path, dst)
            lines = []
            for a in im.annotations:
                c = idx[a.class_id]
                if task == "segment":
                    rings = [r for r in (a.polygons or []) if len(r) >= 6]
                    if not rings:  # box-only annotation -> rectangle polygon
                        x, y, w, h = a.bbox
                        rings = [[x, y, x + w, y, x + w, y + h, x, y + h]]
                    ring = max(rings, key=lambda r: polygon_area([r]))  # YOLO-seg: one ring per object
                    coords = []
                    for k in range(0, len(ring), 2):
                        coords += [min(max(ring[k] / im.width, 0), 1), min(max(ring[k + 1] / im.height, 0), 1)]
                    lines.append(f"{c} " + " ".join(f"{v:.6f}" for v in coords))
                else:
                    x, y, w, h = a.bbox
                    cx, cy = (x + w / 2) / im.width, (y + h / 2) / im.height
                    lines.append(f"{c} {cx:.6f} {cy:.6f} {w / im.width:.6f} {h / im.height:.6f}")
            (root / "labels" / split / (Path(names[im.id]).stem + ".txt")).write_text("\n".join(lines))
    yaml_lines = [f"path: {root.resolve()}", "train: images/train", "val: images/val" if n_val else "val: images/train", "names:"]
    yaml_lines += [f"  {i}: {json.dumps(n)}" for i, n in enumerate(class_names or [c.name for c in project.classes])]
    data_yaml = root / "data.yaml"
    data_yaml.write_text("\n".join(yaml_lines) + "\n")
    return data_yaml


def _voc_xml(im: Image, name: str, project: Project) -> str:
    cls = {c.id: c.name for c in project.classes}
    objs = []
    for a in im.annotations:
        x, y, w, h = a.bbox
        objs.append(
            f"""  <object>
    <name>{escape(cls[a.class_id])}</name>
    <pose>Unspecified</pose>
    <truncated>0</truncated>
    <difficult>0</difficult>
    <bndbox>
      <xmin>{int(round(x)) + 1}</xmin>
      <ymin>{int(round(y)) + 1}</ymin>
      <xmax>{int(round(x + w))}</xmax>
      <ymax>{int(round(y + h))}</ymax>
    </bndbox>
  </object>"""
        )
    return f"""<annotation>
  <folder>JPEGImages</folder>
  <filename>{escape(name)}</filename>
  <size>
    <width>{im.width}</width>
    <height>{im.height}</height>
    <depth>3</depth>
  </size>
  <segmented>0</segmented>
{chr(10).join(objs)}
</annotation>
"""


def export_project(db: Session, project: Project, fmt: str, include_unfinished: bool = False, val_fraction: float = 0.2) -> Path:
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}")
    s = get_settings()
    images = _images(project, include_unfinished)
    names = _export_names(images)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in project.name)[:40] or "project"
    work = s.exports_dir / f"{safe}-{fmt}-{stamp}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    if fmt == "coco":
        (work / "images").mkdir()
        for im in images:
            shutil.copy2(im.path, work / "images" / names[im.id])
        (work / "annotations.json").write_text(json.dumps(build_coco(project, images, names)))
    elif fmt in ("yolo-seg", "yolo-det"):
        write_yolo(work, project, images, names, "segment" if fmt == "yolo-seg" else "detect", val_fraction)
    else:  # voc
        (work / "JPEGImages").mkdir()
        (work / "Annotations").mkdir()
        (work / "ImageSets" / "Main").mkdir(parents=True)
        for im in images:
            shutil.copy2(im.path, work / "JPEGImages" / names[im.id])
            (work / "Annotations" / (Path(names[im.id]).stem + ".xml")).write_text(_voc_xml(im, names[im.id], project))
        (work / "ImageSets" / "Main" / "default.txt").write_text("\n".join(Path(n).stem for n in names.values()))
        (work / "labels.txt").write_text("\n".join(c.name for c in project.classes))

    zpath = work.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(work.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(work))
    shutil.rmtree(work)
    return zpath
