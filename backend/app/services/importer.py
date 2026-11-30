"""Import already-labelled datasets, so a project can start from existing annotations.

A .zip that contains labels as well as images is recognised automatically:

- COCO: any .json file with "images" and "annotations" (polygon or box annotations). This is what
  LabelLoop, CVAT, Label Studio and Roboflow export.
- YOLO (segment or detect): a data.yaml / dataset.yaml with class names, plus labels/*.txt next to
  images/ (one line per object: class x y w h, or class x1 y1 x2 y2 ... normalised to 0-1).

Classes are matched to the project's classes by name (case-insensitive); unknown ones are added.
Images with imported labels are marked as labelled and their annotations get source "imported", so
the effort statistics never count them as work done in the app.
"""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePosixPath


@dataclass
class ParsedLabels:
    names: list[str]
    # image basename -> list of (class name, polygons [[x0,y0,...]] in pixels or None, bbox xywh in pixels or None,
    # normalised: bool)
    objects: dict[str, list[tuple[str, list | None, list | None, bool]]] = field(default_factory=dict)
    sizes: dict[str, tuple[int, int]] = field(default_factory=dict)  # COCO image sizes, to check orientation
    format: str = ""


def _base(name: str) -> str:
    return PurePosixPath(name.replace("\\", "/")).name


def parse_zip_labels(data: bytes) -> ParsedLabels | None:
    """Return the labels found in a zip, or None if it only contains images."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        return None
    files = [i for i in zf.infolist() if not i.is_dir() and "__MACOSX" not in i.filename]
    for info in files:
        if info.filename.lower().endswith(".json"):
            try:
                d = json.loads(zf.read(info))
            except (ValueError, UnicodeDecodeError):
                continue
            if isinstance(d, dict) and isinstance(d.get("images"), list) and isinstance(d.get("annotations"), list):
                return _from_coco(d)
    yamls = [i for i in files if PurePosixPath(i.filename).name.lower() in ("data.yaml", "dataset.yaml", "data.yml")]
    if yamls:
        return _from_yolo(zf, files, zf.read(yamls[0]))
    return None


def _from_coco(d: dict) -> ParsedLabels:
    cats = {c["id"]: str(c["name"]) for c in d.get("categories", [])}
    imgs = {im["id"]: im for im in d["images"]}
    out = ParsedLabels(names=[cats[k] for k in sorted(cats)], format="coco")
    for im in imgs.values():
        out.sizes[_base(im["file_name"])] = (int(im.get("width", 0)), int(im.get("height", 0)))
    for a in d["annotations"]:
        im = imgs.get(a.get("image_id"))
        if im is None or a.get("category_id") not in cats or a.get("iscrowd"):
            continue
        seg = a.get("segmentation")
        polys = [list(map(float, r)) for r in seg if len(r) >= 6] if isinstance(seg, list) else None
        bbox = list(map(float, a["bbox"])) if a.get("bbox") else None
        out.objects.setdefault(_base(im["file_name"]), []).append((cats[a["category_id"]], polys or None, bbox, False))
    return out


def _yaml_names(raw: bytes) -> list[str]:
    import yaml

    d = yaml.safe_load(raw) or {}
    names = d.get("names", [])
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=int)]
    return [str(n) for n in names]


def _from_yolo(zf: zipfile.ZipFile, files, yaml_raw: bytes) -> ParsedLabels:
    names = _yaml_names(yaml_raw)
    out = ParsedLabels(names=names, format="yolo")
    for info in files:
        p = PurePosixPath(info.filename.replace("\\", "/"))
        if p.suffix.lower() != ".txt" or "labels" not in p.parts:
            continue
        objs = []
        for line in zf.read(info).decode("utf-8", "ignore").splitlines():
            v = line.split()
            if len(v) < 5:
                continue
            ci = int(float(v[0]))
            if not 0 <= ci < len(names):
                continue
            nums = list(map(float, v[1:]))
            if len(nums) == 4:  # detection: cx cy w h
                cx, cy, w, h = nums
                objs.append((names[ci], None, [cx - w / 2, cy - h / 2, w, h], True))
            elif len(nums) >= 6:  # segmentation polygon
                objs.append((names[ci], [nums[: len(nums) // 2 * 2]], None, True))
        out.objects[p.stem] = objs  # matched to images by file stem
    return out
