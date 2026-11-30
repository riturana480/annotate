"""Shared helpers for the evaluation scripts.

All scripts reuse the app's own geometry, metric and model code (backend/app), so the numbers in the
report come from the same implementation the user runs.
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("LL_DATA_DIR", str(ROOT / "eval" / ".appdata"))

# Absolute paths: Ultralytics puts a *relative* training `project` under its own runs/ folder, so a
# relative EVAL_RESULTS (e.g. "eval\results_kvasir") would send weights somewhere the scripts don't look.
DATA = Path(os.environ.get("EVAL_DATA", ROOT / "eval" / "data" / "taco6")).resolve()
RESULTS = Path(os.environ.get("EVAL_RESULTS", ROOT / "eval" / "results")).resolve()


def load_json(p: Path | str):
    return json.loads(Path(p).read_text())


def save_json(obj, p: Path | str) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=float))


class Coco:
    """Minimal in-memory COCO dataset view."""

    def __init__(self, d: dict, image_dir: Path):
        self.d = d
        self.image_dir = Path(image_dir)
        self.images = {im["id"]: im for im in d["images"]}
        self.cats = sorted(d["categories"], key=lambda c: c["id"])
        self.cat_ids = [c["id"] for c in self.cats]
        self.names = [c["name"] for c in self.cats]
        self.anns: dict[int, list[dict]] = {i: [] for i in self.images}
        for a in d["annotations"]:
            self.anns.setdefault(a["image_id"], []).append(a)

    @classmethod
    def load(cls, json_path: Path, image_dir: Path) -> "Coco":
        return cls(load_json(json_path), image_dir)

    def path(self, image_id: int) -> str:
        return str(self.image_dir / self.images[image_id]["file_name"])

    def subset(self, ids: Iterable[int]) -> "Coco":
        ids = set(ids)
        return Coco(
            {
                **self.d,
                "images": [im for im in self.d["images"] if im["id"] in ids],
                "annotations": [a for a in self.d["annotations"] if a["image_id"] in ids],
            },
            self.image_dir,
        )

    def gt_images(self):
        from app.services.metrics import GTImage

        return [
            GTImage(i, im["width"], im["height"],
                    [{"category_id": a["category_id"], "bbox": a["bbox"], "segmentation": a["segmentation"]} for a in self.anns[i]])
            for i, im in self.images.items()
        ]


def write_yolo_seg(coco: Coco, out: Path, val: Coco | None = None, names: list[str] | None = None) -> Path:
    """COCO -> Ultralytics YOLO-seg dataset (symlinked images). Returns data.yaml."""
    from app.geometry import polygon_area

    cat_index = {cid: i for i, cid in enumerate(coco.cat_ids)}
    splits = {"train": coco, "val": val or coco}
    for split, c in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for iid, im in c.images.items():
            src = Path(c.path(iid)).resolve()
            dst = out / "images" / split / im["file_name"]
            if not dst.exists():
                try:
                    dst.symlink_to(src)
                except OSError:
                    import shutil

                    shutil.copy2(src, dst)
            lines = []
            for a in c.anns[iid]:
                rings = [r for r in a["segmentation"] if len(r) >= 6] if isinstance(a["segmentation"], list) else []
                if not rings:
                    x, y, w, h = a["bbox"]
                    rings = [[x, y, x + w, y, x + w, y + h, x, y + h]]
                ring = max(rings, key=lambda r: polygon_area([r]))
                xy = []
                for k in range(0, len(ring), 2):
                    xy += [min(max(ring[k] / im["width"], 0), 1), min(max(ring[k + 1] / im["height"], 0), 1)]
                lines.append(f"{cat_index[a['category_id']]} " + " ".join(f"{v:.6f}" for v in xy))
            (out / "labels" / split / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(lines))
    yaml = out / "data.yaml"
    yaml.write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {json.dumps(n)}\n" for i, n in enumerate(names or coco.names))
    )
    return yaml


def dets_to_coco_results(image_id: int, dets, cat_ids: list[int]) -> list[dict]:
    return [
        {"image_id": image_id, "category_id": cat_ids[d.class_index], "bbox": d.bbox, "segmentation": d.polygons, "score": d.score}
        for d in dets
        if 0 <= d.class_index < len(cat_ids)
    ]


def results_to_pred_images(results: list[dict], image_ids: Iterable[int]):
    from app.services.metrics import PredImage

    by: dict[int, list[dict]] = {i: [] for i in image_ids}
    for r in results:
        by.setdefault(r["image_id"], []).append(r)
    return [PredImage(i, v) for i, v in by.items()]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass


def device() -> str:
    from app.config import get_settings

    return get_settings().device
