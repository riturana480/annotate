"""Pick the images for the timed user study and pack them for upload.

The study images come from the pool, never from the test split (used for model quality) or the
annotate set (already labelled, so suggestions there would be biased by nothing - but participants
might have seen them). They are chosen to be typical: 1-4 objects of our classes, at least one of them
not tiny, so a session takes ~20 minutes and both conditions face similar images.

  python eval/make_study_set.py --n 12
Upload eval/data/taco6/study_upload.zip into a project with user-study mode on and image order
"Upload order". Name participants p1, p2, p3, ... : odd and even numbers get opposite conditions on
every image, so any even number of participants is perfectly balanced.
"""
from __future__ import annotations

import argparse
import random
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, load_json, save_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    pool = load_json(DATA / "pool.json")
    annotate = {im["id"] for im in load_json(DATA / "annotate_gt.json")["images"]}
    anns: dict[int, list] = {}
    for a in pool["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    cands = [im for im in pool["images"] if im["id"] not in annotate
             and 1 <= len(anns.get(im["id"], [])) <= 4
             and any(a["area"] >= 32 ** 2 for a in anns.get(im["id"], []))]
    random.Random(args.seed).shuffle(cands)
    chosen = sorted(cands[: args.n], key=lambda im: im["id"])
    out = DATA / "study_upload.zip"
    with zipfile.ZipFile(out, "w") as zf:
        for im in chosen:
            zf.write(DATA / "images" / im["file_name"], im["file_name"])
    ids = {im["id"] for im in chosen}
    save_json({**pool, "images": chosen, "annotations": [a for a in pool["annotations"] if a["image_id"] in ids]},
              DATA / "study_gt.json")
    n_obj = sum(len(anns[i]) for i in ids)
    print(f"{len(chosen)} images, {n_obj} objects -> {out}")


if __name__ == "__main__":
    main()
