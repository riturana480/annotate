"""Few-shot suggestions: how much do a handful of labelled examples help the zero-shot model?

The app turns the user's confirmed labels into YOLOE visual prompts (one prototype embedding per
class, blended with the text prompt) as soon as the first image is labelled, before any training.
This script measures that on the test split: for k = 1, 3, 10 example images per class, drawn from the
pool, it reports mask mAP for several text/visual blends, against the text-only zero-shot model.
All objects in an example image are used, as they would be after a user labels that image.

  python eval/fewshot_eval.py --tiles 2
  EVAL_DATA=eval/data/kvasir EVAL_RESULTS=eval/results_kvasir python eval/fewshot_eval.py --tiles 2

Writes results/fewshot.json and results/metrics/fewshot_*.json (preds in results/preds/).
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RESULTS, Coco, dets_to_coco_results, device, load_json, save_json  # noqa: E402
from run_models import evaluate  # noqa: E402


def pick_examples(pool: Coco, k: int, seed: int) -> list[int]:
    """k pool images per class (images can serve several classes), reproducible per seed."""
    rng = random.Random(seed)
    chosen: list[int] = []
    for cid in pool.cat_ids:
        have = [i for i in pool.images if any(a["category_id"] == cid for a in pool.anns[i])]
        rng.shuffle(have)
        n_already = sum(1 for i in chosen if any(a["category_id"] == cid for a in pool.anns[i]))
        for i in have:
            if n_already >= k:
                break
            if i not in chosen:
                chosen.append(i)
                n_already += 1
    return chosen


def exemplars_from(pool: Coco, ids: list[int]):
    index = {cid: i for i, cid in enumerate(pool.cat_ids)}
    out = []
    for i in ids:
        objs = [(index[a["category_id"]], [a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]])
                for a in pool.anns[i] if a["bbox"][2] >= 2 and a["bbox"][3] >= 2]
        if objs:
            out.append((pool.path(i), objs))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yoloe-26s-seg.pt")
    ap.add_argument("--tiles", type=int, default=2)
    ap.add_argument("--k", nargs="+", type=int, default=[1, 3, 10], help="example images per class")
    ap.add_argument("--blends", nargs="+", type=float, default=[0.5, 0.8, 1.0], help="weight of the visual prototype")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    args = ap.parse_args()

    from app.ml.ultra import UltralyticsZeroShot

    test = Coco.load(DATA / "test.json", DATA / "images")
    pool = Coco.load(DATA / "pool.json", DATA / "images")
    prompts = [c.get("prompt") or c["name"] for c in test.cats]
    zs = UltralyticsZeroShot(args.model, device(), tiles=args.tiles, max_exemplar_images=10_000)
    tag = Path(args.model).stem + (f"_tiles{args.tiles}" if args.tiles > 1 else "")
    out_path = RESULTS / "fewshot.json"
    rows = load_json(out_path) if out_path.exists() else []
    done = {(r["model"], r["k"], r["blend"], r["seed"]) for r in rows}

    def run(k: int, blend: float, seed: int, ex) -> None:
        if (tag, k, blend, seed) in done:
            return
        zs.exemplar_blend = blend
        res, t = [], time.time()
        for iid in test.images:
            res += dets_to_coco_results(iid, zs.predict(test.path(iid), prompts, 0.01, exemplars=ex or None), test.cat_ids)
        name = f"fewshot_{tag}_k{k}_b{blend:g}_s{seed}"
        m = evaluate(name, test, res, {"seconds_per_image": (time.time() - t) / max(1, len(test.images))})
        rows.append({"model": tag, "k": k, "blend": blend, "seed": seed, "n_example_images": len(ex or []),
                     "box_map50": m["box_map50"], "mask_map50": m["mask_map50"], "mask_map": m["mask_map"],
                     "per_class": m.get("per_class")})
        save_json(rows, out_path)

    run(0, 0.0, 0, [])  # text prompts only = the zero-shot baseline
    auto_rows = []
    for seed in args.seeds:
        for k in args.k:
            ids = pick_examples(pool, k, seed)
            ex = exemplars_from(pool, ids)
            for b in args.blends:
                run(k, b, seed, ex)
            # The app's automatic check: on a few other labelled images, do the examples beat the words?
            check = decide(zs, pool, prompts, ex, exclude=set(ids), seed=seed)
            by = {(r["k"], r["blend"], r["seed"]): r["mask_map50"] for r in rows if r["model"] == tag}
            chosen = by.get((k, 0.5, seed)) if check["mode"] == "examples" else by.get((0, 0.0, 0))
            auto_rows.append({"model": tag, "k": k, "seed": seed, **check, "auto_mask_map50": chosen})
            save_json(auto_rows, RESULTS / "fewshot_auto.json")
    print(f"wrote {out_path} and {RESULTS / 'fewshot_auto.json'}")


def decide(zs, pool: Coco, prompts, ex, exclude: set[int], seed: int, n_check: int = 12) -> dict:
    """Offline replica of the app's check (services/proposals.decide_zero_shot_mode): box AP@50 of
    suggestions on n_check other labelled pool images, with and without the examples."""
    from app.services.proposals import compare_text_vs_examples

    index = {cid: i for i, cid in enumerate(pool.cat_ids)}
    rng = random.Random(1000 + seed)
    cand = [i for i in pool.images if i not in exclude and pool.anns[i]]
    rng.shuffle(cand)
    held = [(pool.path(i), [(index[a["category_id"]], [a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]])
                            for a in pool.anns[i]]) for i in cand[:n_check]]
    zs.exemplar_blend = 0.5
    return compare_text_vs_examples(lambda path, exm: zs.predict(path, prompts, 0.01, exemplars=exm), held, ex)


if __name__ == "__main__":
    main()
