"""Model quality on the held-out TACO test split.

  zero-shot : SAM 3 and/or YOLOE-26 with the class prompts only (what the user gets on image #1)
  curve     : YOLO26-seg fine-tuned on N labelled pool images, N in --sizes, with images picked either
              at random or by the app's uncertainty rule (active learning). Same seeds and same initial
              25 images for both strategies, so the curves differ only by the selection rule.

Every model's raw predictions are saved (results/preds/*.json) so the annotator simulation and the
failure analysis reuse them without re-running the networks.

  python eval/run_models.py zero-shot --models yoloe-26l-seg.pt sam3.pt
  python eval/run_models.py curve --sizes 25 50 100 200 400 --strategies random uncertainty --seeds 0 1 2
  python eval/run_models.py curve --base yoloe-26s-seg.pt     # warm start: the learner begins at zero-shot quality

Model selection uses a fixed dev set of --dev-size pool images, the same for every run, never used for
training and never part of the test split. N counts training images only.
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RESULTS, Coco, dets_to_coco_results, load_json, results_to_pred_images, save_json, write_yolo_seg  # noqa: E402


def evaluate(name: str, test: Coco, results: list[dict], extra: dict | None = None) -> dict:
    from app.services.metrics import coco_eval

    m = coco_eval(test.gt_images(), results_to_pred_images(results, test.images), test.cat_ids, per_class=True)
    m.update(extra or {})
    m["name"] = name
    save_json(results, RESULTS / "preds" / f"{name}.json")
    save_json(m, RESULTS / "metrics" / f"{name}.json")
    print(f"{name:42s} box mAP50 {m['box_map50']:.3f}  mask mAP50 {m['mask_map50']:.3f}  mask mAP {m['mask_map']:.3f}")
    return m


def run_zero_shot(args, test: Coco) -> None:
    from app.ml.ultra import UltralyticsZeroShot
    from common import device

    prompts = [c.get("prompt") or c["name"] for c in test.cats]
    if args.prompts:  # JSON {"class name": "prompt | synonym | ..."}
        override = load_json(args.prompts)
        prompts = [override.get(c["name"], p) for c, p in zip(test.cats, prompts)]
    for model in args.models:
        zs = UltralyticsZeroShot(model, device(), tiles=args.tiles)
        res, t = [], time.time()
        for iid in test.images:
            res += dets_to_coco_results(iid, zs.predict(test.path(iid), prompts, 0.01), test.cat_ids)
        dt = (time.time() - t) / max(1, len(test.images))
        tag = args.tag + (f"_tiles{args.tiles}" if args.tiles > 1 else "")
        evaluate(f"zeroshot_{Path(model).stem}{tag}", test, res, {"seconds_per_image": dt, "prompts": prompts, "tiles": args.tiles})


def run_predict(args, test: Coco) -> None:
    """Re-score saved learner weights on the test split, e.g. with sliced inference."""
    from app.ml.ultra import UltralyticsLearner
    from common import device

    learner = UltralyticsLearner(args.base, device(), tiles=args.tiles)
    for w in args.weights:
        res, t = [], time.time()
        for iid in test.images:
            res += dets_to_coco_results(iid, learner.predict(w, test.path(iid), 0.01, len(test.cat_ids)), test.cat_ids)
        name = Path(w).stem + (f"_tiles{args.tiles}" if args.tiles > 1 else "")
        evaluate(name, test, res, {"seconds_per_image": (time.time() - t) / max(1, len(test.images)), "tiles": args.tiles})


def train_and_eval(pool: Coco, test: Coco, chosen: list[int], tag: str, args, dev: list[int]) -> tuple[dict, str]:
    """Fine-tune on `chosen`; pick the best epoch on the fixed `dev` images (or, without a dev set, on a
    slice of `chosen`); score on the untouched test split."""
    from app.ml.ultra import UltralyticsLearner
    from common import device

    if dev:
        train, val = list(chosen), list(dev)
    else:  # legacy protocol: hold out a slice of the labelled images (noisy for small n)
        ids = list(chosen)
        random.Random(len(chosen)).shuffle(ids)
        n_val = max(5, len(ids) // 7)
        val, train = ids[:n_val], ids[n_val:]
    work = RESULTS / "runs" / tag
    if work.exists():
        shutil.rmtree(work)
    learner = UltralyticsLearner(args.base, device(), mode=args.mode, lr0=args.lr0)
    # A YOLOE learner is initialised from the text embeddings of its class names: give it the prompts,
    # so that training starts exactly at the zero-shot model.
    names = [c.get("prompt") or c["name"] for c in pool.cats] if learner.warm_start else None
    yaml = write_yolo_seg(pool.subset(train), work / "data", val=pool.subset(val), names=names)
    t = time.time()
    tr = learner.train(yaml, work, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch)
    train_s = time.time() - t
    weights = RESULTS / "weights" / f"{tag}.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tr.weights_path, weights)
    res = []
    for iid in test.images:
        res += dets_to_coco_results(iid, learner.predict(str(weights), test.path(iid), 0.01, len(test.cat_ids)), test.cat_ids)
    m = evaluate(tag, test, res, {"n_labelled": len(chosen), "n_train": len(train), "n_val": len(val), "train_seconds": train_s,
                                  "epochs": args.epochs, "imgsz": args.imgsz, "batch": args.batch, "base": args.base,
                                  "dev_size": len(dev)})
    shutil.rmtree(work / "data", ignore_errors=True)
    return m, str(weights)


def rank_by_uncertainty(weights: str, pool: Coco, candidates: list[int], args) -> list[int]:
    from app.ml.ultra import UltralyticsLearner
    from app.services.proposals import image_uncertainty
    from common import device

    learner = UltralyticsLearner(args.base, device(), mode=args.mode, lr0=args.lr0)
    scored = []
    for iid in candidates:
        dets = learner.predict(weights, pool.path(iid), 0.05, len(pool.cat_ids))
        scored.append((image_uncertainty([d.score for d in dets]), iid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [iid for _, iid in scored]


def run_curve(args, pool: Coco, test: Coco) -> None:
    curve = load_json(RESULTS / "learning_curve.json") if (RESULTS / "learning_curve.json").exists() else []
    key = lambda base, dev, strategy, seed, n: (Path(base).stem, dev, strategy, seed, n)  # noqa: E731
    done = {key(r.get("base", "yolo26s-seg.pt"), r.get("dev_size", 0), r["strategy"], r["seed"], r["n"]) for r in curve}
    sizes = sorted(args.sizes)
    pool_ids = sorted(pool.images)
    random.Random(7).shuffle(pool_ids)
    dev = pool_ids[: args.dev_size]  # same dev images for every base, strategy, seed and size
    candidates = pool_ids[args.dev_size:]
    base = Path(args.base).stem + ("-linear" if args.mode == "linear" and args.base.startswith("yoloe") else "") \
        + (f"-lr{args.lr0:.0e}" if args.lr0 else "")
    for seed in args.seeds:
        all_ids = sorted(candidates)
        random.Random(1000 + seed).shuffle(all_ids)
        init = all_ids[: sizes[0]]
        for strategy in args.strategies:
            chosen = list(init)
            weights = None
            for n in sizes:
                if len(chosen) < n:
                    taken = set(chosen)
                    rest = [i for i in all_ids if i not in taken]
                    k = n - len(chosen)
                    if strategy == "random" or weights is None:
                        chosen += rest[:k]
                    else:
                        chosen += rank_by_uncertainty(weights, pool, rest, args)[:k]
                tag = f"learner_{base}_dev{args.dev_size}_{strategy}_s{seed}_n{n}"
                if key(base, args.dev_size, strategy, seed, n) in done and (RESULTS / "weights" / f"{tag}.pt").exists():
                    # resume: restore exactly the images this round used
                    weights = str(RESULTS / "weights" / f"{tag}.pt")
                    chosen = load_json(RESULTS / "selections" / f"{tag}.json")
                    continue
                m, weights = train_and_eval(pool, test, chosen, tag, args, dev)
                curve.append({"base": base, "dev_size": args.dev_size, "strategy": strategy, "seed": seed, "n": n,
                              "tag": tag, **{k: m[k] for k in
                              ("box_map50", "box_map", "mask_map50", "mask_map", "mask_map_small", "train_seconds")}})
                save_json(curve, RESULTS / "learning_curve.json")
                save_json(sorted(chosen), RESULTS / "selections" / f"{tag}.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    z = sub.add_parser("zero-shot")
    z.add_argument("--models", nargs="+", default=["yoloe-26l-seg.pt"])
    z.add_argument("--prompts", type=Path, help="JSON file mapping class name to prompt (synonyms separated by |)")
    z.add_argument("--tag", default="", help="suffix for the result name, e.g. _ensemble")
    z.add_argument("--tiles", type=int, default=1, help="sliced inference: full image + NxN tiles (2 = 2x2)")
    pr = sub.add_parser("predict")
    pr.add_argument("--weights", nargs="+", required=True)
    pr.add_argument("--base", default="yolo26s-seg.pt", help="only used to tell YOLOE from YOLO weights")
    pr.add_argument("--tiles", type=int, default=2)
    c = sub.add_parser("curve")
    c.add_argument("--sizes", nargs="+", type=int, default=[25, 50, 100, 200, 400])
    c.add_argument("--strategies", nargs="+", default=["random", "uncertainty"])
    c.add_argument("--seeds", nargs="+", type=int, default=[0])
    c.add_argument("--base", default="yolo26s-seg.pt")
    c.add_argument("--epochs", type=int, default=60)
    c.add_argument("--imgsz", type=int, default=960)
    c.add_argument("--batch", type=int, default=0, help="0 = auto; use 2-4 on a 4 GB GPU")
    c.add_argument("--mode", choices=["full", "linear"], default="full",
                   help="YOLOE only: linear = train only the classification layers (no forgetting)")
    c.add_argument("--lr0", type=float, default=None, help="fixed AdamW learning rate (default: Ultralytics auto)")
    c.add_argument("--dev-size", type=int, default=50,
                   help="fixed pool images used only to pick the best epoch (0 = legacy: a slice of the labelled set)")
    args = ap.parse_args()

    test = Coco.load(DATA / "test.json", DATA / "images")
    if args.cmd == "zero-shot":
        run_zero_shot(args, test)
    elif args.cmd == "predict":
        run_predict(args, test)
    else:
        pool = Coco.load(DATA / "pool.json", DATA / "images")
        run_curve(args, pool, test)


if __name__ == "__main__":
    main()
