from __future__ import annotations

import argparse
import ast
import csv
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, save_json  # noqa: E402


def load(path: Path, exclude: set[str]) -> list[dict]:
    rows = list(csv.DictReader(open(path)))
    last: dict[tuple[str, str], dict] = {}
    for r in rows:  # the final session per (participant, image) counts
        if r["participant"] in exclude:
            continue
        r["active_seconds"] = float(r["active_seconds"])
        r["n_actions"] = int(r["n_actions"])
        r["n_objects"] = int(r["n_objects"])
        r["n_proposals"] = int(r["n_proposals"])
        r["n_accepted_unchanged"] = int(r["n_accepted_unchanged"])
        r["counts"] = ast.literal_eval(r["counts"]) if r.get("counts") else {}
        last[(r["participant"], r["image_id"])] = r
    return [r for r in last.values() if r["n_objects"] > 0]


def per_object(rs: list[dict], key: str) -> float:
    objs = sum(r["n_objects"] for r in rs)
    return sum(r[key] for r in rs) / objs if objs else float("nan")


def bootstrap_saving(rows: list[dict], n: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    parts = sorted({r["participant"] for r in rows})
    by = {p: [r for r in rows if r["participant"] == p] for p in parts}
    out = []
    for _ in range(n):
        sample = []
        for p in (rng.choice(parts) for _ in parts):
            rs = by[p]
            sample += [rng.choice(rs) for _ in rs]
        m = [r for r in sample if r["mode"] == "manual"]
        a = [r for r in sample if r["mode"] == "assisted"]
        if m and a:
            out.append(1 - per_object(a, "active_seconds") / per_object(m, "active_seconds"))
    out.sort()
    return out[int(0.025 * len(out))], out[int(0.975 * len(out)) - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--exclude", nargs="*", default=["default"], help="participant names to drop (e.g. test runs)")
    args = ap.parse_args()
    rows = load(args.csv, set(args.exclude))
    parts = sorted({r["participant"] for r in rows})
    if not parts:
        sys.exit("no sessions with objects found")

    table = []
    for p in parts:
        rs = [r for r in rows if r["participant"] == p]
        m = [r for r in rs if r["mode"] == "manual"]
        a = [r for r in rs if r["mode"] == "assisted"]
        table.append({
            "participant": p, "images_manual": len(m), "images_assisted": len(a),
            "s_per_obj_manual": per_object(m, "active_seconds"), "s_per_obj_assisted": per_object(a, "active_seconds"),
            "act_per_obj_manual": per_object(m, "n_actions"), "act_per_obj_assisted": per_object(a, "n_actions"),
        })
    M = [r for r in rows if r["mode"] == "manual"]
    A = [r for r in rows if r["mode"] == "assisted"]
    s_m, s_a = per_object(M, "active_seconds"), per_object(A, "active_seconds")
    res = {
        "n_participants": len(parts), "n_sessions": len(rows),
        "manual": {"images": len(M), "objects": sum(r["n_objects"] for r in M), "seconds_per_object": s_m,
                   "actions_per_object": per_object(M, "n_actions")},
        "assisted": {"images": len(A), "objects": sum(r["n_objects"] for r in A), "seconds_per_object": s_a,
                     "actions_per_object": per_object(A, "n_actions"),
                     "proposals_accepted_unchanged": sum(r["n_accepted_unchanged"] for r in A) / max(1, sum(r["n_proposals"] for r in A))},
        "time_saving": 1 - s_a / s_m if s_m else None,
        "per_participant": table,
    }
    paired = [(t["s_per_obj_manual"], t["s_per_obj_assisted"]) for t in table
              if t["images_manual"] and t["images_assisted"]]
    if len(paired) >= 2:
        from scipy.stats import wilcoxon

        try:
            w = wilcoxon([x for x, _ in paired], [y for _, y in paired], alternative="greater")
            res["wilcoxon_manual_gt_assisted"] = {"statistic": float(w.statistic), "p": float(w.pvalue), "n_pairs": len(paired),
                                                  "note": "with n<6 pairs the smallest attainable p is >0.03; report effect sizes"}
        except ValueError as e:
            res["wilcoxon_manual_gt_assisted"] = {"error": str(e)}
    if len(parts) >= 2 and M and A:
        lo, hi = bootstrap_saving(rows)
        res["time_saving_ci95"] = [lo, hi]

    # seconds per action, per condition: converts simulated action counts into time estimates
    res_time = {"manual_seconds_per_action": sum(r["active_seconds"] for r in M) / max(1, sum(r["n_actions"] for r in M)),
                "assisted_seconds_per_action": sum(r["active_seconds"] for r in A) / max(1, sum(r["n_actions"] for r in A)),
                "source": str(args.csv)}
    save_json(res, RESULTS / "user_study.json")
    save_json(res_time, RESULTS / "time_model.json")

    print(f"{len(parts)} participants, {len(rows)} image sessions")
    print(f"{'participant':14s} {'manual s/obj':>12s} {'assisted s/obj':>15s} {'manual act/obj':>15s} {'assisted act/obj':>17s}")
    for t in table:
        print(f"{t['participant']:14s} {t['s_per_obj_manual']:12.1f} {t['s_per_obj_assisted']:15.1f} {t['act_per_obj_manual']:15.2f} {t['act_per_obj_assisted']:17.2f}")
    print(f"\noverall: manual {s_m:.1f} s/object, assisted {s_a:.1f} s/object -> {res['time_saving']:.0%} less time")
    if "time_saving_ci95" in res:
        print(f"bootstrap 95% CI of the saving: {res['time_saving_ci95'][0]:.0%} to {res['time_saving_ci95'][1]:.0%}")
    if "wilcoxon_manual_gt_assisted" in res:
        print("wilcoxon:", res["wilcoxon_manual_gt_assisted"])
    print("suggestions accepted unchanged:", f"{res['assisted']['proposals_accepted_unchanged']:.0%}")


if __name__ == "__main__":
    main()
