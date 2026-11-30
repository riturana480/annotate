"""Turn results/*.json into the report's figures and a RESULTS.md summary table.

  python eval/make_figures.py
Each figure is skipped if its input does not exist yet, so this can run after any subset of steps.
"""
from __future__ import annotations

import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RESULTS, load_json  # noqa: E402

FIG = RESULTS / "figures"
INK, AI, GREEN, BLUE, GREY = "#17202a", "#c9a10e", "#2e9e6a", "#2f5bea", "#8a96a3"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def learning_curve(md: list[str]) -> None:
    p = RESULTS / "learning_curve.json"
    if not p.exists():
        return
    rows = load_json(p)
    for r in rows:  # rows from before the dev-set protocol
        r.setdefault("base", "yolo26s-seg.pt")
        r.setdefault("dev_size", 0)
    # one curve per (base, model-selection protocol, strategy); legacy runs are kept but drawn faint
    groups = sorted({(Path(r["base"]).stem, r["dev_size"], r["strategy"]) for r in rows})
    zs = {m.stem: load_json(m) for m in (RESULTS / "metrics").glob("zeroshot_*.json")}
    base_colors = {}
    palette = [GREEN, BLUE, "#911eb4", "#f58231"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharex=True)
    md += ["## Learning curve (held-out test split, 150 images)", "",
           "| learner base | model selection | strategy | training images | seeds | box mAP@50 | mask mAP@50 | mask mAP@50:95 |",
           "|---|---|---|---|---|---|---|---|"]
    for ax, key, title in ((axes[0], "mask_map50", "Mask mAP@50"), (axes[1], "mask_map", "Mask mAP@50:95")):
        for base, dev, strat in groups:
            c = base_colors.setdefault(base, palette[len(base_colors) % len(palette)])
            by_n = defaultdict(list)
            for r in rows:
                if (Path(r["base"]).stem, r["dev_size"], r["strategy"]) == (base, dev, strat):
                    by_n[r["n"]].append(r[key])
            ns = sorted(by_n)
            mu = [statistics.fmean(by_n[n]) for n in ns]
            sd = [statistics.pstdev(by_n[n]) if len(by_n[n]) > 1 else 0 for n in ns]
            legacy = dev == 0 and any(g[1] > 0 for g in groups)
            ax.plot(ns, mu, "o-" if strat == "uncertainty" else "s--", color=c, alpha=0.35 if legacy else 1,
                    label=f"{base}, {strat}" + (" (legacy selection)" if legacy else ""))
            ax.fill_between(ns, [m - x for m, x in zip(mu, sd)], [m + x for m, x in zip(mu, sd)], color=c, alpha=0.12)
        for (name, m), ls in zip(sorted(zs.items()), ("--", ":", "-.")):
            ax.axhline(m[key], color=AI, ls=ls, label=name.replace("zeroshot_", "zero-shot "))
        ax.set_title(title)
        ax.set_xscale("log")
        ax.set_xticks(sorted({r["n"] for r in rows}))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("labelled training images")
        ax.set_ylim(0, None)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "learning_curve.png")
    plt.close(fig)
    agg = defaultdict(list)
    for r in rows:
        agg[(Path(r["base"]).stem, r["dev_size"], r["strategy"], r["n"])].append(r)
    for (b, dev, s, n), rs in sorted(agg.items()):
        f = lambda k: statistics.fmean(x[k] for x in rs)  # noqa: E731
        sd = lambda k: (f" ± {statistics.pstdev([x[k] for x in rs]):.3f}" if len(rs) > 1 else "")  # noqa: E731
        sel = f"fixed {dev}-image dev set" if dev else "slice of labelled set"
        md.append(f"| {b} | {sel} | {s} | {n} | {len(rs)} | {f('box_map50'):.3f}{sd('box_map50')} | "
                  f"{f('mask_map50'):.3f}{sd('mask_map50')} | {f('mask_map'):.3f}{sd('mask_map')} |")
    for name, m in sorted(zs.items()):
        md.append(f"| {name} | – | zero-shot | 0 | – | {m['box_map50']:.3f} | {m['mask_map50']:.3f} | {m['mask_map']:.3f} |")
    md.append("")


def per_class(md: list[str]) -> None:
    ms = {p.stem: load_json(p) for p in (RESULTS / "metrics").glob("*.json")}
    if not ms:
        return
    zs = [k for k in ms if k.startswith("zeroshot")]
    learners = sorted([k for k in ms if k.startswith("learner")], key=lambda k: ms[k].get("mask_map50", 0))
    pick = zs + learners[-1:]
    test = load_json(DATA / "test.json")
    names = {str(c["id"]): c["name"] for c in test["categories"]}
    fig, ax = plt.subplots(figsize=(8, 3.4))
    w = 0.8 / max(1, len(pick))
    md += ["## Mask AP@50 per class", "", "| class | " + " | ".join(pick) + " |", "|---" * (len(pick) + 1) + "|"]
    ids = list(names)
    for k, name in enumerate(pick):
        pc = ms[name].get("mask_per_class", {})
        vals = [(pc.get(i) or {}).get("ap50") or 0 for i in ids]
        ax.bar([x + k * w for x in range(len(ids))], vals, w, label=name, color=(AI if name.startswith("zero") else GREEN), alpha=0.5 + 0.5 * (k + 1) / len(pick))
    for i in ids:
        md.append(f"| {names[i]} | " + " | ".join(f"{((ms[n].get('mask_per_class', {}).get(i) or {}).get('ap50') or 0):.3f}" for n in pick) + " |")
    ax.set_xticks([x + w * (len(pick) - 1) / 2 for x in range(len(ids))], [names[i] for i in ids], rotation=15)
    ax.set_ylabel("mask AP@50")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "per_class_ap.png")
    plt.close(fig)
    md.append("")


def effort_sim(md: list[str]) -> None:
    p = RESULTS / "sim" / "summary.json"
    if not p.exists():
        return
    s = load_json(p)
    tm = load_json(RESULTS / "time_model.json") if (RESULTS / "time_model.json").exists() else None
    taus = list(s["by_tau"])
    wfs = [w for w in s["by_tau"][taus[0]] if w != "miou_at_k"]
    wfs.sort(key=lambda w: (w != "manual_polygon", w != "click_sam", w))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    w = 0.8 / len(taus)
    for k, tau in enumerate(taus):
        vals = [s["by_tau"][tau][wf]["actions_per_object"] for wf in wfs]
        bars = ax.bar([x + k * w for x in range(len(wfs))], vals, w, label=f"IoU ≥ {tau}",
                      color=[INK if wf.startswith("manual") else BLUE if wf == "click_sam" else AI for wf in wfs], alpha=0.55 + 0.45 * k)
        ax.bar_label(bars, fmt="%.1f", fontsize=7)
    ax.set_xticks([x + w * (len(taus) - 1) / 2 for x in range(len(wfs))],
                  [wf.replace("assisted:", "assisted\n").replace("_", " ") for wf in wfs], fontsize=8)
    ax.set_ylabel("actions per object")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "effort_simulation.png")
    plt.close(fig)
    md += ["## Simulated annotation effort (test split)", "",
           "| workflow | " + " | ".join(f"actions/object @IoU {t}" for t in taus) + " | saving vs manual polygon @" + taus[0] + ("| est. seconds/object |" if tm else "|"),
           "|---" * (len(taus) + 2 + (1 if tm else 0)) + "|"]
    for wf in wfs:
        v = [s["by_tau"][t][wf]["actions_per_object"] for t in taus]
        sec = ""
        if tm:
            spa = tm["manual_seconds_per_action"] if wf.startswith("manual") else tm["assisted_seconds_per_action"]
            sec = f" {v[0] * spa:.1f} |"
        md.append(f"| {wf} | " + " | ".join(f"{x:.2f}" for x in v) + f" | {s['by_tau'][taus[0]][wf]['saving_vs_manual_polygon']:.0%} |" + sec)
    # extra runs saved with --out sim_<tag> (e.g. sim_tiles, sim_conf030): add their assisted rows
    for extra in sorted(RESULTS.glob("sim_*/summary.json")):
        if extra.parent.name == "sim_nozoom":
            continue
        z = load_json(extra)
        for wf in z["by_tau"].get(taus[0], {}):
            if wf.startswith("assisted:") and wf not in wfs:
                v = [z["by_tau"][t][wf]["actions_per_object"] for t in taus if t in z["by_tau"]]
                md.append(f"| {wf} (conf {z.get('conf')}, {extra.parent.name}) | " + " | ".join(f"{x:.2f}" for x in v) +
                          f" | {z['by_tau'][taus[0]][wf]['saving_vs_manual_polygon']:.0%} |" + (" – |" if tm else ""))
    nz = RESULTS / "sim_nozoom" / "summary.json"
    if nz.exists():
        z = load_json(nz)
        for wf in ("click_sam",) + tuple(w for w in z["by_tau"][taus[0]] if w.startswith("assisted:")):
            if wf in z["by_tau"].get(taus[0], {}):
                v = [z["by_tau"][t][wf]["actions_per_object"] for t in taus if t in z["by_tau"]]
                md.append(f"| {wf} (no zoom, ablation) | " + " | ".join(f"{x:.2f}" for x in v) +
                          f" | {z['by_tau'][taus[0]][wf]['saving_vs_manual_polygon']:.0%} |" + (" – |" if tm else ""))
    md += ["", f"Interactive segmentation from scratch: NoC@85 = {s['by_tau'][taus[0]]['click_sam']['NoC']:.2f}" +
           (f", NoC@90 = {s['by_tau'][taus[1]]['click_sam']['NoC']:.2f}" if len(taus) > 1 else "") + " clicks.", ""]
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for k, tau in enumerate(taus):
        curve = s["by_tau"][tau]["miou_at_k"]
        if curve:
            ax.plot(range(1, len(curve) + 1), curve, "o-", ms=3, color=BLUE, alpha=0.6 + 0.4 * k)
            break
    for tau in taus:
        ax.axhline(float(tau), color=GREY, ls=":", lw=1)
    ax.set_xlabel("clicks")
    ax.set_ylabel("mean IoU")
    ax.set_ylim(0, 1)
    ax.set_title("Click-to-segment: IoU vs number of clicks")
    fig.tight_layout()
    fig.savefig(FIG / "miou_at_k.png")
    plt.close(fig)


def user_study(md: list[str]) -> None:
    p = RESULTS / "user_study.json"
    if not p.exists():
        return
    u = load_json(p)
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for t in u["per_participant"]:
        ax.plot([0, 1], [t["s_per_obj_manual"], t["s_per_obj_assisted"]], "o-", color=GREY)
    ax.plot([0, 1], [u["manual"]["seconds_per_object"], u["assisted"]["seconds_per_object"]], "o-", color=INK, lw=3, label="all participants")
    ax.set_xticks([0, 1], ["manual", "AI-assisted"])
    ax.set_ylabel("seconds per object")
    ax.set_xlim(-0.3, 1.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "user_study.png")
    plt.close(fig)
    ci = u.get("time_saving_ci95")
    md += ["## User study", "",
           f"{u['n_participants']} participants, {u['n_sessions']} image sessions. "
           f"Manual {u['manual']['seconds_per_object']:.1f} s/object, assisted {u['assisted']['seconds_per_object']:.1f} s/object: "
           f"**{u['time_saving']:.0%} less time**" + (f" (95% CI {ci[0]:.0%}–{ci[1]:.0%})" if ci else "") + ". "
           f"Actions per object {u['manual']['actions_per_object']:.1f} vs {u['assisted']['actions_per_object']:.1f}. "
           f"{u['assisted']['proposals_accepted_unchanged']:.0%} of shown suggestions were accepted without edits.", ""]


def fewshot(md: list[str]) -> None:
    p = RESULTS / "fewshot.json"
    if not p.exists():
        return
    rows = load_json(p)
    base = [r for r in rows if r["k"] == 0]
    ks = sorted({r["k"] for r in rows if r["k"] > 0})
    blends = sorted({r["blend"] for r in rows if r["k"] > 0})
    md += ["## Few-shot suggestions (labelled examples as visual prompts, no training)", "",
           "Mask mAP@50 on the test split, mean over seeds. k = labelled example images per class; "
           "blend = weight of the visual prototype vs. the text prompt (0 = text only).", "",
           "| example images per class | " + " | ".join(f"blend {b:g}" for b in blends) + " |",
           "|---" * (len(blends) + 1) + "|"]
    if base:
        md.append("| 0 (text prompt only) | " + " | ".join(f"{base[0]['mask_map50']:.3f}" for _ in blends) + " |")
    for k in ks:
        cells = []
        for b in blends:
            v = [r["mask_map50"] for r in rows if r["k"] == k and r["blend"] == b]
            cells.append(f"{sum(v) / len(v):.3f}" + (f" ± {(max(v) - min(v)) / 2:.3f}" if len(v) > 1 else "") if v else "–")
        md.append(f"| {k} | " + " | ".join(cells) + " |")
    md.append("")
    ap = RESULTS / "fewshot_auto.json"
    if ap.exists():
        auto = load_json(ap)
        md += ["Automatic check (as in the app: on up to 12 other labelled images, the words are used instead of the examples only if their box AP@50 is higher by more than 0.05):", "",
               "| example images per class | seed | check AP text | check AP examples | chosen | mask mAP@50 of chosen |", "|---|---|---|---|---|---|"]
        for r in auto:
            v = r.get("auto_mask_map50")
            md.append(f"| {r['k']} | {r['seed']} | {r['ap_text']:.2f} | {r['ap_examples']:.2f} | {r['mode']} | {'–' if v is None else f'{v:.3f}'} |")
        md.append("")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    md = ["# Results", "", "Generated by eval/make_figures.py from results/*.json.", ""]
    for f in (learning_curve, per_class, effort_sim, fewshot, user_study):
        try:
            f(md)
        except Exception as e:  # keep going: one missing piece shouldn't block the rest
            print(f"skipped {f.__name__}: {e}")
    q = RESULTS / "annotation_quality.json"
    if q.exists():
        a = load_json(q)
        md += ["## Quality of our annotated dataset vs TACO ground truth", "",
               f"Precision {a['precision']:.2f}, recall {a['recall']:.2f} at mask IoU 0.5; mean IoU of matched objects "
               f"{a['mean_mask_iou_matched']:.2f}; class agreement {a['class_agreement']:.2f}.", ""]
    (RESULTS / "RESULTS.md").write_text("\n".join(md))
    print(f"wrote {RESULTS / 'RESULTS.md'} and {FIG}/*.png")


if __name__ == "__main__":
    main()
