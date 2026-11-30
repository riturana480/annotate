"""Turn the raw UI event stream of one image session into effort measurements.

Two numbers per image, both computed server-side so no participant can game them:
  * n_actions      - every deliberate user action (click, vertex, accept, delete, drag, class change...)
  * active_seconds - time between consecutive actions, each gap capped at LL_IDLE_CAP_SECONDS so a
                     coffee break doesn't count as annotation time (a standard idle-cap approach).
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable

# Events that represent a user action. Bookkeeping events (session_start, submit, view changes) are
# logged but not counted as effort.
ACTION_TYPES = {
    "proposal_accept",
    "proposal_accept_all",
    "proposal_reject",
    "sam_click",
    "sam_box",
    "sam_confirm",
    "box_draw",
    "poly_vertex",
    "poly_close",
    "edit_vertex",
    "edit_move",
    "class_change",
    "delete",
    "undo",
    "redo",
}


def summarize(events: Iterable[dict], idle_cap: float) -> dict:
    evs = sorted(events, key=lambda e: float(e.get("t_ms", 0)))
    counts = Counter(e["type"] for e in evs)
    action_times = [float(e["t_ms"]) / 1000.0 for e in evs if e["type"] in ACTION_TYPES]
    all_times = [float(e["t_ms"]) / 1000.0 for e in evs]
    active = 0.0
    # Time from the image appearing (t=0) to the first action counts too: that's visual search, a
    # real part of annotation effort. Each gap is capped.
    prev = 0.0
    for t in sorted(set(all_times) | {0.0}):
        gap = t - prev
        if gap > 0:
            active += min(gap, idle_cap)
        prev = t
    wall = max(all_times) if all_times else 0.0
    return {
        "n_actions": sum(counts[t] for t in ACTION_TYPES),
        "counts": dict(counts),
        "active_seconds": round(active, 3),
        "wall_seconds": round(wall, 3),
        "first_action_s": action_times[0] if action_times else None,
    }
