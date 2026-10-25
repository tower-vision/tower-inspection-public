"""Deterministic pilot selection for the first labeling round.

Rules (no randomness, so the same inventory always gives the same pilot):
1. Photos flagged in the paint_review metadata come first.
2. Crops whose parent original is also in raw/ are skipped (annotate the original).
3. Video frames: at most `max_frames_per_video` per video, evenly spaced.
4. Each tower is filled up to `per_tower`, spread evenly across camera groups
   and, inside a group, evenly across the sorted file names.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

PILOT_COLUMNS = ["image_id", "tower_id", "source_path", "image_kind",
                 "camera_group", "reason"]


def _spread(items: list, k: int) -> list:
    """k items evenly spaced over the list (all of them if k >= len)."""
    n = len(items)
    if k >= n:
        return list(items)
    return [items[int(i * n / k)] for i in range(k)]


def _quotas(sizes: dict[str, int], k: int) -> dict[str, int]:
    """Split k slots across groups: one each when possible, then proportional."""
    groups = sorted(sizes)
    if k >= sum(sizes.values()):
        return dict(sizes)
    if k < len(groups):
        q = {g: 0 for g in groups}
        for g in sorted(groups, key=lambda g: (-sizes[g], g))[:k]:
            q[g] = 1
        return q
    q = {g: 1 for g in groups}
    left = k - len(groups)
    while left > 0:
        open_ = [g for g in groups if q[g] < sizes[g]]
        if not open_:
            break
        g = max(open_, key=lambda g: (sizes[g] / (q[g] + 1), g))
        q[g] += 1
        left -= 1
    return q


def select_pilot(
    rows: list[dict],
    existing_stems: set[tuple[str, str]],
    candidate_paths: set[str],
    per_tower: int = 15,
    max_frames_per_video: int = 2,
) -> list[dict]:
    eligible = [r for r in rows if r["selection_status"] != "excluded"]
    eligible = [r for r in eligible
                if not (r["image_kind"] == "camera_crop" and r["parent_image_id"])]
    eligible.sort(key=lambda r: r["source_path"])

    selected: dict[str, str] = {}
    for r in eligible:
        stem = Path(r["source_path"]).stem
        if (r["tower_id"], stem) in existing_stems:
            selected[r["image_id"]] = "priority:paint_review_existing"
        elif r["source_path"] in candidate_paths:
            selected[r["image_id"]] = "priority:paint_review_candidates"

    pool: list[dict] = []
    videos: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in eligible:
        if r["image_kind"] == "video_frame":
            videos[(r["tower_id"], r["parent_stem"])].append(r)
        else:
            pool.append(r)
    for frames in videos.values():
        pool.extend(_spread(frames, max_frames_per_video))

    by_tower: dict[str, list[dict]] = defaultdict(list)
    for r in pool:
        by_tower[r["tower_id"]].append(r)
    prio_count = Counter(r["tower_id"] for r in eligible if r["image_id"] in selected)

    for tower, tpool in sorted(by_tower.items()):
        free = [r for r in tpool if r["image_id"] not in selected]
        remaining = max(0, per_tower - prio_count[tower])
        reason = "all_tower" if len(free) <= remaining else "stratified_sample"
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in free:
            groups[r["camera_group"]].append(r)
        quotas = _quotas({g: len(v) for g, v in groups.items()}, remaining)
        for g, items in groups.items():
            for r in _spread(items, quotas.get(g, 0)):
                selected[r["image_id"]] = reason

    out = [
        {**{c: r[c] for c in PILOT_COLUMNS if c != "reason"}, "reason": selected[r["image_id"]]}
        for r in rows if r["image_id"] in selected
    ]
    out.sort(key=lambda r: r["image_id"])
    return out


def select_extra(rows: list[dict], existing_ids: set[str], tower: str, count: int) -> list[dict]:
    """Additional photos of one tower, never repeating the pilot.

    Spread evenly over camera groups and over the sorted file names, so the sample
    is representative of the whole tower (useful to estimate how many positives it has).
    Video frames are skipped (near-duplicates) and so are crops whose parent original
    is already in raw/.
    """
    pool = [r for r in rows
            if r["tower_id"] == tower
            and r["selection_status"] != "excluded"
            and r["image_id"] not in existing_ids
            and r["image_kind"] != "video_frame"
            and not (r["image_kind"] == "camera_crop" and r["parent_image_id"])]
    pool.sort(key=lambda r: r["source_path"])
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in pool:
        groups[r["camera_group"]].append(r)
    quotas = _quotas({g: len(v) for g, v in groups.items()}, count)
    chosen = []
    for g, items in groups.items():
        chosen += _spread(items, quotas.get(g, 0))
    out = [{**{c: r[c] for c in PILOT_COLUMNS if c != "reason"}, "reason": f"extra_sample:{tower}"}
           for r in chosen]
    out.sort(key=lambda r: r["image_id"])
    return out