"""Build and update data/manifests/images.csv and towers.csv from data/raw/.

Originals are never modified. Re-running keeps existing image_id values and any
manual selection_status / selection_reason edits.
"""

from __future__ import annotations

import csv
import hashlib
import os
import re
from collections import Counter
from pathlib import Path

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
TOWER_RE = re.compile(r"^T\d{2}$", re.IGNORECASE)
TOWER_IDS = [f"T{i:02d}" for i in range(1, 7)]

IMAGE_COLUMNS = [
    "image_id", "tower_id", "capture_id", "source_path", "drive_file_id",
    "width", "height", "exif_orientation", "sha256", "file_size_bytes",
    "camera_group", "usage", "selection_status", "selection_reason",
    "canonical_image_id",
    "image_kind", "parent_stem", "parent_image_id",
    "crop_x0", "crop_y0", "crop_x1", "crop_y1", "video_t_seconds",
]

# Derived images are named by whoever prepared the dataset:
#   camera_crop__<parent_stem>__bbox<x0>-<y0>-<x1>-<y1>.png  (pixel crop, no resize)
#   video_frame__<video_stem>__t<seconds>s.png               (full video frame)
CROP_RE = re.compile(
    r"^camera_crop__(?P<parent>.+?)__bbox(?P<x0>\d+)-(?P<y0>\d+)-(?P<x1>\d+)-(?P<y1>\d+)$"
)
VIDEO_RE = re.compile(r"^video_frame__(?P<parent>.+?)__t(?P<t>[\d.]+)s$")


def parse_derived(stem: str) -> dict:
    """Kind and provenance of an image, inferred from its file name."""
    empty = {"image_kind": "original", "parent_stem": "", "crop_x0": "", "crop_y0": "",
             "crop_x1": "", "crop_y1": "", "video_t_seconds": ""}
    m = CROP_RE.match(stem)
    if m:
        return {**empty, "image_kind": "camera_crop", "parent_stem": m["parent"],
                "crop_x0": m["x0"], "crop_y0": m["y0"], "crop_x1": m["x1"], "crop_y1": m["y1"]}
    m = VIDEO_RE.match(stem)
    if m:
        return {**empty, "image_kind": "video_frame", "parent_stem": m["parent"],
                "video_t_seconds": m["t"]}
    return empty
TOWER_COLUMNS = ["tower_id", "site_code", "site_name", "drive_folder_url"]

_MAKE, _MODEL, _ORIENTATION = 271, 272, 274
_EXIF_IFD, _FOCAL_35 = 0x8769, 0xA405


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def parse_path(rel: Path) -> tuple[str, str, str]:
    """Infer (tower_id, capture_id, usage) from a path relative to data/raw/.

    capture_id is the folder chain between the tower and the usage folder
    (empty when there is none). Unknown values are returned as ''.
    """
    parts = rel.parts[:-1]
    tower = ""
    t_idx = -1
    for i, p in enumerate(parts):
        if TOWER_RE.match(p):
            tower, t_idx = p.upper(), i
            break
    usage, u_idx = "", -1
    for i, p in enumerate(parts):
        low = p.lower()
        if low.startswith("zoom"):
            usage, u_idx = "zoom", i
        elif low.startswith("general"):
            usage, u_idx = "general", i
        elif low.startswith("panoram"):
            usage, u_idx = "panorama", i
        if usage:
            break
    capture = ""
    if t_idx >= 0 and u_idx > t_idx + 1:
        capture = "_".join(parts[t_idx + 1:u_idx])
    return tower, capture, usage


def read_image_info(path: Path) -> dict:
    """Original pixel size (no EXIF rotation applied) and a camera-group label."""
    with Image.open(path) as im:
        width, height = im.size
        exif = im.getexif()
        make = str(exif.get(_MAKE, "")).strip("\x00 ").strip()
        model = str(exif.get(_MODEL, "")).strip("\x00 ").strip()
        orientation = int(exif.get(_ORIENTATION, 1) or 1)
        try:
            focal35 = exif.get_ifd(_EXIF_IFD).get(_FOCAL_35, "")
        except Exception:
            focal35 = ""
    group = f"{make or 'unknown'}|{model or 'unknown'}|f35={focal35 or 'na'}|{width}x{height}"
    return {"width": width, "height": height, "exif_orientation": orientation,
            "camera_group": group}


def scan_raw(raw_dir: Path) -> list[Path]:
    """Relative paths of all images under raw_dir (hidden folders skipped), sorted."""
    found = []
    for root, dirs, files in os.walk(raw_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in files:
            if Path(name).suffix.lower() in IMAGE_EXTS:
                found.append((Path(root) / name).relative_to(raw_dir))
    return sorted(found)


def load_csv(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def build_images_inventory(raw_dir: Path, manifests_dir: Path, progress=None) -> list[dict]:
    raw_dir, manifests_dir = Path(raw_dir), Path(manifests_dir)
    csv_path = manifests_dir / "images.csv"
    existing = {r["source_path"]: r for r in load_csv(csv_path)}

    counters: Counter = Counter()
    for r in existing.values():
        m = re.match(r"^(.*)_(\d{6})$", r["image_id"])
        if m:
            counters[m.group(1)] = max(counters[m.group(1)], int(m.group(2)))

    rels = scan_raw(raw_dir)
    iterator = progress(rels) if progress else rels
    rows = []
    for rel in iterator:
        source_path = rel.as_posix()
        full = raw_dir / rel
        old = existing.get(source_path)
        stat_size = full.stat().st_size
        tower, capture, usage = parse_path(rel)

        if old and old.get("file_size_bytes") == str(stat_size) and old.get("sha256"):
            row = dict(old)
        else:
            info = read_image_info(full)
            row = {c: "" for c in IMAGE_COLUMNS}
            if old:
                row.update(old)
            row.update(info)
            row.update(sha256=sha256_of(full), file_size_bytes=stat_size)

        row.update(source_path=source_path, tower_id=tower, capture_id=capture, usage=usage)
        row.update(parse_derived(rel.stem))
        if row["image_kind"] != "original" and row["camera_group"].startswith("unknown|unknown"):
            row["camera_group"] = f"derived:{row['image_kind']}|{row['width']}x{row['height']}"
        if not row.get("image_id"):
            prefix = tower or "UNK"
            counters[prefix] += 1
            row["image_id"] = f"{prefix}_{counters[prefix]:06d}"
        row["selection_status"] = row.get("selection_status") or "pending"
        row["selection_reason"] = row.get("selection_reason") or ""
        rows.append(row)

    # Link derived images to their parent when the parent original is also in raw/.
    originals = {(r["tower_id"], Path(r["source_path"]).stem): r["image_id"]
                 for r in rows if r["image_kind"] == "original"}
    for r in rows:
        r["parent_image_id"] = (
            originals.get((r["tower_id"], r["parent_stem"]), "") if r["parent_stem"] else ""
        )

    # Duplicates: identical sha256. Keep the first (by id) as canonical; never delete files.
    by_hash: dict[str, list[dict]] = {}
    for r in rows:
        by_hash.setdefault(r["sha256"], []).append(r)
    for group in by_hash.values():
        group.sort(key=lambda r: r["image_id"])
        canon = group[0]
        canon["canonical_image_id"] = ""
        for dup in group[1:]:
            dup["canonical_image_id"] = canon["image_id"]
            if dup["selection_status"] == "pending":
                dup["selection_status"] = "excluded"
                dup["selection_reason"] = f"duplicate_of:{canon['image_id']}"

    rows.sort(key=lambda r: r["image_id"])
    write_csv(csv_path, IMAGE_COLUMNS, rows)
    return rows


def ensure_towers_csv(manifests_dir: Path) -> None:
    path = Path(manifests_dir) / "towers.csv"
    if load_csv(path):
        return
    write_csv(path, TOWER_COLUMNS, [{"tower_id": t} for t in TOWER_IDS])


def summarize(rows: list[dict]) -> str:
    lines = [f"Total images: {len(rows)}"]
    per = Counter((r["tower_id"] or "?", r["usage"] or "?") for r in rows)
    lines.append("tower / usage:")
    for (t, u), n in sorted(per.items()):
        lines.append(f"  {t:<5} {u:<9} {n}")
    kinds = Counter((r["tower_id"] or "?", r["image_kind"]) for r in rows)
    lines.append("tower / kind:")
    for (t, k), n in sorted(kinds.items()):
        lines.append(f"  {t:<5} {k:<12} {n}")
    linked = sum(1 for r in rows if r["parent_image_id"])
    lines.append(f"Derived images whose parent original is also in raw/: {linked}")
    dup = sum(1 for r in rows if r["canonical_image_id"])
    lines.append(f"Duplicates (same sha256): {dup}")
    groups = Counter(r["camera_group"] for r in rows)
    lines.append(f"Camera groups: {len(groups)}")
    for g, n in groups.most_common(8):
        lines.append(f"  {n:>5}  {g}")
    unknown = sum(1 for r in rows if not r["tower_id"] or not r["usage"])
    if unknown:
        lines.append(f"WARNING: {unknown} images with unknown tower or usage "
                     "(folder names do not match T01..T06 / zoom / general / panoram*)")
    return "\n".join(lines)