"""
Genera recortes de 1024x1024 + etiquetas YOLO a partir de fotos originales, máscaras de estructura SAM3 y
cajas de coating_loss revisadas.

Ejemplo:
  python scripts/crops/make_crops.py --config config/crops/crops.yaml --limit 5
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # raíz del repo (este archivo está en scripts/crops/)
from scripts.crops.labels import load_annotations, process_record_with_labels


def write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)


def main() -> None:
    """
    Lee crops.yaml y carga el archivo de cajas con load_annotations(), que arma un diccionario ruta de la foto → su registro.
    Después recorre los JSONs de SAM3 y, por cada uno, llama a process_record_with_labels().
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/crops/crops.yaml")
    ap.add_argument("--limit", type=int, default=None, help="process only the first N jsons")
    ap.add_argument("--tower", default=None, help="only this tower, e.g. T01")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))

    ann = load_annotations(Path(cfg["annotations_jsonl"]))
    excl = tuple(cfg.get("exclude_name_prefixes", []))
    # Una imagen derivada (camera_crop__<madre>__bbox...) se excluye solo si su foto madre está revisada;
    # si la madre no está anotada, el recorte es la única versión anotada y se conserva.
    reviewed_stems = {Path(k).stem for k, v in ann.items() if v.get("status") == "reviewed" and not Path(k).name.startswith(excl)}
    ann = {k: v for k, v in ann.items()
           if not Path(k).name.startswith(excl) or Path(k).name.split("__")[1] not in reviewed_stems}
    masks_root = Path(cfg["masks_root"]) if cfg.get("masks_root") else None
    out = Path(cfg["output_dir"])
    json_files = sorted(Path(cfg["jsons_root"]).rglob("*.json"))
    if a.tower:
        json_files = [j for j in json_files if a.tower in j.parts or j.name.startswith(a.tower)]
    if a.limit:
        json_files = json_files[: a.limit]

    rows, skipped, errors, seen = [], [], [], set()
    for jp in json_files:
        try:
            r, reason = process_record_with_labels(
                jp, ann, Path(cfg["images_root"]), masks_root, out, cfg["tower_split"], cfg["window"], cfg["stride"],
                cfg["dilate_px"], cfg.get("jpeg_quality", 95), cfg.get("min_area_keep", 0.70),
                cfg.get("min_side", 4.0), cfg.get("add_cover_windows", True),
                cfg.get("min_neg_mask_fraction", 0.02), cfg.get("neg_per_pos", 0.5),
                cfg.get("neg_min_empty", 2), cfg.get("seed", 0),
                cfg.get("target_width"), cfg.get("rescale_above", 6000),
            )
            (skipped.append({"json": jp.name, "reason": reason}) if reason else rows.extend(r))
            if not reason:
                seen.add(r[0]["parent_image"] if r else None)
        except Exception as e:
            errors.append({"json": str(jp), "error": repr(e)})
            print(f"[ERROR] {jp.name}: {e}", file=sys.stderr)

    meta = out / "metadata"
    meta.mkdir(parents=True, exist_ok=True)
    write_csv(meta / "crops.csv", rows)
    write_csv(meta / "skipped.csv", skipped)
    write_csv(meta / "errors.csv", errors)

    sam_images = set()
    import json
    for jp in json_files:
        try:
            sam_images.add(json.loads(jp.read_text(encoding="utf-8"))["image"].replace("\\", "/"))
        except Exception:
            pass
    orphan = [{"file_name": k, "tower_id": v["tower_id"]} for k, v in ann.items()
              if v.get("status") == "reviewed" and k not in sam_images]
    write_csv(meta / "reviewed_without_sam_json.csv", orphan)

    kept = [r for r in rows if r["kept"]]
    print(f"{len(json_files)} jsons -> {len(kept)} crops kept, {len(rows) - len(kept)} dropped (ver drop_reason), "
          f"{len(skipped)} skipped, {len(errors)} errors")
    print("kept by split:", dict(Counter(r["split"] for r in kept)),
          "| positives:", sum(r["n_boxes"] > 0 for r in kept), "| negatives:", sum(r["n_boxes"] == 0 for r in kept))
    per_photo = {}
    for r in rows:
        per_photo[(r["split"], r["parent_image"])] = (r["photo_boxes"], r["photo_boxes_covered"])
    for sp in sorted({k[0] for k in per_photo}):
        tot = sum(v[0] for k, v in per_photo.items() if k[0] == sp)
        cov = sum(v[1] for k, v in per_photo.items() if k[0] == sp)
        if tot:
            print(f"cobertura de cajas [{sp}]: {cov}/{tot} = {100 * cov / tot:.1f} % completas o truncadas válidas en algún crop conservado")
    print("dropped by reason:", dict(Counter(r["drop_reason"] for r in rows if not r["kept"])))
    print("skip reasons:", dict(Counter(s["reason"] for s in skipped)),
          "| reviewed annotations without SAM json:", len(orphan))
    print(f"Output: {out}")


if __name__ == "__main__":
    main()