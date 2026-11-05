# -*- coding: utf-8 -*-
"""Selecciona las N panoramicas mas nitidas de una torre, estratificando por
anillo de altitud (GPS EXIF) para no perder cobertura vertical.

Nitidez = varianza del Laplaciano (mas alto = mas nitido).
Las imagenes elegidas se copian a una carpeta de staging y se escribe un
reporte JSON con el ranking.

Uso tipico:
    python scripts/select_best_panos.py --tower T02 --n 50
"""
import argparse
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image as PILImage

REPO = Path(__file__).resolve().parents[1]


def _dms_to_deg(dms, ref):
    d, m, s = (float(x) for x in dms)
    deg = d + m / 60.0 + s / 3600.0
    if ref in ("S", "W"):
        deg = -deg
    return deg


def read_alt(path: Path):
    """Altitud (m) desde el EXIF GPS, o None si no hay."""
    try:
        exif = PILImage.open(path)._getexif() or {}
    except Exception:
        return None
    gps = exif.get(34853)
    if not gps or 6 not in gps:
        return None
    alt = float(gps.get(6, 0.0))
    if gps.get(5, 0) == 1:
        alt = -alt
    return alt


def sharpness(path: Path) -> float:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    # reduce para que sea rapido y estable
    h, w = img.shape
    scale = 1024.0 / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tower", default="T02")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--input", type=Path, default=None,
                    help="default: data/raw/<tower>/panoramic")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: artifacts/best<n>_<tower>")
    args = ap.parse_args()

    inp = args.input or (REPO / "data" / "raw" / args.tower / "panoramic")
    out = args.out or (REPO / "artifacts" / f"best{args.n}_{args.tower}")

    imgs = sorted(list(inp.glob("*.JPG")) + list(inp.glob("*.jpg")))
    if not imgs:
        raise SystemExit(f"No se encontraron .JPG en {inp}")
    print(f"[1/3] {len(imgs)} panoramicas en {inp} -> midiendo nitidez y GPS...")

    recs = []
    for p in imgs:
        recs.append({"path": p, "name": p.name,
                     "sharp": sharpness(p), "alt": read_alt(p)})

    gps_ok = sum(1 for r in recs if r["alt"] is not None)

    # agrupar por anillo de altitud (redondeo a 0.1 m). Sin GPS -> un solo grupo.
    rings = defaultdict(list)
    for r in recs:
        key = round(r["alt"], 1) if r["alt"] is not None else None
        rings[key].append(r)
    for g in rings.values():
        g.sort(key=lambda r: r["sharp"], reverse=True)

    # round-robin entre anillos, tomando la mas nitida disponible de cada uno
    print(f"[2/3] {len(rings)} anillo(s) de altitud; seleccionando {args.n} "
          f"(round-robin por nitidez)...")
    order = sorted(rings.keys(), key=lambda k: (k is None, k))
    selected, idx = [], {k: 0 for k in rings}
    while len(selected) < args.n:
        progressed = False
        for k in order:
            if idx[k] < len(rings[k]):
                selected.append(rings[k][idx[k]])
                idx[k] += 1
                progressed = True
                if len(selected) >= args.n:
                    break
        if not progressed:
            break  # no quedan mas imagenes

    # copiar al staging
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    for r in selected:
        shutil.copy2(r["path"], out / r["name"])

    sharps = np.array([r["sharp"] for r in selected], dtype=float)
    report = {
        "tower": args.tower,
        "n_requested": args.n,
        "n_selected": len(selected),
        "source_total": len(imgs),
        "gps_available": gps_ok,
        "sharpness_min": float(sharps.min()),
        "sharpness_max": float(sharps.max()),
        "sharpness_mean": float(sharps.mean()),
        "selected": [{"name": r["name"], "sharp": round(r["sharp"], 2),
                      "alt": r["alt"]} for r in selected],
    }
    rep_path = REPO / "artifacts" / f"best{args.n}_{args.tower}_selection.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"[3/3] {len(selected)} copiadas a {out}")
    print(f"      reporte: {rep_path}")


if __name__ == "__main__":
    main()
