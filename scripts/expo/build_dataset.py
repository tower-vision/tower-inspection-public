"""Exporta los ejemplos del paso "Dataset" de la exposición.

Uso, desde la raíz del proyecto:
    .venv/bin/python scripts/expo/build_dataset.py

Escribe ``expo/data/dataset/`` (imágenes de 1024 × 768 px) y ``expo/data/dataset.js``.
Muestra tres tipos de muestra con pocos ejemplos fijos:

- fotos reales de dron, una por torre;
- máscaras de la torre propuestas por SAM 3 (``data/annotations/segmentation``);
- etiquetas a mano: la máscara revisada y rellenada (``data/revision_rellenas/final``)
  y los centros de daño marcados en el visor.

Los conteos del panel se calculan con los mismos archivos.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from config.dataset import CENTER_METADATA

RAW = ROOT / "data/raw"
SAM = ROOT / "data/annotations/segmentation"
REVISED = ROOT / "data/revision_rellenas/final"
OUT = ROOT / "expo/data/dataset"
JS = ROOT / "expo/data/dataset.js"

TILE = (1024, 768)          # tamaño de cada imagen exportada (4:3, como el escenario)
TOWER_RGB = (63, 208, 224)  # --tower de la app

# Una foto por torre, con la torre a media distancia y daños marcados a mano.
PHOTOS = [
    ("T01", "DJI_20261001113350_0754_D.JPG"),
    ("T02", "DJI_20261008114019_0218_D.JPG"),
    ("T04", "DJI_20260803131745_0068_D.JPG"),
    ("T05", "DJI_20260918112137_0613_D.JPG"),
]
# De estas fotos se muestran de cerca los centros marcados a mano.
MANUAL_ZOOM = ["T01", "T04"]
MANUAL_CROP = (768, 576)
def save(img: Image.Image, name: str) -> str:
    img.convert("RGB").resize(TILE, Image.LANCZOS).save(OUT / name, quality=82, optimize=True)
    return f"data/dataset/{name}"


def fit(img: Image.Image) -> Image.Image:
    """Recorta al centro para llevar la foto a 4:3 sin deformarla."""
    w, h = img.size
    tw = min(w, round(h * TILE[0] / TILE[1]))
    th = round(tw * TILE[1] / TILE[0])
    x0, y0 = (w - tw) // 2, (h - th) // 2
    return img.crop((x0, y0, x0 + tw, y0 + th))


def overlay(photo: Image.Image, mask_path: Path, alpha: float) -> Image.Image:
    """La foto oscurecida, con la máscara pintada del color de la torre."""
    base = np.asarray(photo, dtype=np.float32)
    mask = np.asarray(Image.open(mask_path).convert("L").resize(photo.size), dtype=np.float32)[..., None] / 255
    dark = base * 0.55
    tint = dark * (1 - alpha) + np.array(TOWER_RGB, np.float32) * alpha
    return Image.fromarray((dark * (1 - mask) + tint * mask).clip(0, 255).astype(np.uint8))


def densest(points: list, size: tuple[int, int], crop: tuple[int, int], margin: int = 50) -> tuple[int, int]:
    """Esquina de la ventana del tamaño crop que contiene más puntos."""
    P = np.asarray(points, dtype=float).reshape(-1, 2)
    best, corner = -1, (0, 0)
    for x0 in range(0, size[0] - crop[0] + 1, 32):
        for y0 in range(0, size[1] - crop[1] + 1, 32):
            inside = ((P[:, 0] >= x0 + margin) & (P[:, 0] < x0 + crop[0] - margin)
                      & (P[:, 1] >= y0 + margin) & (P[:, 1] < y0 + crop[1] - margin)).sum()
            if inside > best:
                best, corner = inside, (x0, y0)
    return corner


def in_crop(points: list, corner: tuple[int, int], crop: tuple[int, int]) -> list:
    """Puntos dentro del recorte, en coordenadas de la imagen exportada."""
    sx, sy = TILE[0] / crop[0], TILE[1] / crop[1]
    return [[round((x - corner[0]) * sx), round((y - corner[1]) * sy)]
            for x, y in points if corner[0] <= x < corner[0] + crop[0] and corner[1] <= y < corner[1] + crop[1]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with CENTER_METADATA.open(encoding="utf-8") as manifest:
        labels = {r["file_name"]: r for r in map(json.loads, manifest)}
    manual = [r for r in labels.values() if r.get("center_source") == "manual"]
    sam_jsons = sorted((SAM / "jsons").glob("*/*.json"))
    prompt = json.loads(sam_jsons[0].read_text())["prompt"]

    real, sam, hand = [], [], []
    for tower, name in PHOTOS:
        stem = name.rsplit(".", 1)[0]
        photo = Image.open(RAW / tower / "detection" / name).convert("RGB")
        assert photo.size == (4096, 3072) or photo.size[0] / photo.size[1] == TILE[0] / TILE[1], name
        score = max(d["score"] for d in json.loads((SAM / "jsons" / tower / f"{stem}.json").read_text())["detections"])
        real.append({"src": save(photo, f"real_{tower}.jpg"), "tag": f"{tower} · foto de dron"})
        sam.append({"src": save(overlay(photo, SAM / "images" / tower / f"{stem}.png", 0.62), f"sam_{tower}.jpg"),
                    "tag": f"{tower} · SAM 3 · score {score:.2f}"})
        if tower in MANUAL_ZOOM:
            hand.append({"src": save(overlay(photo, REVISED / tower / f"{name}.png", 0.42), f"mask_{tower}.jpg"),
                         "tag": f"{tower} · máscara revisada"})
    for tower, name in PHOTOS:
        if tower not in MANUAL_ZOOM:
            continue
        row = labels[f"{tower}/detection/{name}"]
        assert row["center_source"] == "manual", name
        pts = row["objects"]["center"]
        corner = densest(pts, (row["width"], row["height"]), MANUAL_CROP)
        photo = Image.open(RAW / tower / "detection" / name).convert("RGB")
        crop = photo.crop((*corner, corner[0] + MANUAL_CROP[0], corner[1] + MANUAL_CROP[1]))
        shown = in_crop(pts, corner, MANUAL_CROP)
        hand.append({"src": save(crop, f"centers_{tower}.jpg"), "tag": f"{tower} · {len(shown)} centros a mano", "cross": shown})

    data = {
        "tile": list(TILE),
        "prompt": prompt,
        "totales": {
            "fotos": len(sam_jsons),
            "torres": len({p.parent.name for p in sam_jsons}),
            "mascaras_revisadas": len(list(REVISED.glob("*/*.png"))),
            "revisadas": len(manual),
            "centros": sum(len(r["objects"]["center"]) for r in manual),
        },
        "grupos": {"reales": real, "sam": sam, "mano": hand},
    }
    JS.write_text("window.DATASET = " + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8")
    print(f"Escribí {JS.relative_to(ROOT)} y {len(list(OUT.glob('*.jpg')))} imágenes en {OUT.relative_to(ROOT)}.")


if __name__ == "__main__":
    sys.exit(main())
