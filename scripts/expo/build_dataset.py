"""Exporta los ejemplos del paso "Dataset" de la exposición.

Uso, desde la raíz del proyecto:
    .venv/bin/python scripts/expo/build_dataset.py

Escribe ``expo/data/dataset/`` (imágenes de 1024 × 768 px) y ``expo/data/dataset.js``.
Muestra cuatro tipos de muestra con pocos ejemplos fijos:

- fotos reales de dron, una por torre;
- máscaras de la torre propuestas por SAM 3 (``data/annotations/segmentation``);
- etiquetas a mano: la máscara revisada y rellenada (``data/revision_rellenas/final``)
  y los centros de daño marcados en el visor (reetiquetado de Mathi);
- variantes con daño sintético del lote ``diversa_3000``, que se bajan de Hugging Face.

Los conteos del panel se calculan con los mismos archivos.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
SAM = ROOT / "data/annotations/segmentation"
REVISED = ROOT / "data/revision_rellenas/final"
CENTERS = ROOT / "data/annotations/center_detection/relabel_mathi/metadata_center.jsonl"
HF_REPO = "tower-vision/tower-data"
HF_SYNTHETIC = "synthetic/center_detection/mathi/diversa_3000"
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
# Dos variantes sintéticas cuya foto original está en data/raw. Los trazos son chicos y
# suaves: el recorte se centra en los más anchos y oscuros para que se vean.
SYNTHETIC = [
    "images/1087_T04_DJI_20260803131445_0007_D.tif",
    "images/1368_T01_DJI_20261001113350_0754_D.tif",
]
SYNTHETIC_CROP = (384, 288)


def strong(stroke: dict) -> bool:
    return stroke["width"] >= 20 and stroke["intensity"] >= 75 and stroke.get("color") != "light_gray"


def centered(points: list, size: tuple[int, int], crop: tuple[int, int]) -> tuple[int, int]:
    """Ventana con más puntos, corrida para que esos puntos queden en el centro."""
    x0, y0 = densest(points, size, crop, margin=40)
    P = np.asarray(points, dtype=float).reshape(-1, 2)
    inside = P[(P[:, 0] >= x0) & (P[:, 0] < x0 + crop[0]) & (P[:, 1] >= y0) & (P[:, 1] < y0 + crop[1])]
    cx, cy = inside.mean(axis=0)
    return (int(min(max(cx - crop[0] / 2, 0), size[0] - crop[0])),
            int(min(max(cy - crop[1] / 2, 0), size[1] - crop[1])))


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
    from huggingface_hub import hf_hub_download

    OUT.mkdir(parents=True, exist_ok=True)
    labels = {r["file_name"]: r for r in map(json.loads, CENTERS.open())}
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

    syn_rows = {r["file_name"]: r for r in map(json.loads, open(hf_hub_download(
        HF_REPO, f"{HF_SYNTHETIC}/metadata_center.jsonl", repo_type="dataset")))}
    synthetic = []
    for k, name in enumerate(SYNTHETIC, 1):
        row = syn_rows[name]
        variant = Image.open(hf_hub_download(HF_REPO, f"{HF_SYNTHETIC}/{name}", repo_type="dataset")).convert("RGB")
        original = Image.open(RAW / row["source_file_name"]).convert("RGB")
        assert variant.size == original.size, name
        pts = [p for stroke in row["stroke_centers"] for p in stroke]
        marked = [np.mean(c, axis=0).tolist() for s, c in zip(row["strokes"], row["stroke_centers"]) if strong(s)]
        corner = centered(marked, variant.size, SYNTHETIC_CROP)
        box = (*corner, corner[0] + SYNTHETIC_CROP[0], corner[1] + SYNTHETIC_CROP[1])
        shown = in_crop(pts, corner, SYNTHETIC_CROP)
        tower = row["tower_id"]
        synthetic.append({"src": save(original.crop(box), f"syn{k}_original.jpg"), "tag": f"{tower} · original"})
        synthetic.append({"src": save(variant.crop(box), f"syn{k}_sintetica.jpg"),
                          "tag": f"{tower} · {len(shown)} daños pintados", "ring": shown})
    # Orden en la grilla 2 × 2: arriba las dos originales, abajo las dos variantes.
    synthetic = [synthetic[0], synthetic[2], synthetic[1], synthetic[3]]

    data = {
        "tile": list(TILE),
        "prompt": prompt,
        "totales": {
            "fotos": len(sam_jsons),
            "torres": len({p.parent.name for p in sam_jsons}),
            "mascaras_revisadas": len(list(REVISED.glob("*/*.png"))),
            "revisadas": len(manual),
            "centros": sum(len(r["objects"]["center"]) for r in manual),
            "sinteticas": len(syn_rows),
            "trazos": sum(len(r["stroke_centers"]) for r in syn_rows.values()),
        },
        "grupos": {"reales": real, "sam": sam, "mano": hand, "sinteticas": synthetic},
    }
    JS.write_text("window.DATASET = " + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8")
    print(f"Escribí {JS.relative_to(ROOT)} y {len(list(OUT.glob('*.jpg')))} imágenes en {OUT.relative_to(ROOT)}.")


if __name__ == "__main__":
    sys.exit(main())
