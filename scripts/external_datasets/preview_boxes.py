#!/usr/bin/env python
r"""Genera una hoja PNG con cajas YOLO y muestra conteos por clase.
Lee data.yaml y <split>/images y labels; admite cajas y polígonos.

Desde la raíz, revisar una descarga externa:
    .venv/bin/python scripts/external_datasets/preview_boxes.py \
      data/external/raw/steel_structures_defects

Filtrar por nombre exacto de clase y elegir muestra, semilla y salida:
    .venv/bin/python scripts/external_datasets/preview_boxes.py \
      data/external/raw/steel_structures_defects \
      --with-class "surface peeling" --n 12 --seed 0 --out artifacts/preview_steel.png

Usar un nombre presente en data.yaml. Sin --out guarda artifacts/preview_<dataset>.png.
Los polígonos se dibujan mediante su caja envolvente. Ver opciones con --help.
"""
import argparse
import random
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

COLORS = [(255, 60, 60), (0, 200, 255), (255, 200, 0), (120, 255, 80), (200, 100, 255), (255, 140, 0)]
IMG_EXT = {".jpg", ".jpeg", ".png"}
CELL_W, CELL_H, CAPTION_H, COLS = 480, 440, 36, 4


def load_names(base):
    cfg = yaml.safe_load((base / "data.yaml").read_text())
    n = cfg["names"]
    return dict(enumerate(n)) if isinstance(n, list) else {int(k): v for k, v in n.items()}


def read_boxes(path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        cls, v = int(p[0]), list(map(float, p[1:]))
        if len(v) == 4:
            xc, yc, w, h = v
        else:  # poligono -> caja envolvente
            xs, ys = v[0::2], v[1::2]
            xc, yc = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            w, h = max(xs) - min(xs), max(ys) - min(ys)
        rows.append((cls, xc, yc, w, h))
    return rows


def collect(base):
    items = []
    for img_dir in sorted(base.glob("*/images")):
        lbl_dir = img_dir.parent / "labels"
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() in IMG_EXT:
                items.append((img.parent.parent.name, img, lbl_dir / (img.stem + ".txt")))
    return items


def class_stats(items, names):
    boxes, imgs, both = Counter(), Counter(), 0
    for _, _, lbl in items:
        classes = [r[0] for r in read_boxes(lbl)]
        boxes.update(classes)
        imgs.update(set(classes))
        both += len(set(classes)) > 1
    print(f"{len(items)} imagenes en total")
    for c in sorted(boxes):
        print(f"  clase {c} ({names.get(c, '?')}): {boxes[c]} cajas en {imgs[c]} imagenes")
    print(f"  imagenes con mas de una clase: {both}")


def draw_tile(img_path, boxes, names, caption):
    im = Image.open(img_path).convert("RGB")
    im.thumbnail((CELL_W, CELL_H))
    W, H = im.size
    d = ImageDraw.Draw(im)
    for cls, xc, yc, w, h in boxes:
        x0, y0, x1, y1 = (xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H
        d.rectangle([x0, y0, x1, y1], outline=COLORS[cls % len(COLORS)], width=2)
    tile = Image.new("RGB", (CELL_W, CELL_H + CAPTION_H), "white")
    tile.paste(im, ((CELL_W - W) // 2, 0))
    td = ImageDraw.Draw(tile)
    td.text((6, CELL_H + 4), caption[:70], fill="black")
    counts = Counter(r[0] for r in boxes)
    td.text((6, CELL_H + 18), "  ".join(f"{names.get(c, c)}={n}" for c, n in sorted(counts.items())), fill="black")
    return tile


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path, help="carpeta con data.yaml y train/valid/test")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--with-class", help="nombre de clase: solo imagenes que la contengan")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    names = load_names(args.dataset)
    items = collect(args.dataset)
    if not items:
        raise SystemExit(f"No encontre imagenes en {args.dataset}/*/images")
    class_stats(items, names)
    print("colores:", ", ".join(f"{names[c]}=rgb{COLORS[c % len(COLORS)]}" for c in sorted(names)))

    if args.with_class:
        wanted = {c for c, n in names.items() if n == args.with_class}
        if not wanted:
            raise SystemExit(f"Clase '{args.with_class}' no existe. Clases: {list(names.values())}")
        items = [it for it in items if wanted & {r[0] for r in read_boxes(it[2])}]
        print(f"{len(items)} imagenes contienen '{args.with_class}'")
    pick = random.Random(args.seed).sample(items, min(args.n, len(items)))

    tiles = [draw_tile(img, read_boxes(lbl), names, f"{split}/{img.name}") for split, img, lbl in pick]
    rows = (len(tiles) + COLS - 1) // COLS
    sheet = Image.new("RGB", (COLS * CELL_W, rows * (CELL_H + CAPTION_H)), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % COLS) * CELL_W, (i // COLS) * (CELL_H + CAPTION_H)))
    out = args.out or Path("artifacts") / f"preview_{args.dataset.name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print("guardado en", out)


if __name__ == "__main__":
    main()