"""Genera las figuras de docs/preprocesado.md con imágenes y cajas del inventario.

Ejecutar desde la raíz: .venv/bin/python scripts/generate_preprocessing_figures.py
Solo escribe figuras y su procedencia en docs/figures/; no prepara el dataset.
"""

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "tower-preprocessing-mpl")
)

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.dataset import SPLIT_TOWERS

METADATA = ROOT / "artifacts" / "metadata.jsonl"
IMAGES = ROOT / "data" / "raw"
OUTPUT = ROOT / "docs" / "figures"
LANDSCAPE = "T05/zoom/video_frame__DJI_20260918113508_0618_D__t5.37s.png"
PORTRAIT = (
    "T04/zoom/camera_crop__DJI_20260803131713_0052_D__bbox1448-250-2648-2750.png"
)
BOX_INDEX = 0
DETAIL = (980, 540, 1370, 1120)
SIZE = 1024
INK = "#17324D"
CYAN = "#00BCD4"
POSITIVE = "#218779"
NEGATIVE = "#467DB3"
PENDING = "#E8B35D"
EXCLUDED = "#BCC5CD"


def square_letterbox(image):
    """Ejemplo geométrico sin aumentos: resize proporcional y padding centrado."""
    height, width = image.shape[:2]
    ratio = min(SIZE / width, SIZE / height)
    resized = (round(width * ratio), round(height * ratio))
    dw, dh = (SIZE - resized[0]) / 2, (SIZE - resized[1]) / 2
    left, right = round(dw - 0.1), round(dw + 0.1)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    output = cv2.copyMakeBorder(
        cv2.resize(image, resized, interpolation=cv2.INTER_LINEAR),
        top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    return output, {
        "ratio": ratio,
        "resized_wh": list(resized),
        "padding_ltrb": [left, top, right, bottom],
    }


def draw_boxes(ax, boxes, ratio=1, left=0, top=0):
    for x, y, width, height in boxes:
        ax.add_patch(Rectangle(
            (x * ratio + left, y * ratio + top), width * ratio, height * ratio,
            fill=False, edgecolor=CYAN, linewidth=1.4,
        ))


def save(fig, name):
    options = {"pil_kwargs": {"quality": 93, "subsampling": 0}} if name.endswith(".jpg") else {}
    fig.savefig(OUTPUT / name, dpi=140, facecolor="white", **options)
    plt.close(fig)


def make_image_flow(records, images):
    fig, axes = plt.subplots(2, 3, figsize=(16, 12))
    fig.subplots_adjust(left=0.035, right=0.975, top=0.86, bottom=0.13, hspace=0.48, wspace=0.15)
    fig.suptitle("Del archivo del inventario a la entrada del detector", x=0.5, y=0.97,
                 fontsize=22, weight="bold", color=INK)
    for column, heading in enumerate([
        "1. Imagen de trabajo", "2. Exportación YOLO", "3. Cargador del modelo (ilustración)",
    ]):
        fig.text((0.185, 0.505, 0.825)[column], 0.915, heading,
                 ha="center", fontsize=13, weight="bold", color=INK)
    transforms = {}
    for row, name in enumerate([LANDSCAPE, PORTRAIT]):
        record, source = records[name], images[name]
        output, params = square_letterbox(source)
        transforms[name] = params
        width, height = record["width"], record["height"]
        for column in [0, 1]:
            axes[row, column].imshow(source)
            draw_boxes(axes[row, column], record["objects"]["bbox"])
        axes[row, 0].set_title(
            f"{record['tower_id']} · {'fotograma' if row == 0 else 'recorte'} existente\n"
            f"{width} × {height} px", fontsize=12, color=INK, pad=12,
        )
        axes[row, 1].set_title(
            f"Mismo archivo · {width} × {height} px\n+ .txt con {len(record['objects']['bbox'])} cajas normalizadas",
            fontsize=12, color=INK, pad=12,
        )
        axes[row, 2].imshow(output)
        left, top, right, bottom = params["padding_ltrb"]
        resized_width, resized_height = params["resized_wh"]
        draw_boxes(axes[row, 2], record["objects"]["bbox"], params["ratio"], left, top)
        axes[row, 2].add_patch(Rectangle(
            (left, top), resized_width, resized_height,
            fill=False, edgecolor="#F3BD69", linestyle="--", linewidth=1,
        ))
        padding = f"{top} px arriba y abajo" if top else f"{left} px a cada lado"
        axes[row, 2].set_title(
            f"1024 × 1024 px · contenido {resized_width} × {resized_height}\nRelleno gris: {padding}",
            fontsize=12, color=INK, pad=12,
        )
        for ax in axes[row]:
            ax.axis("off")
    fig.text(0.5, 0.07, "Las cajas celestes son superposiciones de esta figura; el modelo recibe los píxeles sin cajas dibujadas.",
             ha="center", fontsize=12, color=INK)
    fig.text(0.5, 0.038, "Ejemplo cuadrado sin aumentos. La exportación conserva la imagen; el cargador ajusta imagen y cajas juntas.",
             ha="center", fontsize=11, color=INK)
    save(fig, "preprocesado_imagenes.jpg")
    return transforms


def make_label_figure(record, source):
    x, y, width, height = record["objects"]["bbox"][BOX_INDEX]
    xc, yc = x + width / 2, y + height / 2
    values = [xc / record["width"], yc / record["height"],
              width / record["width"], height / record["height"]]
    fig, axes = plt.subplots(1, 3, figsize=(17, 7), gridspec_kw={"width_ratios": [1.3, 0.9, 1.1]})
    fig.subplots_adjust(left=0.035, right=0.98, top=0.80, bottom=0.15, wspace=0.30)
    fig.suptitle("Una caja: píxeles del JSONL → cinco valores en YOLO", y=0.965,
                 fontsize=22, weight="bold", color=INK)
    axes[0].imshow(source)
    draw_boxes(axes[0], [[x, y, width, height]])
    axes[0].add_patch(Rectangle(
        (DETAIL[0], DETAIL[1]), DETAIL[2] - DETAIL[0], DETAIL[3] - DETAIL[1],
        fill=False, edgecolor="#E5A843", linewidth=1.4, linestyle="--",
    ))
    axes[0].set_title("T05 · 3840 × 2160 px\nSe destaca 1 de las 9 cajas existentes", fontsize=12, color=INK)
    axes[0].axis("off")
    axes[1].imshow(source)
    axes[1].set_xlim(DETAIL[0], DETAIL[2])
    axes[1].set_ylim(DETAIL[3], DETAIL[1])
    draw_boxes(axes[1], [[x, y, width, height]])
    axes[1].scatter([x], [y], s=28, color=CYAN)
    axes[1].scatter([xc], [yc], s=85, color=CYAN, marker="+")
    axes[1].annotate("(x, y)", (x, y), xytext=(-45, 20), textcoords="offset points",
                     color=INK, fontsize=11, backgroundcolor="white",
                     arrowprops={"arrowstyle": "->", "color": CYAN})
    axes[1].annotate("", (x, y + height + 25), (x + width, y + height + 25),
                     arrowprops={"arrowstyle": "<->", "color": CYAN})
    axes[1].text(xc, y + height + 50, f"w = {width}", ha="center", fontsize=10,
                 color=INK, backgroundcolor="white")
    axes[1].annotate("", (x + width + 40, y), (x + width + 40, y + height),
                     arrowprops={"arrowstyle": "<->", "color": CYAN})
    axes[1].text(x + width + 55, yc, f"h = {height}", rotation=90, va="center",
                 color=INK, fontsize=10, backgroundcolor="white")
    axes[1].set_title("Detalle ampliado solo para explicar\nEl origen (0, 0) sigue en la imagen completa", fontsize=12, color=INK)
    axes[1].axis("off")
    axes[2].axis("off")
    axes[2].text(0, 0.96, "Caja en el JSONL", fontsize=14, weight="bold", color=INK)
    axes[2].text(0, 0.88, f"[x, y, w, h] = [{x}, {y}, {width}, {height}]\n"
                 f"Centro = ({xc:g}, {yc:g}) px", fontsize=11.5, color=INK, linespacing=1.6, va="top")
    axes[2].text(0, 0.67, "Valores de la fila YOLO", fontsize=14, weight="bold", color=INK)
    keys = ["class_id", "xc_px / W", "yc_px / H", "w_px / W", "h_px / H"]
    table_values = ["0", *[f"{value:.8f}" for value in values]]
    axes[2].text(0, 0.57, "\n".join(f"{key:<13} {value}" for key, value in zip(keys, table_values)),
                 fontsize=12, family="monospace", color=INK, linespacing=1.9, va="top")
    axes[2].text(0, 0.07, "Clase única: coating_loss\nSin confianza, máscaras ni severidad en el .txt.",
                 fontsize=11, color=INK, linespacing=1.5)
    fig.text(0.5, 0.055, "La normalización usa el ancho y el alto del archivo completo, antes del resize y del padding.",
             ha="center", fontsize=12, color=INK)
    save(fig, "preprocesado_labels.jpg")
    return "0 " + " ".join(f"{value:.8f}" for value in values)


def summarize(rows, towers):
    group = [r for r in rows if r["tower_id"] in towers]
    reviewed = [r for r in group if r["status"] == "reviewed"]
    return {
        "towers": towers,
        "inventory": len(group),
        "reviewed": len(reviewed),
        "positive": sum(bool(r["objects"]["bbox"]) for r in reviewed),
        "negative": sum(not r["objects"]["bbox"] for r in reviewed),
        "needs_review": sum(r["status"] == "needs_review" for r in group),
        "pending": sum(r["status"] == "pending" for r in group),
        "boxes_reviewed": sum(len(r["objects"]["bbox"]) for r in reviewed),
    }


def make_split_figure(stats):
    fig, ax = plt.subplots(figsize=(14, 6.4))
    fig.subplots_adjust(left=0.20, right=0.97, top=0.73, bottom=0.25)
    fig.suptitle("Los splits se definen por torre", y=0.96, fontsize=23, weight="bold", color=INK)
    included = sum(stats[s]["inventory"] for s in SPLIT_TOWERS)
    exported = sum(stats[s]["reviewed"] for s in SPLIT_TOWERS)
    total = sum(group["inventory"] for group in stats.values())
    fig.text(0.5, 0.87, f"{total} registros → {included} en torres incluidas → {exported} con estado reviewed",
             ha="center", fontsize=14, color=INK)
    labels = []
    for index, (split, group) in enumerate(stats.items()):
        labels.append(f"{split}\n{', '.join(group['towers'])}")
        if split == "excluida":
            ax.barh(index, group["inventory"], color=EXCLUDED, height=0.58)
            caption = f"{group['inventory']} fuera del experimento"
        else:
            offset = 0
            for key, color in [("positive", POSITIVE), ("negative", NEGATIVE), ("unreviewed", PENDING)]:
                count = group[key] if key != "unreviewed" else group["needs_review"] + group["pending"]
                ax.barh(index, count, left=offset, color=color, height=0.58)
                offset += count
            caption = f"{group['reviewed']} exportables / {group['inventory']} en inventario"
        ax.text(group["inventory"] + 6, index, caption, va="center", color=INK, fontsize=12)
    ax.set_yticks(range(len(labels)), labels, fontsize=12, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(g["inventory"] for g in stats.values()) * 1.7)
    ax.set_xlabel("Cantidad de imágenes", color=INK, fontsize=12)
    ax.set_xticks([0, 100, 200, 300, 400])
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, alpha=0.15)
    for spine in ax.spines.values():
        spine.set_visible(False)
    legend = [Rectangle((0, 0), 1, 1, color=color) for color in [POSITIVE, NEGATIVE, PENDING, EXCLUDED]]
    fig.legend(legend, ["reviewed · con cajas", "reviewed · sin cajas", "needs_review / pending", "Torre excluida"],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.085), frameon=False, fontsize=11)
    fig.text(0.5, 0.035, "Las fotos, los recortes y los fotogramas de una misma torre permanecen en el mismo split.",
             ha="center", fontsize=12, color=INK)
    save(fig, "preprocesado_splits.png")


def main():
    rows = [json.loads(line) for line in METADATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = {r["file_name"]: r for r in rows}
    images, sources = {}, []
    for name in [LANDSCAPE, PORTRAIT]:
        record = records[name]
        with Image.open(IMAGES / name) as source:
            images[name] = np.array(source.convert("RGB"))
        sources.append({
            "file_name": name, "source_sha256": hashlib.sha256((IMAGES / name).read_bytes()).hexdigest(),
            "tower_id": record["tower_id"], "status": record["status"],
            "dimensions_wh": [record["width"], record["height"]], "bbox_xywh": record["objects"]["bbox"],
        })
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    transforms = make_image_flow(records, images)
    label = make_label_figure(records[LANDSCAPE], images[LANDSCAPE])
    stats = {split: summarize(rows, towers) for split, towers in SPLIT_TOWERS.items()}
    included = {tower for towers in SPLIT_TOWERS.values() for tower in towers}
    excluded = sorted({r["tower_id"] for r in rows} - included)
    stats["excluida"] = summarize(rows, excluded)
    make_split_figure(stats)
    provenance = {
        "description": "Ejemplos geométricos y conteos para docs/preprocesado.md; no certifican la calidad de las anotaciones.",
        "metadata_file": "artifacts/metadata.jsonl", "metadata_sha256": hashlib.sha256(METADATA.read_bytes()).hexdigest(),
        "images_root": "data/raw", "generator": "scripts/generate_preprocessing_figures.py",
        "orientation": "Matriz original de píxeles, sin rotación EXIF.",
        "coordinate_convention": "bbox_xywh=[x,y,width,height] en píxeles; detail_crop_xyxy usa borde derecho/inferior exclusivo.",
        "sources": sources,
        "letterbox": {"target_wh": [SIZE, SIZE], "padding_rgb": [114, 114, 114],
                      "interpolation": "cv2.INTER_LINEAR", "auto": False, "scale_fill": False,
                      "center": True, "augment": False, "transforms": transforms},
        "label_example": {"file_name": LANDSCAPE, "box_index": BOX_INDEX,
                          "detail_crop_xyxy": list(DETAIL), "yolo_line": label},
        "splits": stats,
    }
    (OUTPUT / "preprocesado.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Figuras y procedencia guardadas en {OUTPUT}")


if __name__ == "__main__":
    main()
