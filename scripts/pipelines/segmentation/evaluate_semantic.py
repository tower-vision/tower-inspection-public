r"""Evalúa checkpoints de YOLO-seg como segmentación semántica de la torre.

El mAP de Ultralytics trata cada componente conexa de la máscara como una
instancia. Este script compara, en cambio, la máscara completa predicha contra la
máscara revisada, a resolución original, y reporta IoU, Dice, precisión y recall
de píxeles. Para cada umbral de confianza calcula dos modos:

- union: une todas las instancias con confianza >= umbral.
- top1: usa solo la instancia de mayor confianza (lo que hace hoy la expo).

Desde la raíz, con las máscaras descargadas (download_dataset.py --segmentation):
    .venv/bin/python scripts/pipelines/segmentation/evaluate_semantic.py \
      --weights yolo26l=weights/segmentation/yolo26l_seg_1056_seed42/best.pt \
                yolo26m=weights/segmentation/yolo26m_seg_1056_seed42/best.pt \
      --split val --conf 0.1 0.15 0.25 --device 0

Guarda en --output un CSV por imagen (per_image.csv) y el resumen (summary.csv).
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.dataset import SPLIT_TOWERS
from src.data.segmentation import default_masks_dir
from src.preprocessing.segmentation.split import split_data


def read_image(path: Path, flags: int) -> np.ndarray:
    """Lee con OpenCV admitiendo rutas con caracteres no ASCII en Windows."""
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
    if image is None:
        raise OSError(f"No se pudo leer {path}")
    return image


def scores(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Conteos y métricas de píxeles entre dos máscaras booleanas."""
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        "dice": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0,
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "recall": tp / (tp + fn) if tp + fn else 1.0,
    }


def instance_masks(result, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Máscaras de instancia binarias a resolución original y sus confianzas."""
    if result.masks is None or len(result.boxes) == 0:
        return np.zeros((0, *shape), bool), np.zeros(0)
    masks = result.masks.data.cpu().numpy() > 0.5  # retina_masks: tamaño original
    if masks.shape[1:] != shape:
        masks = np.stack(
            [cv2.resize(m.astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
             for m in masks]
        )
    return masks, result.boxes.conf.cpu().numpy()


def evaluate(model, name: str, records: list[dict], args) -> list[dict]:
    rows = []
    for record in tqdm(records, desc=name, unit="imagen"):
        image = read_image(record["image"], cv2.IMREAD_COLOR)
        gt = read_image(record["mask"], cv2.IMREAD_GRAYSCALE) > 0
        if gt.shape != image.shape[:2]:
            raise ValueError(
                f"Tamaños distintos: {record['image']} {image.shape[:2]} vs máscara {gt.shape}"
            )
        result = model.predict(
            image,
            imgsz=args.imgsz,
            conf=min(args.conf),
            device=args.device,
            retina_masks=True,
            verbose=False,
        )[0]
        masks, confs = instance_masks(result, gt.shape)
        base = {"model": name, "tower": record["tower"], "image": record["image"].name}
        for conf in args.conf:
            keep = confs >= conf
            union = masks[keep].any(axis=0) if keep.any() else np.zeros_like(gt)
            top1 = masks[confs.argmax()] if keep.any() else np.zeros_like(gt)
            for mode, pred in (("union", union), ("top1", top1)):
                rows.append(
                    {**base, "conf": conf, "mode": mode,
                     "n_instances": int(keep.sum()), **scores(pred, gt)}
                )
    return rows


def summarize(per_image: pd.DataFrame) -> pd.DataFrame:
    """Media por imagen y métricas globales (sumando píxeles de todo el split)."""
    groups = per_image.groupby(["model", "mode", "conf"], sort=False)
    summary = groups[["iou", "dice", "precision", "recall"]].mean().add_prefix("mean_")
    summary["iou_p10"] = groups["iou"].quantile(0.1)
    totals = groups[["tp", "fp", "fn"]].sum()
    summary["global_iou"] = totals.tp / (totals.tp + totals.fp + totals.fn)
    summary["global_dice"] = 2 * totals.tp / (2 * totals.tp + totals.fp + totals.fn)
    summary["mean_instances"] = groups["n_instances"].mean()
    return summary.reset_index()


def parse_weights(values: list[str]) -> dict[str, Path]:
    weights = {}
    for value in values:
        name, sep, path = value.partition("=")
        path = Path(path if sep else name)
        name = name if sep else path.parent.parent.name or path.stem
        if not path.is_file():
            raise SystemExit(f"No existe el checkpoint: {path}")
        if name in weights:
            raise SystemExit(f"Nombre repetido: {name}; usá nombre=ruta")
        weights[name] = path
    return weights


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--weights", nargs="+", required=True,
        help="Checkpoints de YOLO-seg, como ruta o nombre=ruta.",
    )
    parser.add_argument("--split", choices=tuple(SPLIT_TOWERS), default="val")
    parser.add_argument("--images", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--masks", type=Path, default=None)
    parser.add_argument("--imgsz", type=int, default=1056)
    parser.add_argument(
        "--conf", type=float, nargs="+", default=[0.1, 0.25, 0.5],
        help="Umbrales de confianza a evaluar.",
    )
    parser.add_argument("--device", default="cpu", help="cpu, mps o 0 para CUDA.")
    parser.add_argument("--limit", type=int, default=None, help="Solo las primeras N imágenes.")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/segmentation/semantic_eval"
    )
    args = parser.parse_args()

    from ultralytics import YOLO

    weights = parse_weights(args.weights)
    masks_dir = args.masks or default_masks_dir(args.images)
    towers = SPLIT_TOWERS[args.split]
    missing = [t for t in towers if not (masks_dir / t).is_dir()]
    if missing:
        raise SystemExit(
            f"Faltan máscaras de {', '.join(missing)} en {masks_dir}. Ejecutá "
            "scripts/download/download_dataset.py --segmentation"
        )
    records = split_data(masks_dir, args.images, {args.split: towers})[args.split]
    records = records[: args.limit]

    rows = []
    for name, path in weights.items():
        rows += evaluate(YOLO(str(path)), name, records, args)

    per_image = pd.DataFrame(rows)
    summary = summarize(per_image)
    args.output.mkdir(parents=True, exist_ok=True)
    per_image.to_csv(args.output / "per_image.csv", index=False)
    summary.to_csv(args.output / "summary.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(f"\n{args.split} ({', '.join(towers)}): {len(records)} imágenes")
        print(summary.round(4).to_string(index=False))
    print(f"\nResultados en {args.output}")


if __name__ == "__main__":
    main()
