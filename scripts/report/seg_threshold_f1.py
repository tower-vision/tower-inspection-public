"""F1 de instancias de YOLO-seg en validación para varios umbrales de confianza.

Cada máscara predicha se empareja con una máscara anotada si su IoU es al menos
0,5 (de mayor a menor confianza). Lee un dataset YOLO exportado con
src.preprocessing.segmentation.export_yolo y escribe un CSV por modelo y umbral.

    python scripts/report/seg_threshold_f1.py --data <dataset> \
        --weights yolo26s=weights/segmentation/search/yolo26s_seg_1056_seed42/best.pt
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CONFS = (0.001, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8)


SCALE = 4  # las máscaras se comparan a 1/4 de la resolución original


def rasterize(polygons, shape) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(xy / SCALE).astype(np.int32) for xy in polygons if len(xy) >= 3], 1)
    return m.astype(bool)


def gt_masks(label: Path, shape) -> list[np.ndarray]:
    h, w = shape
    small = (h // SCALE, w // SCALE)
    return [
        rasterize([np.array(line.split()[1:], float).reshape(-1, 2) * [w, h]], small)
        for line in label.read_text().split("\n") if line.strip()
    ]


def match(pred: list[np.ndarray], gt: list[np.ndarray], thr: float = 0.5) -> int:
    used, tp = set(), 0
    for p in pred:
        best, j = 0.0, None
        for k, g in enumerate(gt):
            if k in used:
                continue
            union = np.count_nonzero(p | g)
            iou = np.count_nonzero(p & g) / union if union else 0.0
            if iou > best:
                best, j = iou, k
        if j is not None and best >= thr:
            used.add(j)
            tp += 1
    return tp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", nargs="+", required=True, help="nombre=ruta")
    parser.add_argument("--imgsz", type=int, default=1056)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from ultralytics import YOLO

    images = sorted((args.data / "images/val").iterdir())
    rows = []
    for spec in args.weights:
        name, path = spec.split("=", 1)
        model = YOLO(path)
        cache = []
        for image in images:
            r = model.predict(str(image), imgsz=args.imgsz, conf=min(CONFS), verbose=False)[0]
            h, w = r.orig_shape
            gts = gt_masks(args.data / "labels/val" / f"{image.stem}.txt", (h, w))
            polys = r.masks.xy if r.masks is not None else []
            masks = [rasterize([xy], (h // SCALE, w // SCALE)) for xy in polys]
            cache.append((r.boxes.conf.cpu().numpy(), masks, gts))
        for c in CONFS:
            tp = n_pred = n_gt = 0
            for conf, masks, gts in cache:
                order = np.argsort(-conf)
                keep = [masks[i] for i in order if conf[i] >= c]
                tp += match(keep, gts)
                n_pred += len(keep)
                n_gt += len(gts)
            p = tp / n_pred if n_pred else 1.0
            rr = tp / n_gt
            rows.append(dict(model=name, conf=c, p50=p, r50=rr, f1_50=2 * p * rr / (p + rr) if p + rr else 0.0,
                             n_pred=n_pred, n_gt=n_gt))
        print(name, "listo")
    out = pd.DataFrame(rows)
    out.to_csv(args.output, index=False)
    best = out.loc[out.groupby("model").f1_50.idxmax()]
    print(best.to_string(index=False))


if __name__ == "__main__":
    main()
