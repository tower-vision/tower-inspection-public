"""mAP@5:10 de Center Voting en T02 a partir de un CSV de detecciones.

El CSV sale de scripts/pipelines/center_detection/inference.py con confianza
0,65 (columnas x, y, confidence, image_name). Reporta la AP por radio, el
mAP@5:10 total y por tipo de cámara (gran angular contra zoom y teleobjetivo).

    python scripts/report/ap_t02.py --detections artifacts/fusion/T02/final/detecciones_065.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.center_detection.metrics import average_precision, point_matches  # noqa: E402
from src.preprocessing.center_detection.split import load_center_regions  # noqa: E402

MANIFEST = ROOT / "data/annotations/center_detection/originals/metadata_center.jsonl"
SPARSE = ROOT / "artifacts/reconstruction/T02_dense_all/sparse/0"
F_REF = 2741.0  # focal de la gran angular en píxeles


def camera_types() -> dict[str, str]:
    """Nombre de foto -> 'gran angular' o 'zoom', según la focal de SfM."""
    import pycolmap

    model = pycolmap.Reconstruction(SPARSE)
    out = {}
    for image in model.images.values():
        cam = model.cameras[image.camera_id]
        focal = cam.mean_focal_length() * 4096 / cam.width
        out[Path(image.name).name] = "gran angular" if focal < 1.5 * F_REF else "zoom"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--radii", type=float, nargs="+", default=[5, 6, 7, 8, 9, 10, 20])
    args = parser.parse_args()

    det = pd.read_csv(args.detections)
    groups = dict(tuple(det.groupby("image_name")))
    truth = {Path(r.path).name: r for r in load_center_regions(MANIFEST, "test")}
    kinds = camera_types()
    names = sorted(truth)
    print(f"{len(names)} fotos de test, {sum(len(truth[n].points) for n in names)} centros")

    rows = []
    for radius in args.radii:
        for subset in ("todas", "gran angular", "zoom"):
            sel = [n for n in names if subset == "todas" or kinds.get(n) == subset]
            scores, labels, n_truth = [], [], 0
            for name in sel:
                d = groups.get(name)
                pts = d[["x", "y"]].to_numpy() if d is not None else np.empty((0, 2))
                conf = d.confidence.to_numpy() if d is not None else np.empty(0)
                s, lab = point_matches(pts, conf, truth[name].points, radius, truth[name].ignore_regions)
                scores.append(s), labels.append(lab)
                n_truth += len(truth[name].points)
            ap = average_precision(np.concatenate(scores), np.concatenate(labels), n_truth)
            rows.append(dict(radio=radius, fotos=subset, n=len(sel), ap=ap))
    table = pd.DataFrame(rows).pivot(index="radio", columns="fotos", values="ap")
    print(table.round(3))
    core = table.loc[[r for r in table.index if 5 <= r <= 10]].mean()
    print("mAP@5:10:", core.round(3).to_dict())


if __name__ == "__main__":
    main()
