"""Figura de votación multivista del informe (report/figures/12_fusion_multivista.jpg).

Lee las salidas de la fusión (hits.csv, labels.npy, danos_3d.csv y la nube en el
marco de la torre) y el modelo disperso de T02, y dibuja un daño confirmado (A) y
uno que detecta una sola foto (B).

    python scripts/report/fusion_figure.py --fusion artifacts/fusion/T02/final/salida_fusion --a 168 --b 110
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.fusion.geometry import apply_frame, camera_center, pose_cam_from_world  # noqa: E402
from src.fusion.plots import multiview_figure  # noqa: E402

PHOTOS = ROOT / "data/raw/T02/detection"
SPARSE = ROOT / "artifacts/reconstruction/T02_dense_all/sparse/0"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusion", type=Path, required=True)
    parser.add_argument("--a", type=int, required=True, help="grupo del daño confirmado")
    parser.add_argument("--b", type=int, required=True, help="grupo del daño de una sola foto")
    parser.add_argument("--azimuth", type=float, default=0.0)
    parser.add_argument("--half", type=int, default=160, help="medio lado del recorte en píxeles")
    parser.add_argument("--output", type=Path, default=ROOT / "report/figures/12_fusion_multivista.jpg")
    args = parser.parse_args()

    import pycolmap

    from src.reconstruction.sfm import tower_frame

    model = pycolmap.Reconstruction(SPARSE)
    frame = tower_frame(model)
    images = {Path(im.name).name: im for im in model.images.values()}
    hits = pd.read_csv(args.fusion / "hits.csv")
    ok = hits[hits.status == "ok"].reset_index(drop=True)
    ok["grupo"] = np.load(args.fusion / "labels.npy")
    damages = pd.read_csv(args.fusion / "danos_3d.csv").set_index("grupo")
    framed = np.load(args.fusion / "danos_marco_torre.npy")
    cloud = np.load(args.fusion / "nube_marco_torre.npy")[::3]

    points, rays, crops = {}, [], []
    for label, group in (("A", args.a), ("B", args.b)):
        row = damages.loc[group]
        points[label] = (framed[damages.index.get_loc(group)], bool(row.confirmado))
        best = ok[ok.grupo == group].sort_values("confidence", ascending=False).drop_duplicates("image")
        for i, hit in enumerate(best.sort_values("image").itertuples(), start=1):
            R, t = pose_cam_from_world(images[hit.image])
            center = apply_frame(frame, camera_center(R, t))[0]
            rays.append((label, center, str(i) if row.confirmado else ""))
            with Image.open(PHOTOS / hit.image) as photo:
                h = args.half
                crop = photo.convert("RGB").crop((int(hit.x) - h, int(hit.y) - h, int(hit.x) + h, int(hit.y) + h))
            if row.confirmado:
                title = f"(b) A, foto {i} · conf. {hit.confidence:.2f}".replace("0.", "0,")
            else:
                title = f"(c) B, única foto · conf. {hit.confidence:.2f}".replace("0.", "0,")
            crops.append((crop, title, bool(row.confirmado)))
        print(label, group, row[["fotos_detectado", "fotos_visible"]].to_dict(), list(best.image))

    fig = multiview_figure(cloud, frame, points, rays, crops, args.azimuth)
    fig.savefig(args.output, dpi=200, bbox_inches="tight", pad_inches=0.05)
    print("escrito", args.output)


if __name__ == "__main__":
    main()
