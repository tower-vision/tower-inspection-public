"""Control de etiquetas sin modificar píxeles. Fusiona sólo trazos continuos."""

import json
from concurrent.futures import ThreadPoolExecutor
from os.path import relpath

import cv2
import numpy as np
from PIL import Image

from scripts.labeling.train_variants import load
from scripts.labeling.wear_trial import DARK, ROOT, cohort, storage


def continuous(diff, points):
    # Cerrar interrupciones pequeñas y exigir dos componentes sustanciales.
    support = (diff >= 10).astype("uint8")
    closed = cv2.morphologyEx(
        support, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )
    _, cc = cv2.connectedComponents(closed)
    a, b = [cc[y, x] for x, y in points]
    if not a or not b:
        raise ValueError("Centro sin señal")
    return (
        a == b or min(np.count_nonzero((cc == k) & (support > 0)) for k in (a, b)) < 13
    )


def relabel(row, parent, out):
    folder = DARK.parent / row["image_root"]
    pairs = [m for m in row["marks"] if len(m["centers"]) == 2]
    if pairs:
        photo = load(parent)
        with Image.open(folder / row["file_name"]) as im:
            for m in pairs:
                x, y = m["anchor"]
                box = x - 72, y - 72, x + 72, y + 72
                change = photo[y - 72 : y + 72, x - 72 : x + 72].astype(
                    float
                ) - np.asarray(im.crop(box))
                diff = change @ [0.299, 0.587, 0.114]
                local = [(a - x + 72, b - y + 72) for a, b in m["centers"]]
                if continuous(diff, local):
                    # Retener el punto ya validado con más contraste de vecindad.
                    j = np.argmax(
                        [diff[b - 2 : b + 3, a - 2 : a + 3].mean() for a, b in local]
                    )
                    m["centers"] = [m["centers"][j]]
    strokes = [m["centers"] for m in row["marks"]]
    return dict(
        row,
        image_root=relpath(folder, out),
        generation={
            "mode": "connected",
            "reference_sha256": row["sha256"],
            "kernel": 7,
            "threshold": 10,
            "min_area": 13,
        },
        stroke_centers=strokes,
        objects={
            **parent["objects"],
            "center": parent["objects"]["center"] + [p for c in strokes for p in c],
        },
    )


def main():
    sources = cohort()
    out = ROOT / "connected"
    out.mkdir(exist_ok=False, parents=True)

    def make(r):
        return relabel(r, sources[r["tower_id"], r["source_file_name"]], out)

    with ThreadPoolExecutor(3) as pool:
        records = list(pool.map(make, storage.read_label_rows(DARK)[:300]))
    print(sum(len(c) for r in records for c in r["stroke_centers"]))
    storage.atomic_write(
        out / "metadata_center.jsonl", "".join(json.dumps(r) + "\n" for r in records)
    )


if __name__ == "__main__":
    main()
