"""Exporta los datos de la app de la exposición para una foto de T02.

Uso, desde la raíz del proyecto:
    .venv/Scripts/python expo/build_data.py [--photo DJI_..._D.JPG]

Escribe ``expo/data/`` (foto, máscara, recorte y ``data.js``) y copia Plotly a
``expo/vendor/``. Todo queda precalculado: la app no corre modelos y se abre con
doble clic en ``expo/index.html``, sin conexión.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd
import plotly
import pycolmap
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cropping import Cropper  # noqa: E402
from src.cropping.geometry import grid_windows  # noqa: E402
from src.fusion import geometry as fg  # noqa: E402
from src.reconstruction.sfm import tower_frame  # noqa: E402

RAW = ROOT / "data/raw/T02"
RECON = ROOT / "artifacts/reconstruction"
FUSION = ROOT / "artifacts/fusion/T02"
DET_CSV = FUSION / "detecciones_resnet18_layer4_1024_reviewed_20261120_c0.4.csv"
CENTERS = ROOT / "data/annotations/center_detection/metadata_center.jsonl"
OUT = Path(__file__).resolve().parent
DATA = OUT / "data"
PHOTO_WIDTH = 2048          # ancho de la foto exportada (las coordenadas quedan en px originales)
VOXEL = 0.03                # submuestreo de la nube para que el 3D sea fluido


def exif_facts(path: Path) -> dict:
    """Modelo, focal equivalente, fecha y altura relativa (XMP de DJI) de la foto."""
    img = Image.open(path)
    exif = img.getexif()
    sub = exif.get_ifd(0x8769)
    raw = path.read_bytes()[:200_000].decode("latin-1")
    alt = re.search(r'RelativeAltitude="([-+\d.]+)"', raw)
    return dict(modelo=exif.get(0x0110), focal35=sub.get(0xA405), fecha=sub.get(0x9003),
                ancho=img.width, alto=img.height,
                altura=round(float(alt.group(1)), 1) if alt else None)


def structure_mask(name: str) -> np.ndarray:
    """Máscara de la torre del frente, bajada del dataset si falta."""
    rel = f"annotations/segmentation/masks/T02/{name}.png"
    local = ROOT / "data" / rel
    if not local.exists():
        hf_hub_download("tower-vision/tower-data", rel, repo_type="dataset", local_dir=ROOT / "data")
    return np.asarray(Image.open(local).convert("L"))


def frustum(model, image, size: float) -> np.ndarray:
    """Centro y cuatro esquinas de la pirámide de visión, en coordenadas de COLMAP."""
    cam = model.cameras[image.camera_id]
    R, t = fg.pose_cam_from_world(image)
    f, cx, cy = cam.params[0], cam.params[1], cam.params[2]
    corners = np.array([[0, 0], [cam.width, 0], [cam.width, cam.height], [0, cam.height]], float)
    rays = np.c_[(corners - (cx, cy)) / f, np.ones(4)] * size
    pts = np.vstack([np.zeros(3), rays])
    return (pts - t) @ R          # cámara → mundo: R^T (p - t)


def render_tower(X, C, dam, conf, cams) -> None:
    """Renders fijos de la torre para la portada y el cierre (PNG con fondo transparente)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def figure(P, elev, azim, size):
        fig = plt.figure(figsize=size, dpi=220)
        ax = fig.add_axes([0, 0, 1, 1], projection="3d")
        ax.set_axis_off()
        fig.patch.set_alpha(0)
        ax.patch.set_alpha(0)
        lo, hi = P.min(0), P.max(0)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(hi - lo, zoom=1.35)
        ax.view_init(elev=elev, azim=azim)
        return fig, ax

    def save(fig, name, pad=30):
        path = DATA / name
        fig.savefig(path, transparent=True)
        plt.close(fig)
        im = Image.open(path)
        x0, y0, x1, y1 = im.getchannel("A").point(lambda a: 255 if a > 8 else 0).getbbox()
        im.crop((max(x0 - pad, 0), max(y0 - pad, 0), x1 + pad, y1 + pad)).save(path, optimize=True)

    fig, ax = figure(X, 12, -58, (8, 14))
    ax.scatter(*X.T, c=C, s=1.4, linewidths=0, depthshade=False)
    ax.scatter(*dam[~conf].T, s=14, c="#FFC233", linewidths=0, depthshade=False)
    ax.scatter(*dam[conf].T, s=26, c="#7AA2FF", edgecolors="#0B0F12", linewidths=0.5, depthshade=False)
    save(fig, "torre_danos.png")

    P = np.r_[X, cams[:, :3]]
    fig, ax = figure(P, 14, -50, (10, 13))
    ax.scatter(*X.T, c=C, s=1.1, linewidths=0, depthshade=False)
    colors = {1: "#C4B5FD", 2: "#B8C4CE", 3: "#B8C4CE", 4: "#FFC233"}
    ax.scatter(*cams[:, :3].T, s=10, c=[colors[int(i)] for i in cams[:, 3]], linewidths=0, depthshade=False)
    save(fig, "reconstruccion.png")


def main(photo: str) -> None:
    for sub in ("data", "vendor"):
        (OUT / sub).mkdir(exist_ok=True)
    model = pycolmap.Reconstruction(RECON / "T02_dense_all/sparse/0")
    frame = tower_frame(model)
    index = fg.photo_index([RAW / "detection", RAW / "panoramic"])
    src = index[photo]
    image = model.find_image_with_name(photo)

    # 1. Foto
    facts = exif_facts(src)
    W, H = facts["ancho"], facts["alto"]
    with Image.open(src) as im:
        small = im.convert("RGB").resize((PHOTO_WIDTH, round(PHOTO_WIDTH * H / W)), Image.LANCZOS)
        small.save(DATA / "foto.jpg", quality=85)
        full = np.asarray(im.convert("RGB"))

    # 2. Segmentación: PNG con la torre coloreada y el resto transparente
    mask = structure_mask(photo) > 0
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    rgba[mask] = (63, 208, 224, 165)          # --tower
    Image.fromarray(rgba).resize(small.size, Image.NEAREST).save(DATA / "mascara.png", optimize=True)

    # 3. Recortes: grilla completa y ventanas que tocan la torre
    cropper = Cropper()
    cfg = cropper.config
    selected = {(w.x0, w.y0) for w in cropper.plan((H, W), mask.astype(np.uint8)).windows}
    windows = [[w.x0, w.y0, w.width, w.height, (w.x0, w.y0) in selected]
               for w in grid_windows(W, H, cfg.window, cfg.stride)]

    # 4. Detección: centros del modelo (umbral bajo, la app filtra) y anotación manual
    det = pd.read_csv(DET_CSV)
    det = det[det.image_name == photo]
    ann = pd.read_json(CENTERS, lines=True)
    ann = ann[ann.file_name.map(lambda f: Path(f).name) == photo]
    manual = ann.iloc[0].objects["center"] if len(ann) else []
    best = max((w for w in windows if w[4]), key=lambda w: (
        (det.x.between(w[0], w[0] + w[2]) & det.y.between(w[1], w[1] + w[3]) & (det.confidence >= 0.73)).sum()))
    x0, y0, ww, wh = best[:4]
    Image.fromarray(full[y0:y0 + wh, x0:x0 + ww]).save(DATA / "recorte.jpg", quality=88)

    # 5. Reconstrucción: nube de la torre y cámaras, en el marco de la torre
    tower = o3d.io.read_point_cloud(str(RECON / "T02_tower_mesh/cleaned.ply"))
    n_cloud = len(tower.points)
    view = tower.voxel_down_sample(VOXEL)
    xyz = fg.apply_frame(frame, np.asarray(view.points))
    rgb = (np.asarray(view.colors) * 255).astype(np.uint8)
    cams = []
    for im in model.images.values():
        c = fg.apply_frame(frame, fg.camera_center(*fg.pose_cam_from_world(im))[None])[0]
        cams.append([*np.round(c, 3), im.camera_id])
    fr = fg.apply_frame(frame, frustum(model, image, 0.35))

    # 6. Fusión: impactos de esta foto y daños 3D de toda la torre
    hits = pd.read_csv(FUSION / "hits.csv")
    mine = hits[(hits.image == photo) & (hits.status == "ok")]
    mine_xyz = fg.apply_frame(frame, mine[["X", "Y", "Z"]].to_numpy())
    dam = pd.read_csv(FUSION / "danos_3d.csv")
    dam_xyz = fg.apply_frame(frame, dam[["X", "Y", "Z"]].to_numpy())
    all_det = pd.read_csv(FUSION / "detecciones_resnet18_layer4_1024_reviewed_20261120_c0.73.csv")

    r3 = lambda a: np.round(np.asarray(a, float), 3).tolist()  # noqa: E731
    data = dict(
        foto=dict(nombre=photo, src="data/foto.jpg", w=W, h=H, **facts),
        mascara=dict(src="data/mascara.png", cobertura=round(float(mask.mean()), 3)),
        recortes=dict(ventana=cfg.window, paso=cfg.stride, ventanas=windows,
                      ejemplo=dict(src="data/recorte.jpg", x0=x0, y0=y0, w=ww, h=wh)),
        deteccion=dict(umbral=0.73, centros=[[round(x, 1), round(y, 1), round(c, 3)]
                                              for x, y, c in det[["x", "y", "confidence"]].to_numpy()],
                       manual=[[round(x, 1), round(y, 1)] for x, y in manual]),
        nube=dict(xyz=r3(xyz), rgb=rgb.ravel().tolist(), puntos=n_cloud),
        camaras=dict(centros=cams, foto=r3(fr)),
        fusion=dict(px=[[round(x, 1), round(y, 1)] for x, y in mine[["x", "y"]].to_numpy()],
                    xyz=r3(mine_xyz), danos=r3(dam_xyz), confirmado=dam.confirmado.astype(int).tolist()),
        totales=dict(fotos=len(set(all_det.image_name)), fotos_registradas=model.num_reg_images(),
                     detecciones=len(all_det), ubicadas=int((hits.status == "ok").sum()),
                     danos=len(dam), confirmados=int(dam.confirmado.sum())),
    )
    viewer = FUSION / "visor/index.html"
    if viewer.is_file():
        data["fusion"]["visor"] = "../" + viewer.relative_to(ROOT).as_posix()
    (DATA / "data.js").write_text("window.DATA = " + json.dumps(data, separators=(",", ":")) + ";\n",
                                  encoding="utf-8")
    shutil.copy(Path(plotly.__file__).parent / "package_data/plotly.min.js", OUT / "vendor/plotly.min.js")
    cams_near = np.array([c for c in cams if np.hypot(c[0], c[1]) < 4.5])
    render_tower(xyz, rgb / 255, dam_xyz, dam.confirmado.to_numpy(bool), cams_near)
    print(f"Listo: {photo} | {len(det)} centros | {len(xyz):,} puntos de nube | "
          f"{(DATA / 'data.js').stat().st_size / 1e6:.1f} MB de datos")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--photo", default="DJI_20261008114039_0228_D.JPG")
    main(ap.parse_args().photo)
