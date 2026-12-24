"""Exporta los datos de la app de la exposición para una foto de T02.

Uso, desde la raíz del proyecto:
    .venv/bin/python scripts/expo/build_data.py [--photo DJI_..._D.JPG]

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
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import plotly
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))
from config.dataset import CENTER_METADATA
from scripts.expo.detector import (
    DET_CONF,
    DET_WEIGHTS,
    DETECTOR,
    FUS_EPS,
    MERGE_PX,
    SEG_CONF,
    SEG_IMGSZ,
    SEG_WEIGHTS,
)
from src.cropping import Cropper  # noqa: E402
from src.cropping.geometry import grid_windows  # noqa: E402

RAW = ROOT / "data/raw/T02"
RECON = ROOT / "artifacts/reconstruction"
FUSION = ROOT / "artifacts/fusion/T02"
OUT = ROOT / "expo"
DATA = OUT / "data"
PHOTO_WIDTH = 2048          # ancho de la foto exportada (las coordenadas quedan en px originales)
VOXEL = 0.03                # submuestreo de la nube para que el 3D sea fluido


def segment(path: Path) -> np.ndarray:
    """Máscara de la torre del frente predicha por YOLO26M-seg: unión de sus instancias."""
    from ultralytics import YOLO

    r = YOLO(str(SEG_WEIGHTS)).predict(str(path), imgsz=SEG_IMGSZ, conf=SEG_CONF,
                                       retina_masks=True, verbose=False)[0]
    if r.masks is None:
        raise RuntimeError(f"YOLO26M no segmentó torre en {path.name}.")
    return r.masks.data.cpu().numpy().any(0)


def export_mask(mask: np.ndarray, size: tuple[int, int]) -> None:
    """PNG con la torre coloreada y el resto transparente, al tamaño de la foto exportada."""
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    rgba[mask] = (63, 208, 224, 165)          # --tower
    Image.fromarray(rgba).resize(size, Image.NEAREST).save(DATA / "mascara.png", optimize=True)


def plan_windows(mask: np.ndarray, W: int, H: int):
    """Grilla completa de ventanas, marcando las que tocan la torre (las que se analizan)."""
    cropper = Cropper()
    cfg = cropper.config
    selected = {(w.x0, w.y0) for w in cropper.plan((H, W), mask.astype(np.uint8)).windows}
    windows = [[w.x0, w.y0, w.width, w.height, (w.x0, w.y0) in selected]
               for w in grid_windows(W, H, cfg.window, cfg.stride)]
    return cfg, windows


def segmentation_info(mask: np.ndarray, windows: list) -> dict:
    kept = sum(w[4] for w in windows)
    return dict(src="data/mascara.png", modelo="YOLO26M-seg", cobertura=round(float(mask.mean()), 3),
                ventanas=len(windows), con_torre=kept)


def update_segmentation(photo: str) -> None:
    """Rehace solo la segmentación (máscara, ventanas y porcentajes) sobre un data.js existente."""
    path = DATA / "data.js"
    data = json.loads(path.read_text(encoding="utf-8").removeprefix("window.DATA = ").rstrip().rstrip(";"))
    if data["foto"]["nombre"] != photo:
        raise ValueError(f"data.js es de {data['foto']['nombre']}, no de {photo}.")
    src = RAW / "detection" / photo
    if not src.is_file():
        src = next(RAW.rglob(photo))
    W, H = data["foto"]["w"], data["foto"]["h"]
    mask = segment(src)
    with Image.open(DATA / "foto.jpg") as small:
        export_mask(mask, small.size)
    cfg, windows = plan_windows(mask, W, H)
    ex = data["recortes"]["ejemplo"]
    if not any(w[4] and (w[0], w[1]) == (ex["x0"], ex["y0"]) for w in windows):
        c = np.array([p[:2] for p in data["deteccion"]["centros"]]).reshape(-1, 2)
        best = max((w for w in windows if w[4]), key=lambda w: (
            ((c[:, 0] >= w[0]) & (c[:, 0] < w[0] + w[2]) & (c[:, 1] >= w[1]) & (c[:, 1] < w[1] + w[3])).sum()))
        x0, y0, ww, wh = best[:4]
        with Image.open(src) as im:
            im.convert("RGB").crop((x0, y0, x0 + ww, y0 + wh)).save(DATA / "recorte.jpg", quality=88)
        ex = dict(src="data/recorte.jpg", x0=x0, y0=y0, w=ww, h=wh)
    data["mascara"] = segmentation_info(mask, windows)
    data["recortes"] = dict(ventana=cfg.window, paso=cfg.stride, ventanas=windows, ejemplo=ex)
    path.write_text("window.DATA = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
    kept = data["mascara"]["con_torre"]
    print(f"Listo: {photo} | torre en {mask.mean():.1%} de los píxeles | "
          f"{kept} de {len(windows)} ventanas con torre ({kept / len(windows):.0%})")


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


def frustum(model, image, size: float) -> np.ndarray:
    """Centro y cuatro esquinas de la pirámide de visión, en coordenadas de COLMAP."""
    from src.fusion import geometry as fg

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


def reference_points(photo: str) -> tuple[list, bool]:
    """El manifiesto también contiene propuestas de IA que siguen pendientes."""
    review = CENTER_METADATA.with_name("metadata_center_review.json")
    records = json.loads(review.read_text(encoding="utf-8"))["records"]
    key = f"T02/detection/{photo}"
    reviewed = any(r["file_name"] == key and r["status"] == "reviewed" for r in records)
    with CENTER_METADATA.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if row["file_name"] == key:
                return row["objects"]["center"], reviewed
    return [], False


def main(photo: str, device: str = "cpu") -> None:
    from src.fusion import geometry as fg
    from src.fusion.pipeline import damages_3d, lift, load_or_detect, load_scene

    scene = load_scene(RAW, RECON)
    model, frame, tower = scene.model, scene.frame, scene.tower
    photo_keys = [name for name, path in scene.index.items() if path.name == photo]
    if len(photo_keys) != 1:
        raise ValueError(f"Se esperaba una foto de detección registrada para {photo}.")
    photo_key = photo_keys[0]
    src, image = scene.index[photo_key], scene.images[photo_key]
    reference, reviewed = reference_points(photo)
    all_det = load_or_detect(scene, DET_WEIGHTS, FUSION, DET_CONF, MERGE_PX, device=device)
    det = all_det[all_det.image_name == photo_key]
    hits = lift(scene, all_det)
    dam, _ = damages_3d(scene, hits, eps=FUS_EPS, min_fotos=2)
    # PyTorch y COLMAP cargan runtimes OpenMP distintos en macOS.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        mask = pool.submit(segment, src).result()

    for sub in ("data", "vendor"):
        (OUT / sub).mkdir(exist_ok=True)

    # 1. Foto
    facts = exif_facts(src)
    W, H = facts["ancho"], facts["alto"]
    with Image.open(src) as im:
        small = im.convert("RGB").resize((PHOTO_WIDTH, round(PHOTO_WIDTH * H / W)), Image.LANCZOS)
        small.save(DATA / "foto.jpg", quality=85)
        full = np.asarray(im.convert("RGB"))

    # 2. Segmentación: PNG con la torre coloreada y el resto transparente
    export_mask(mask, small.size)

    # 3. Recortes: grilla completa y ventanas que tocan la torre
    cfg, windows = plan_windows(mask, W, H)

    # 4. Detección: ampliar la ventana con más centros del modelo final.
    best = max((w for w in windows if w[4]), key=lambda w: (
        (det.x.between(w[0], w[0] + w[2]) & det.y.between(w[1], w[1] + w[3])).sum()))
    x0, y0, ww, wh = best[:4]
    Image.fromarray(full[y0:y0 + wh, x0:x0 + ww]).save(DATA / "recorte.jpg", quality=88)

    # 5. Reconstrucción: nube de la torre y cámaras, en el marco de la torre
    n_cloud = len(tower.points)
    view = tower.voxel_down_sample(VOXEL)
    xyz = fg.apply_frame(frame, np.asarray(view.points))
    rgb = (np.asarray(view.colors) * 255).astype(np.uint8)
    cams = []
    for i in model.reg_image_ids():
        im = model.images[i]
        c = fg.apply_frame(frame, fg.camera_center(*fg.pose_cam_from_world(im))[None])[0]
        cams.append([*np.round(c, 3), im.camera_id])
    fr = fg.apply_frame(frame, frustum(model, image, 0.35))

    # 6. Fusión: impactos de esta foto y daños 3D de toda la torre
    mine = hits[(hits.image == photo_key) & (hits.status == "ok")]
    mine_xyz = fg.apply_frame(frame, mine[["X", "Y", "Z"]].to_numpy())
    dam_xyz = fg.apply_frame(frame, dam[["X", "Y", "Z"]].to_numpy())

    r3 = lambda a: np.round(np.asarray(a, float), 3).tolist()  # noqa: E731
    data = dict(
        foto=dict(nombre=photo, src="data/foto.jpg", w=W, h=H, **facts),
        mascara=segmentation_info(mask, windows),
        recortes=dict(ventana=cfg.window, paso=cfg.stride, ventanas=windows,
                      ejemplo=dict(src="data/recorte.jpg", x0=x0, y0=y0, w=ww, h=wh)),
        deteccion=dict(
            modelo=DETECTOR, umbral=DET_CONF, umbral_minimo=DET_CONF, radio=MERGE_PX,
            centros=[[round(x, 1), round(y, 1), round(c, 3)]
                     for x, y, c in det[["x", "y", "confidence"]].to_numpy()],
            referencia=[[round(x, 1), round(y, 1)] for x, y in reference],
            revisada=reviewed,
        ),
        nube=dict(xyz=r3(xyz), rgb=rgb.ravel().tolist(), puntos=n_cloud),
        camaras=dict(centros=cams, foto=r3(fr)),
        fusion=dict(px=[[round(x, 1), round(y, 1)] for x, y in mine[["x", "y"]].to_numpy()],
                    xyz=r3(mine_xyz), danos=r3(dam_xyz), confirmado=dam.confirmado.astype(int).tolist()),
        totales=dict(fotos=len(set(all_det.image_name)), fotos_registradas=model.num_reg_images(),
                     detecciones=len(all_det), ubicadas=int((hits.status == "ok").sum()),
                     danos=len(dam), confirmados=int(dam.confirmado.sum())),
    )
    cams_near = np.array([c for c in cams if np.hypot(c[0], c[1]) < 4.5])
    render_tower(xyz, rgb / 255, dam_xyz, dam.confirmado.to_numpy(bool), cams_near)
    (DATA / "data.js").write_text("window.DATA = " + json.dumps(data, separators=(",", ":")) + ";\n",
                                  encoding="utf-8")
    shutil.copy(Path(plotly.__file__).parent / "package_data/plotly.min.js", OUT / "vendor/plotly.min.js")
    print(f"Listo: {photo} | {len(det)} centros | {len(xyz):,} puntos de nube | "
          f"{(DATA / 'data.js').stat().st_size / 1e6:.1f} MB de datos")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--photo", default="DJI_20261008114039_0228_D.JPG")
    ap.add_argument("--device", default="cpu", help="dispositivo para la detección de centros")
    ap.add_argument("--solo-segmentacion", action="store_true",
                    help="rehace solo la máscara y las ventanas sobre el data.js existente")
    args = ap.parse_args()
    if args.solo_segmentacion:
        update_segmentation(args.photo)
    else:
        main(args.photo, args.device)
