"""Exporta las fotos y las etapas de "Ejecutar pipeline" (expo/pipeline.html).

Uso, desde la raíz del proyecto:
    .venv/bin/python expo/build_pipeline.py --n 10

Elige fotos del gran angular (cámara 2, la de poses confiables) con muchos centros
ubicados en la torre, salteando tomas consecutivas para que el fichero sea variado.
Para cada una corre YOLO26M-seg (el mejor modelo de segmentación del informe) y guarda
lo que calcula por dentro: la entrada, los tres mapas de características, los
prototipos de máscara con más peso, la máscara suave y la final.
Escribe ``expo/data/pipeline/`` y ``expo/data/pipeline.js``. Si faltan las tablas
históricas de fusión, reutiliza los centros y las vistas 3D de la demo publicada.
``--recalcular-fusion`` fuerza la preparación a partir de la reconstrucción local
de T02 y, si faltan las tablas históricas, pasa el detector por todo el vuelo.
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
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RAW = ROOT / "data/raw/T02"
FUSION = ROOT / "artifacts/fusion/T02"
HITS_CSV = FUSION / "hits.csv"
DET_CSV = FUSION / "detecciones_resnet18_layer4_1024_reviewed_20261120_c0.73.csv"
SEG_WEIGHTS = ROOT / "weights/segmentation/yolo26m_seg_1056_seed42/best.pt"
PUBLISHED = Path(__file__).resolve().parent / "data"
OUT = PUBLISHED
WIDTH = 1600            # ancho exportado: nítido en la carta del fichero y en el centro
POOL = 12               # se eligen 12 tomas variadas y el fichero muestra las primeras
MIN_GAP = 6             # tomas a menos de 6 fotos de distancia se parecen demasiado
IMGSZ = 1056            # resolución de entrada con la que se entrenó YOLO26M-seg
TOWER = (63, 208, 224)  # --tower


def facts(path: Path) -> dict:
    """Altura relativa de la toma (XMP de DJI)."""
    raw = path.read_bytes()[:200_000].decode("latin-1")
    alt = re.search(r'RelativeAltitude="([-+\d.]+)"', raw)
    return dict(altura=round(float(alt.group(1)), 1) if alt else None)


def pick(detections: pd.DataFrame, hits: pd.DataFrame, n: int) -> pd.DataFrame:
    det = detections.groupby("image_name").size()
    ok = hits[hits.status == "ok"].groupby("image").size()
    cam = hits.groupby("image").camera.first()
    table = pd.DataFrame({"detecciones": det, "ubicadas": ok, "camara": cam}).dropna()
    table = table[table.camara == 2].sort_values("ubicadas", ascending=False)
    table["num"] = table.index.str.extract(r"_(\d{4})_D", expand=False).astype(int).to_numpy()
    chosen = []
    for name, row in table.iterrows():
        if all(abs(row.num - table.num[c]) >= MIN_GAP for c in chosen):
            chosen.append(name)
        if len(chosen) == n:
            break
    return table.loc[chosen].sort_values("num")       # en el orden del vuelo


LAYERS = list(range(23))              # todas las capas antes de la cabeza (backbone y cuello)
N_CHANNELS = 6                        # canales por capa: los de más contraste
LAYER_W = 264                         # ancho máximo de cada canal exportado


SHEET_GAP = 16                        # separación entre canales dentro de la hoja (px)
SHEET_RADIUS = 10                     # esquinas redondeadas de cada canal (px)


def save_sheet(tiles: list[Image.Image], path: Path) -> tuple[int, int]:
    """Guarda los canales de una capa en una sola imagen: grilla de hasta 3 columnas,
    cada canal con esquinas redondeadas y fondo transparente (se ve el blanco de la página).

    Los mapas chicos se agrandan sin suavizar, para que se vean sus celdas.
    """
    from PIL import ImageDraw

    w, h = tiles[0].size
    tw = LAYER_W; th = round(tw * h / w)
    cols = min(3, len(tiles)); rows = -(-len(tiles) // cols)
    sheet = Image.new("RGBA", (cols * tw + (cols - 1) * SHEET_GAP, rows * th + (rows - 1) * SHEET_GAP), (0, 0, 0, 0))
    mask = Image.new("L", (tw, th), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, tw - 1, th - 1), SHEET_RADIUS, fill=255)
    for j, tile in enumerate(tiles):
        tile = tile.resize((tw, th), Image.NEAREST if w < tw else Image.LANCZOS)
        sheet.paste(tile, ((j % cols) * (tw + SHEET_GAP), (j // cols) * (th + SHEET_GAP)), mask)
    sheet.save(path, "WEBP", quality=82, method=6)
    return cols, rows


ATLAS_GAP = 2                         # separación entre piezas de un atlas (evita que se mezclen al escalar)


def save_atlas(tiles: list[Image.Image], path: Path, cols: int) -> dict:
    """Junta varias imágenes del mismo grupo (prototipos, recortes, …) en un solo archivo.

    Devuelve el nombre, el tamaño total y el rectángulo [x, y, w, h] de cada pieza, para
    que la página recorte cada una de la misma imagen.
    """
    cw = max(t.width for t in tiles); ch = max(t.height for t in tiles)
    cols = min(cols, len(tiles)); rows = -(-len(tiles) // cols)
    W = cols * cw + (cols - 1) * ATLAS_GAP; H = rows * ch + (rows - 1) * ATLAS_GAP
    atlas = Image.new("RGB", (W, H), (255, 255, 255))
    rects = []
    for j, t in enumerate(tiles):
        x, y = (j % cols) * (cw + ATLAS_GAP), (j // cols) * (ch + ATLAS_GAP)
        atlas.paste(t.convert("RGB"), (x, y))
        rects.append([x, y, t.width, t.height])
    if path.suffix == ".jpg":
        atlas.save(path, quality=80)
    else:
        atlas.save(path, "WEBP", quality=82, method=6)
    return dict(src=path.name, size=[W, H], tiles=rects)


def fit(img: Image.Image, width: int) -> Image.Image:
    return img.resize((width, round(img.height * width / img.width)), Image.LANCZOS) if img.width > width else img


def heat(a: np.ndarray, cmap, symmetric: bool = False) -> Image.Image:
    """Mapa 2D a imagen con un mapa de color (escala robusta por percentiles)."""
    import matplotlib

    if symmetric:
        m = np.percentile(np.abs(a), 99) or 1.0
        a = (np.clip(a / m, -1, 1) + 1) / 2
    else:
        lo, hi = np.percentile(a, [1, 99])
        a = np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)
    cmap = matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap
    return Image.fromarray((cmap(a)[..., :3] * 255).astype(np.uint8))


def film_cmaps():
    """Colores para fondo oscuro, al estilo de 3Blue1Brown: negro → azul → blanco, y azul ↔ amarillo."""
    from matplotlib.colors import LinearSegmentedColormap as L

    seq = L.from_list("film_seq", ["#0b0d10", "#173a52", "#2f7fa6", "#58c4dd", "#e8fbff"])
    div = L.from_list("film_div", ["#58c4dd", "#1d4a5c", "#0b0d10", "#6b5a1a", "#ffd54a"])
    return seq, div


def save_webp(img: Image.Image, path: Path, width: int | None = None) -> None:
    if width and img.width > width:
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
    img.save(path, "WEBP", quality=82, method=6)


class Segmenter:
    """YOLO26M-seg con ganchos para leer las capas intermedias, los prototipos y los pesos."""

    def __init__(self, weights: Path):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        layers = self.model.model.model
        self.cap = {}
        layers[-1].register_forward_hook(lambda m, i, o: self.cap.__setitem__("head", o))
        for k in LAYERS:
            layers[k].register_forward_hook(lambda m, i, o, k=k: self.cap.__setitem__(k, o))
        self.types = {k: type(layers[k]).__name__ for k in LAYERS}
        self.seq, self.div = film_cmaps()

    def __call__(self, path: Path, folder: Path) -> dict:
        import torch

        r = self.model.predict(str(path), imgsz=IMGSZ, verbose=False)[0]
        extra = self.cap["head"][1]
        protos = extra["proto"][0]                                  # 32 × h × w
        best = int(extra["scores"][0, 0].argmax())                  # la detección de la torre
        coef = extra["mask_coefficient"][0, :, best]
        logits = torch.einsum("c,chw->hw", coef, protos)
        h_in, w_in = protos.shape[1] * 4, protos.shape[2] * 4       # entrada con relleno
        H, W = r.orig_shape
        scale = min(h_in / H, w_in / W)
        pad_y = round((h_in - H * scale) / 2 / 4)                   # filas de relleno en prototipos
        box = r.boxes.xyxy[0].tolist() if len(r.boxes) else [0, 0, W, H]

        # Entrada tal como la ve la red, y sus tres planos de color.
        with Image.open(path) as im:
            entrada = im.convert("RGB").resize((w_in, round(H * scale)), Image.LANCZOS)
        entrada.save(folder / "entrada.jpg", quality=84)
        arr = np.asarray(entrada)
        planes = [fit(Image.fromarray((arr[..., c:c + 1] / 255.0 * np.array(tint)).astype(np.uint8)), 528)
                  for c, tint in enumerate([(252, 98, 85), (131, 193, 103), (88, 196, 221)])]
        atlas = dict(rgb=save_atlas(planes, folder / "rgb.webp", 1))
        # Capas intermedias: de cada una, los canales con más contraste. Se mide sin el
        # borde, porque algunos canales solo responden al relleno de los costados.
        capas = []
        for k in LAYERS:
            out = self.cap[k][0].float()                            # C × h × w
            spread = out[:, 2:-2, 2:-2].flatten(1).std(dim=1)
            top = spread.argsort(descending=True)[:N_CHANNELS].tolist()
            cols, rows = save_sheet([heat(out[c].numpy(), self.seq) for c in top], folder / f"L{k}.webp")
            capas.append(dict(idx=k, tipo=self.types[k], canales=int(out.shape[0]), w=int(out.shape[2]), h=int(out.shape[1]),
                              n=len(top), cols=cols, rows=rows))
        # Los 32 prototipos (en su orden) y la máscara suave, para fondo oscuro.
        atlas["protos"] = save_atlas([fit(heat(protos[c].float().numpy(), self.div, symmetric=True), 132)
                                      for c in range(protos.shape[0])], folder / "protos.webp", 8)
        soft = torch.sigmoid(logits).numpy()
        rows = slice(pad_y, soft.shape[0] - pad_y or None)
        save_webp(heat(soft[rows], self.seq), folder / "suave.webp")
        full = np.asarray(Image.fromarray((soft[rows] * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)) > 127
        x0, y0, x1, y1 = (int(v) for v in box)
        crop = np.zeros_like(full)
        crop[y0:y1, x0:x1] = full[y0:y1, x0:x1]
        rgba = np.zeros((H, W, 4), np.uint8)
        rgba[crop] = (*TOWER, 170)
        Image.fromarray(rgba).resize((WIDTH, round(WIDTH * H / W)), Image.NEAREST).save(folder / "mascara.png", optimize=True)
        self.mask = crop                                            # para elegir los recortes
        return dict(
            entrada=[w_in, round(H * scale)], capas=capas, atlas=atlas, protos=[int(protos.shape[2]), int(protos.shape[1]), int(protos.shape[0])],
            coefs=[round(float(c), 2) for c in coef], conf=round(float(r.boxes.conf[0]), 2) if len(r.boxes) else None,
            caja=[round(x0 / W, 4), round(y0 / H, 4), round(x1 / W, 4), round(y1 / H, 4)], cobertura=round(float(crop.mean()), 3),
        )


def crops_stage(src: Path, mask: np.ndarray, folder: Path, points: pd.DataFrame) -> dict:
    """Etapa de recortes: la grilla de ventanas, cuáles tocan la torre y un zoom de prueba.

    Usa el mismo Cropper del proyecto (ventanas de 1024 px con paso 768) con la máscara
    de la segmentación. Guarda cada recorte elegido, y un desprendimiento visto en un
    recorte a resolución completa y con la foto achicada a la entrada de la red.
    """
    from src.cropping import Cropper
    from src.cropping.geometry import grid_windows

    img = np.asarray(Image.open(src).convert("RGB"))
    H, W = img.shape[:2]
    cropper = Cropper()
    cfg = cropper.config
    grid = grid_windows(W, H, cfg.window, cfg.stride)
    selected = cropper.plan((H, W), mask.astype(np.uint8)).windows
    xs, ys = points[["x", "y"]].to_numpy().T
    covered = np.zeros(len(points), dtype=bool)
    for w in selected:
        covered |= (w.x0 <= xs) & (xs < w.x0 + w.width) & (w.y0 <= ys) & (ys < w.y0 + w.height)
    if covered.any():
        points = points[covered]
    else:
        selected = grid
    chosen = {(w.x0, w.y0) for w in selected}
    windows, crops = [], []
    for w in grid:
        on = (w.x0, w.y0) in chosen
        windows.append([w.x0, w.y0, w.width, w.height, on])
        if on:
            crops.append(fit(Image.fromarray(img[w.y0:w.y0 + w.height, w.x0:w.x0 + w.width]), 360))
    # Zoom: el desprendimiento más seguro sobre la torre, a resolución completa y achicado.
    side, low = 256, round(256 * IMGSZ / W)
    away = points[points.x.between(.15 * W, .85 * W) & points.y.between(.15 * H, .85 * H)]   # lejos de los bordes
    points = away if len(away) else points
    inside = points[[bool(mask[min(int(y), H - 1), min(int(x), W - 1)]) for x, y in points[["x", "y"]].to_numpy()]]
    best = (inside if len(inside) else points).sort_values("confidence", ascending=False).iloc[0]
    x0 = int(np.clip(best.x - side / 2, 0, W - side)); y0 = int(np.clip(best.y - side / 2, 0, H - side))
    patch = Image.fromarray(img[y0:y0 + side, x0:x0 + side])
    patch.resize((512, 512), Image.LANCZOS).save(folder / "zoom_full.webp", "WEBP", quality=88)
    patch.resize((low, low), Image.LANCZOS).resize((512, 512), Image.NEAREST).save(folder / "zoom_low.webp", "WEBP", quality=88)
    return dict(ventana=cfg.window, paso=cfg.stride, ventanas=windows, atlas=save_atlas(crops, folder / "recortes.webp", 6),
                zoom=dict(pt=[float(best.x) / W, float(best.y) / H], lado=side, bajo=low))


DET_WEIGHTS = ROOT / "artifacts/center_detection/resnet18_layer4_1024_reviewed_20261120/last.pt"
DET_CONF = 0.73          # umbral de los centros del informe
MERGE_PX = 12            # radio de fusión de votos (píxeles de la foto)
VOTE_SIDE = 96           # lado de la zona donde se dibujan los votos (px del recorte)
VOTE_MIN = 0.3           # votos que se dibujan: celdas con puntaje desde acá


def heat_cmap():
    """Mapa de calor para fondo blanco: blanco → ámbar → rojo."""
    from matplotlib.colors import LinearSegmentedColormap as L

    return L.from_list("film_heat", ["#ffffff", "#ffe7a3", "#f5a524", "#e4572e", "#9b1d20"])


def detector_layers(model, x, folder: Path) -> dict:
    """Recorre el detector bloque por bloque (como su forward) y guarda la salida de cada uno.

    Bloques: stem, C2–C5 de la ResNet18, P5–P2 de la FPN, el refinado y las dos cabezas.
    De los bloques con muchos canales se guardan los 6 de más contraste.
    """
    import torch
    from torch.nn import functional as F

    seq, div = film_cmaps()
    with torch.inference_mode():
        h0 = model.stem(x)
        c2 = model.layer1(h0); c3 = model.layer2(c2); c4 = model.layer3(c3); c5 = model.layer4(c4)
        l2, l3, l4, l5 = (lat(c) for lat, c in zip(model.laterals, (c2, c3, c4, c5)))
        p5 = l5
        p4 = l4 + F.interpolate(p5, size=l4.shape[-2:], mode="nearest")
        p3 = l3 + F.interpolate(p4, size=l3.shape[-2:], mode="nearest")
        p2 = l2 + F.interpolate(p3, size=l2.shape[-2:], mode="nearest")
        feats = model.refine(p2)
        logits, offsets = model.score_head(feats), model.offset_head(feats)
    capas = []
    for k, out in enumerate([h0, c2, c3, c4, c5, p5, p4, p3, p2, feats, logits.sigmoid(), offsets]):
        out = out[0].float()
        if k == 10:
            tiles = [heat(out[0].numpy(), seq)]
        elif k == 11:
            tiles = [heat(out[j].numpy(), div, symmetric=True) for j in range(2)]
        else:
            spread = out[:, 2:-2, 2:-2].flatten(1).std(dim=1)
            tiles = [heat(out[c].numpy(), seq) for c in spread.argsort(descending=True)[:N_CHANNELS].tolist()]
        cols, rows = save_sheet(tiles, folder / f"D{k}.webp")
        n = len(tiles)
        capas.append(dict(idx=k, canales=int(out.shape[0]), w=int(out.shape[2]), h=int(out.shape[1]), n=n, cols=cols, rows=rows))
    return {"capas": capas, "_salida": (logits, offsets)}


def detection_stage(src: Path, rec: dict, folder: Path, points: pd.DataFrame, model) -> dict:
    """Etapa de detección: center-voting sobre el recorte donde está el daño del zoom.

    Guarda el recorte, el mapa de puntajes, los votos de una zona alrededor del daño y
    los centros que salen de fusionar los votos. Además, todos los centros de la foto.
    """
    from src.models.center_detection.inference import _merge
    from src.models.center_detection.center_voting_detector import _image_tensor

    img = np.asarray(Image.open(src).convert("RGB"))
    H, W = img.shape[:2]
    px, py = rec["zoom"]["pt"][0] * W, rec["zoom"]["pt"][1] * H
    # El recorte elegido cuyo centro queda más cerca del daño (y que lo contiene).
    wins = [(k, w) for k, w in enumerate(rec["ventanas"]) if w[4] and w[0] <= px < w[0] + w[2] and w[1] <= py < w[1] + w[3]]
    k, (x0, y0, ww, wh, _) = min(wins, key=lambda kw: (kw[1][0] + kw[1][2] / 2 - px) ** 2 + (kw[1][1] + kw[1][3] / 2 - py) ** 2)
    crop = img[y0:y0 + wh, x0:x0 + ww]
    capas = detector_layers(model, _image_tensor(Image.fromarray(crop), None).unsqueeze(0), folder)
    logits, offsets = capas.pop("_salida")
    s = logits[0, 0].sigmoid().numpy()                                   # h' × w'
    off = offsets[0].numpy()                                             # 2 × h' × w'
    st = model.stride
    save_webp(Image.fromarray(crop), folder / "det_crop.webp", 640)
    a = np.clip(s / max(s.max(), 1e-6), 0, 1)                             # escala absoluta: 0 → blanco
    hm = Image.fromarray((heat_cmap()(a)[..., :3] * 255).astype(np.uint8))
    hm.resize((640, round(640 * s.shape[0] / s.shape[1])), Image.BILINEAR).save(folder / "det_heat.webp", "WEBP", quality=86)

    # Todos los votos firmes del recorte y su fusión en centros.
    rows, cols = np.where(s >= DET_CONF)
    votes = st * (np.stack([cols, rows], 1) + off[:, rows, cols].T)
    vs = s[rows, cols]
    ok = (votes >= 0).all(1) & (votes[:, 0] < ww) & (votes[:, 1] < wh)
    votes, vs, rows, cols = votes[ok], vs[ok], rows[ok], cols[ok]
    keep = _merge(votes, vs, MERGE_PX)
    owner = np.full(len(votes), -1)
    for j, i in enumerate(keep):                                         # a qué centro va cada voto
        d = np.hypot(*(votes - votes[i]).T)
        owner[(owner < 0) & (d <= MERGE_PX)] = j

    # Zona de los votos: alrededor del daño, en píxeles del recorte.
    lx, ly = px - x0, py - y0
    zx = int(np.clip(lx - VOTE_SIDE / 2, 0, ww - VOTE_SIDE)); zy = int(np.clip(ly - VOTE_SIDE / 2, 0, wh - VOTE_SIDE))
    save_webp(Image.fromarray(crop[zy:zy + VOTE_SIDE, zx:zx + VOTE_SIDE]).resize((640, 640), Image.LANCZOS), folder / "det_zone.webp")
    r0, r1, c0, c1 = zy // st, (zy + VOTE_SIDE) // st, zx // st, (zx + VOTE_SIDE) // st
    field = []
    for r in range(r0, r1):
        for c in range(c0, c1):
            if s[r, c] >= VOTE_MIN:
                vx, vy = float(st * (c + off[0, r, c])), float(st * (r + off[1, r, c]))
                field.append([round(((c + .5) * st - zx) / VOTE_SIDE, 4), round(((r + .5) * st - zy) / VOTE_SIDE, 4),
                              round((vx - zx) / VOTE_SIDE, 4), round((vy - zy) / VOTE_SIDE, 4), round(float(s[r, c]), 3)])
    centros = [[round(float(votes[i, 0]) / ww, 4), round(float(votes[i, 1]) / wh, 4), round(float(vs[i]), 3)] for i in keep]
    todos = [[round(float(v[0]) / ww, 4), round(float(v[1]) / wh, 4), int(o)] for v, o in zip(votes, owner)]
    foto = [[round(float(r.x) / W, 4), round(float(r.y) / H, 4), round(float(r.confidence), 3)] for r in points.itertuples()]
    return dict(capas=capas["capas"], ventana=k, caja=[x0, y0, ww, wh], celdas=[int(s.shape[1]), int(s.shape[0])], paso=st,
                zona=[zx / ww, zy / wh, VOTE_SIDE / ww], campo=field, votos=todos, centros=centros,
                foto=foto, umbral=DET_CONF, radio=MERGE_PX)


RECON = ROOT / "artifacts/reconstruction"
FUS_EPS = 0.04           # impactos 3D a menos de esto son el mismo desprendimiento (unidades del modelo)
FUS_BIN = 30             # una vista por cada 30° alrededor del daño
FUS_THUMB = 960          # ancho de las fotos de la ronda
# Nube para la etapa 3D: la torre fina y el suelo cada vez más ralo al alejarse.
CLOUD_SHELLS = [(2.6, 0.02), (6.0, 0.04), (16.0, 0.09)]   # (radio horizontal, voxel)


class FusionContext:
    """Poses de COLMAP en el marco de la torre, impactos 3D y el índice de fotos."""

    def __init__(self, scene, hits: pd.DataFrame):
        from scipy.spatial import cKDTree
        from src.fusion import geometry as fg

        self.fg = fg
        self.scene = scene
        self.model = scene.model
        self.frame = scene.frame
        self.images = scene.images
        self.index = scene.index
        self.ok = hits[(hits.status == "ok") & hits.image.isin(self.index)].reset_index(drop=True)
        self.xyz = self.ok[["X", "Y", "Z"]].to_numpy()
        self.tree = cKDTree(self.xyz)
        self._poses = {}

    def pose(self, name: str) -> dict:
        if name in self._poses:
            return self._poses[name]
        im = self.images[name]
        R, t = self.fg.pose_cam_from_world(im)
        C = self.fg.apply_frame(self.frame, self.fg.camera_center(R, t)[None])[0]
        Rt = R @ self.frame[:3, :3].T                                   # cámara ← torre
        cam = self.model.cameras[im.camera_id]
        f, cx, cy = (float(v) for v in cam.params[:3])
        self._poses[name] = dict(C=[round(float(v), 4) for v in C], R=[round(float(v), 6) for v in Rt.ravel()],
                                 f=round(f, 2), cx=cx, cy=cy, W=int(cam.width), H=int(cam.height), cam=int(im.camera_id))
        return self._poses[name]


def export_cloud(path: Path, scene) -> int:
    """Nube densa completa (torre y suelo) en el marco de la torre, como JS con base64."""
    import base64

    import open3d as o3d
    from src.fusion import geometry as fg
    from src.reconstruction.paths import t02_reconstruction

    fused = t02_reconstruction(RAW, RECON).fused
    if not fused.is_file():
        raise FileNotFoundError(f"Falta la nube densa {fused}. Prepará la reconstrucción de T02 según el README.")
    pc = o3d.io.read_point_cloud(str(fused))
    X = fg.apply_frame(scene.frame, np.asarray(pc.points))
    C = np.asarray(pc.colors)
    tower = fg.apply_frame(scene.frame, scene.cloud)
    cx, cy = np.median(tower[:, 0]), np.median(tower[:, 1])
    r = np.hypot(X[:, 0] - cx, X[:, 1] - cy)
    parts, lo = [], 0.0
    for k, (hi, vox) in enumerate(CLOUD_SHELLS):
        sel = (r >= lo) & (r < hi)
        p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X[sel]))
        p.colors = o3d.utility.Vector3dVector(C[sel])
        p = p.voxel_down_sample(vox)
        parts.append((np.asarray(p.points), np.asarray(p.colors), np.full(len(p.points), k, np.uint8)))
        lo = hi
    P = np.concatenate([a for a, _, _ in parts]); RGB = np.concatenate([b for _, b, _ in parts]); S = np.concatenate([c for _, _, c in parts])
    lo, hi = P.min(0), P.max(0)
    q = np.round((P - lo) / (hi - lo) * 65535).astype(np.uint16)
    b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
    data = dict(n=len(P), min=lo.round(4).tolist(), max=hi.round(4).tolist(), voxel=[v for _, v in CLOUD_SHELLS],
                centro=[round(float(cx), 3), round(float(cy), 3)],
                xyz=b64(q), rgb=b64((RGB * 255).round().astype(np.uint8)), capa=b64(S))
    path.write_text("window.NUBE = " + json.dumps(data) + ";\n", encoding="utf-8")
    return len(P)


RAY_RADIUS_PX = 15       # como fusion.pipeline.lift (escalado con el foco)
RAY_MIN_POINTS = 5       # como geometry.locate_points_dense
RAY_BAND = 0.03
RAY_MAX = (16, 24, 40)   # puntos exportados: delante, grupo, detrás


def ray_candidates(ctx: FusionContext, name: str, xy) -> dict:
    """Los puntos de la nube que caen alrededor del centro, como los ve ``locate_points_dense``.

    Separa el grupo elegido (el más cercano a la cámara con al menos 5 puntos dentro de
    una banda de profundidad del 3 %) de los puntos sueltos de adelante y los de atrás.
    Todo en el marco de la torre, submuestreado para dibujar.
    """
    fg, im = ctx.fg, ctx.images[name]
    cam = ctx.model.cameras[im.camera_id]
    R, t = fg.pose_cam_from_world(im)
    with Image.open(ctx.index[name]) as photo:
        p = fg.scale_xy_to_camera(np.asarray(xy, float), photo.size, cam)[0]
    cloud = ctx.scene.cloud
    Xc = cloud @ R.T + t
    f, cx, cy = (float(v) for v in cam.params[:3])
    radius = RAY_RADIUS_PX * ctx.scene.scale(name)
    rough = (Xc[:, 2] > 1e-9) & (np.abs(f * Xc[:, 0] / np.maximum(Xc[:, 2], 1e-9) + cx - p[0]) < 4 * radius + 50)
    idx = np.flatnonzero(rough)
    uv = np.asarray(cam.img_from_cam(Xc[idx]), float).reshape(-1, 2)
    near = idx[np.hypot(uv[:, 0] - p[0], uv[:, 1] - p[1]) <= radius]
    order = near[np.argsort(Xc[near, 2])]
    z = Xc[order, 2]
    j = np.searchsorted(z, z * (1 + RAY_BAND), side="right")
    enough = np.flatnonzero(j - np.arange(len(z)) >= RAY_MIN_POINTS)
    if not len(enough):
        return None
    k = enough[0]
    parts = dict(delante=order[:k], grupo=order[k:j[k]], detras=order[j[k]:])

    def thin(ids, m):
        ids = ids[np.linspace(0, len(ids) - 1, min(m, len(ids))).round().astype(int)] if len(ids) else ids
        return np.round(fg.apply_frame(ctx.frame, cloud[ids]), 4).tolist()

    out = {key: thin(ids, m) for (key, ids), m in zip(parts.items(), RAY_MAX)}
    out["n"] = {key: int(len(ids)) for key, ids in parts.items()}
    out["profundidad"] = round(float(np.median(z[k:j[k]])), 4)
    return out


def fusion_stage(name: str, folder: Path, ctx: FusionContext) -> dict:
    """Etapa 2D → 3D: un desprendimiento de esta foto y las otras fotos que lo detectaron.

    Entre los impactos 3D de la foto se elige el que más fotos comparten, dando más peso
    a que esas fotos lo rodeen (más sectores de 30° alrededor del daño). De cada sector
    queda una vista: su pose, su foto achicada y dónde marcó el daño el detector.
    """
    mine = ctx.ok.index[ctx.ok.image == name]
    best = None
    for i in mine:
        near = ctx.ok.iloc[ctx.tree.query_ball_point(ctx.xyz[i], FUS_EPS)]
        near = near[near.image.isin(ctx.index)]
        P = ctx.fg.apply_frame(ctx.frame, ctx.xyz[i][None])[0]
        az = {}
        for r in near.itertuples():
            C = ctx.pose(r.image)["C"]
            b = int((np.degrees(np.arctan2(C[1] - P[1], C[0] - P[0])) % 360) // FUS_BIN)
            if r.image != name and (b not in az or r.confidence > az[b].confidence):
                az[b] = r
        score = (len(az), near.image.nunique())
        if best is None or score > best[0]:
            best = (score, i, P, az, near.image.nunique())
    if best is None:
        raise ValueError(f"No se encontraron impactos 3D para {name}.")
    _, i, P, az, n_fotos = best
    own = ctx.ok.iloc[i]
    pose0 = ctx.pose(name)
    a0 = np.arctan2(pose0["C"][1] - P[1], pose0["C"][0] - P[0])
    rows = [own] + [r for b, r in az.items() if ctx.pose(r.image)["C"] != pose0["C"]]
    rows = [rows[0]] + sorted(rows[1:], key=lambda r: (np.arctan2(ctx.pose(r.image)["C"][1] - P[1], ctx.pose(r.image)["C"][0] - P[0]) - a0) % (2 * np.pi))
    vistas, thumbs = [], []
    for k, r in enumerate(rows):
        pose = ctx.pose(r.image)
        if k:                                                            # la propia ya está exportada
            with Image.open(ctx.index[r.image]) as im:
                im = im.convert("RGB"); im.thumbnail((FUS_THUMB, FUS_THUMB))
                thumbs.append(im)
        hit = ctx.fg.apply_frame(ctx.frame, np.array([[r.X, r.Y, r.Z]], float))[0]
        vistas.append(dict(nombre=r.image, px=[round(float(r.x), 1), round(float(r.y), 1)],
                           conf=round(float(r.confidence), 3), impacto=[round(float(v), 4) for v in hit], **pose))
    # El daño fusionado: el promedio de los impactos que caen a menos de EPS del propio.
    near = ctx.ok.iloc[ctx.tree.query_ball_point(ctx.xyz[i], FUS_EPS)]
    fused = ctx.fg.apply_frame(ctx.frame, near[["X", "Y", "Z"]].to_numpy().mean(0)[None])[0]
    return dict(punto=[round(float(v), 4) for v in P], fusionado=[round(float(v), 4) for v in fused],
                fotos=int(n_fotos), vistas=vistas, eps=FUS_EPS, rayo=ray_candidates(ctx, name, [own.x, own.y]),
                atlas=save_atlas(thumbs, folder / "ronda.jpg", 4) if thumbs else None)


def prepare_geometry(
    folder: Path, n: int, segment: bool, cloud: bool,
    names: list[str] | None = None, recalculate: bool = False,
) -> list:
    """Prepara la selección y la fusión en un proceso separado de PyTorch."""
    historical = DET_CSV.is_file() and HITS_CSV.is_file()
    if not historical or segment or cloud or recalculate:
        from src.fusion.pipeline import lift, load_or_detect, load_scene

        scene = load_scene(RAW, RECON)
        index = scene.index
    else:
        index = {path.name: path for path in (RAW / "detection").iterdir() if path.is_file()}

    if historical:
        dets = pd.read_csv(DET_CSV)
    else:
        print("Preparando los centros y su proyección 3D en T02…", flush=True)
        dets = load_or_detect(scene, detector_weights(), FUSION, DET_CONF, MERGE_PX)
    dets = dets[dets.image_name.isin(index)]
    if historical and not recalculate:
        hits = pd.read_csv(HITS_CSV)
        hits = hits[hits.image.isin(index)]
    else:
        hits = lift(scene, dets)
    if names is None:
        names = pick(dets, hits, max(POOL, n)).head(n).index.tolist()
        if not names:
            raise ValueError("No hay fotos gran angulares con detecciones ubicadas en T02.")
    else:
        keys = {path.name: name for name, path in index.items()}
        names = [keys.get(name, name) for name in names]

    ctx = FusionContext(scene, hits) if segment else None
    photos = []
    for i, name in enumerate(names):
        src = index[name]
        points = dets[dets.image_name == name]
        fusion = None
        if ctx is not None:
            sub = folder / "pipeline" / f"{i:02d}"
            sub.mkdir(parents=True, exist_ok=True)
            fusion = fusion_stage(name, sub, ctx)
        photos.append((src, points, fusion))
    if cloud:
        print(f"nube: {export_cloud(folder / 'nube.js', scene):,} puntos", flush=True)
    return photos


def detector_weights() -> Path:
    published = ROOT / "weights/center_detection" / DET_WEIGHTS.parent.name / DET_WEIGHTS.name
    return published if published.is_file() else DET_WEIGHTS


def published_inputs(folder: Path, n: int, segment: bool) -> list | None:
    """Reutiliza los centros y las vistas del fichero que ya acompaña a la demo."""
    seed = FUSION / "demo"
    source = seed if (seed / "pipeline.js").is_file() else PUBLISHED
    try:
        manifest = (source / "pipeline.js").read_text(encoding="utf-8")
        fotos = json.loads(manifest[manifest.index("{"):manifest.rindex("}") + 1])["fotos"]
        if len(fotos) < n:
            return None

        photos, atlases = [], []
        for i, foto in enumerate(fotos[:n]):
            src = RAW / "detection" / foto["nombre"]
            if not src.is_file():
                return None
            points = pd.DataFrame(foto["deteccion"]["foto"], columns=["x", "y", "confidence"])
            if points.empty:
                return None
            points[["x", "y"]] *= [foto["w"], foto["h"]]
            fusion = foto["fusion"] if segment else None
            if segment:
                sub = folder / "pipeline" / f"{i:02d}"
                sub.mkdir()
                if fusion["atlas"] is not None:
                    atlas = source / "pipeline" / Path(foto["seg"]["dir"]).name / fusion["atlas"]["src"]
                    if not atlas.is_file():
                        return None
                    atlases.append((atlas, sub / atlas.name))
            photos.append((src, points, fusion))
    except (FileNotFoundError, KeyError, ValueError):
        return None

    for atlas, target in atlases:
        shutil.copyfile(atlas, target)
    if OUT == PUBLISHED and source == PUBLISHED and (not segment or n < len(fotos)):
        # Una exportación parcial reemplaza el manifiesto. Conservá el fichero de
        # referencia para que la siguiente exportación pueda recuperar todas las fotos.
        seed.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=seed.parent) as pending:
            snapshot = Path(pending)
            for atlas in source.glob("pipeline/*/ronda.jpg"):
                target = snapshot / atlas.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(atlas, target)
            (snapshot / "pipeline.js").write_text(manifest, encoding="utf-8")
            if not seed.exists():
                snapshot.rename(seed)
    return photos


def main(n: int, segment: bool, cloud: bool = False, recalculate: bool = False) -> None:
    if segment:
        for path in (SEG_WEIGHTS, detector_weights()):
            if not path.is_file():
                raise FileNotFoundError(f"Falta {path}. Ejecutá scripts/download/download_weights.py.")
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as pending:
        staging = Path(pending)
        folder = staging / "pipeline"
        folder.mkdir()
        selected = None
        if not recalculate and not cloud and not (DET_CSV.is_file() and HITS_CSV.is_file()):
            selected = published_inputs(staging, n, segment)
        if selected is None:
            # macOS usa runtimes OpenMP distintos para PyTorch y COLMAP.
            with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
                selected = pool.submit(
                    prepare_geometry, staging, n, segment, cloud, recalculate=recalculate,
                ).result()
        else:
            print("Reutilizando los centros y vistas 3D de la demo publicada.", flush=True)

        if segment:
            from src.models.center_detection.inference import load_detector

            seg = Segmenter(SEG_WEIGHTS)
            det_model = load_detector(detector_weights())

        fotos = []
        for i, (src, points, fusion) in enumerate(selected):
            with Image.open(src) as im:
                w, h = im.size
                im = im.convert("RGB")
                im.thumbnail((WIDTH, WIDTH))
                im.save(folder / f"{i:02d}.jpg", quality=86)
            foto = dict(src=f"data/pipeline/{i:02d}.jpg", nombre=src.name, w=w, h=h,
                        detecciones=len(points), **facts(src))
            if segment:
                sub = folder / f"{i:02d}"
                foto["seg"] = dict(dir=f"data/pipeline/{i:02d}", **seg(src, sub))
                foto["recortes"] = crops_stage(src, seg.mask, sub, points)
                foto["deteccion"] = detection_stage(src, foto["recortes"], sub, points, det_model)
                foto["fusion"] = fusion
            fotos.append(foto)
            print(f"  {src.name}  {foto['altura']} m  {foto['detecciones']} detecciones"
                  + (f"  · torre {foto['seg']['conf']} · {foto['seg']['cobertura']:.0%} de la foto" if segment else ""),
                  flush=True)

        publish(staging, dict(fotos=fotos))
    print(f"{len(fotos)} fotos → {OUT / 'pipeline'}")


def publish(staging: Path, data: dict) -> None:
    manifest = staging / "pipeline.js"
    manifest.write_text("window.PIPELINE = " + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8")
    for path in staging.rglob("*"):
        if path.is_file() and path != manifest:
            target = OUT / path.relative_to(staging)
            target.parent.mkdir(parents=True, exist_ok=True)
            path.replace(target)
    manifest.replace(OUT / manifest.name)


def only_fusion(cloud: bool, recalculate: bool = False) -> None:
    """Agrega la etapa 2D → 3D a lo ya exportado, sin volver a correr la segmentación."""
    path = OUT / "pipeline.js"
    text = path.read_text(encoding="utf-8")
    data = json.loads(text[text.index("{"):text.rindex("}") + 1])
    names = [foto["nombre"] for foto in data["fotos"]]
    with TemporaryDirectory(dir=OUT) as pending:
        staging = Path(pending)
        selected = prepare_geometry(staging, len(names), True, cloud, names, recalculate)
        for foto, (_, _, fusion) in zip(data["fotos"], selected):
            foto["fusion"] = fusion
            print(f"  {foto['nombre']}  {len(fusion['vistas'])} vistas de {fusion['fotos']} fotos")
        publish(staging, data)


def compact() -> None:
    """Pasa lo ya exportado (una imagen por pieza) a un atlas por grupo, sin volver a correr las redes."""
    import re

    path = OUT / "pipeline.js"
    text = path.read_text(encoding="utf-8")
    data = json.loads(text[text.index("{"):text.rindex("}") + 1])
    num = lambda p: int(re.findall(r"(\d+)", p.stem)[-1])
    for i, foto in enumerate(data["fotos"]):
        folder = OUT / "pipeline" / f"{i:02d}"
        groups = dict(rgb=[folder / f"rgb_{c}.webp" for c in "rgb"],
                      protos=sorted(folder.glob("proto_*.webp"), key=num),
                      recortes=sorted(folder.glob("crop_*.webp"), key=num),
                      ronda=sorted(folder.glob("fus_*.jpg"), key=num))
        if not all(p.exists() for p in groups["rgb"]):
            continue                                                     # ya compactada
        load = lambda ps: [Image.open(p).convert("RGB") for p in ps]
        foto["seg"]["atlas"] = dict(rgb=save_atlas(load(groups["rgb"]), folder / "rgb.webp", 1),
                                    protos=save_atlas(load(groups["protos"]), folder / "protos.webp", 8))
        foto["recortes"]["atlas"] = save_atlas(load(groups["recortes"]), folder / "recortes.webp", 6)
        foto["fusion"]["atlas"] = save_atlas(load(groups["ronda"]), folder / "ronda.jpg", 4)
        for v in foto["fusion"]["vistas"]:
            v.pop("src", None)
        for ps in groups.values():
            for p in ps:
                p.unlink()
        print(f"  {i:02d}: {sum(map(len, groups.values()))} imágenes → 4 atlas")
    path.write_text("window.PIPELINE = " + json.dumps(data, ensure_ascii=False) + ";\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--sin-segmentacion", action="store_true", help="solo las fotos, sin correr YOLO26M-seg")
    ap.add_argument("--solo-fusion", action="store_true", help="agrega la etapa 2D → 3D a lo ya exportado")
    ap.add_argument("--compactar", action="store_true", help="junta las imágenes ya exportadas en un atlas por grupo")
    ap.add_argument("--recalcular-fusion", action="store_true", help="prepara la fusión con la reconstrucción local de T02")
    ap.add_argument("--nube", action="store_true", help="exporta también la nube densa (data/nube.js)")
    args = ap.parse_args()
    if args.n < 1:
        ap.error("--n debe ser mayor que cero")
    if args.compactar:
        compact()
    elif args.solo_fusion:
        only_fusion(args.nube, args.recalcular_fusion)
    else:
        main(args.n, not args.sin_segmentacion, args.nube, args.recalcular_fusion)
