#!/usr/bin/env python
r"""Descarga fuentes externas en data/external/raw/<fuente>/.
Ejecutar desde la raíz. Instalar extras:
    .venv/bin/python -m pip install roboflow remotezip requests

Roboflow requiere ROBOFLOW_API_KEY. Listar versiones y elegir las disponibles:
    .venv/bin/python scripts/external_datasets/prepare_external.py roboflow --list
    .venv/bin/python scripts/external_datasets/prepare_external.py roboflow \
      --versions steel_structures_defects=1 paint_damage_det=1 telecom_tower_defect=1
Los números son ejemplos; solo descarga las fuentes indicadas, en YOLOv8.

WTBs2025 completo desde Figshare; extrae y elimina el ZIP:
    .venv/bin/python scripts/external_datasets/prepare_external.py wtbs

CoatingDet desde Zenodo: inspeccionar metadatos, simular y descargar una muestra:
    .venv/bin/python scripts/external_datasets/prepare_external.py coatingdet --metadata-only
    .venv/bin/python scripts/external_datasets/prepare_external.py coatingdet \
      --prefix train/raw_data --max-pos 300 --neg 200 --dry-run
    .venv/bin/python scripts/external_datasets/prepare_external.py coatingdet \
      --prefix train/raw_data --max-pos 300 --neg 200
--max-pos selecciona clase 0; --neg, etiquetas vacías. --dry-run usa red y caché,
sin extraer imágenes. Repetir con el mismo prefijo retoma el escaneo.

Generar atribuciones o subir external/ al equipo (upload requiere HF_TOKEN):
    .venv/bin/python scripts/external_datasets/prepare_external.py readme
    .venv/bin/python scripts/external_datasets/prepare_external.py upload --repo tower-vision/tower-data

Conserva las clases originales; revisar SOURCES antes de usarlas como coating_loss.
Consultar opciones de cada subcomando con --help.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:  # tqdm esta en requirements.txt, pero no es obligatorio
    def tqdm(it, **_):
        return it

_HERE = Path(__file__).resolve().parent
# raiz del proyecto = primera carpeta hacia arriba que tenga requirements.txt (si no, la actual)
ROOT = next((p for p in [_HERE, *_HERE.parents] if (p / "requirements.txt").exists()), Path.cwd())
EXT_DIR = ROOT / "data" / "external"
EXT_RAW = EXT_DIR / "raw"
HF_REPO_DEFAULT = "tower-vision/tower-data"

# Autores de WTBs2025 y CoatingDet: completar mirando la pagina del registro.
SOURCES = {
    "steel_structures_defects": dict(
        kind="roboflow", workspace="ze-data-space", project="steel-structures-defects",
        title="Steel Structures Defects", author="Ze Data Space (Roboflow Universe)", license="MIT",
        url="https://universe.roboflow.com/ze-data-space/steel-structures-defects",
        uso="Positivo candidato: clase `surface peeling`."),
    "paint_damage_det": dict(
        kind="roboflow", workspace="building-fault-detection-and-diagnostics", project="paint-damage-det",
        title="Paint Damage-Det", author="Building Fault Detection and Diagnostics (Roboflow Universe)",
        license="CC BY 4.0",
        url="https://universe.roboflow.com/building-fault-detection-and-diagnostics/paint-damage-det",
        uso="A revisar: clase `Paint-Damage`; parece pintura de edificios."),
    "telecom_tower_defect": dict(
        kind="roboflow", workspace="naflanacbt-gmail-com", project="telecom-tower-defect-p4jmm",
        title="telecom Tower defect", author="naflanacbt-gmail-com (Roboflow Universe)",
        license="CC BY 4.0",
        url="https://universe.roboflow.com/naflanacbt-gmail-com/telecom-tower-defect-p4jmm",
        uso="Sin positivos: clases de tornillos y grietas. Solo auditoria o fondo."),
    "wtbs2025": dict(
        kind="figshare", url="https://doi.org/10.6084/m9.figshare.28876391",
        download="https://ndownloader.figshare.com/files/53997578",
        title="WTBs2025: wind turbine blades surface defects", author="Ruihua Zhang, Sunxin Wang, Sheng Liu, Yu Liang, Taoyu Wang, Chao Liu & Shu Chen ",
        license="CC BY 4.0",
        uso="Pendiente de formato: clase candidata `coating detachment`; palas eolicas, no acero."),
    "coatingdet": dict(
        kind="zenodo", url="https://zenodo.org/records/21600391",
        download="https://zenodo.org/api/records/21600391/files/CoatingDet_v2.zip/content",
        title="High-Resolution Images for Coating Defect Detection in Wind Turbine Structures (CoatingDet v2)",
        author="Natalia Lourdes Pérez García de la Puente (Researcher), Javier Mateos Luengo (Researcher), Joan Lario Femenia, " \
        "(Researcher), Eric López López (Data collector), Salih Aksu (Supervisor), Adrián Colomer (Researcher), Valery Naranjo " \
        " (Supervisor)", license="CC BY 4.0",
        uso="No positivo: defectos de aplicacion en fabrica. Seleccion parcial, solo como posible fondo."),
}


# ----------------------------------------------------------------------------- Roboflow
def cmd_roboflow(args):
    from roboflow import Roboflow
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        sys.exit("Falta la variable de entorno ROBOFLOW_API_KEY")
    rf = Roboflow(api_key=key)
    names = [n for n, s in SOURCES.items() if s["kind"] == "roboflow"]
    if args.list:
        for n in names:
            s = SOURCES[n]
            proj = rf.workspace(s["workspace"]).project(s["project"])
            print(n, "->", [getattr(v, "id", str(v)) for v in proj.versions()])
        print("Elegir la version SIN aumentos si existe y pasarla con --versions nombre=numero")
        return
    versions = dict(kv.split("=", 1) for kv in args.versions or [])
    failed = []
    for n in names:
        if n not in versions:
            print(f"{n}: sin --versions, se omite")
            continue
        s = SOURCES[n]
        try:
            proj = rf.workspace(s["workspace"]).project(s["project"])
            proj.version(int(versions[n])).download("yolov8", location=str(EXT_RAW / n))
            print(f"{n}: listo en {EXT_RAW / n}")
        except Exception as e:  # una fuente que falla no debe frenar a las demas
            failed.append(n)
            print(f"{n}: FALLO ({type(e).__name__}: {e})")
    if failed:
        print("\nSin descargar:", ", ".join(failed))
        print("Un proyecto sin versiones listadas (--list muestra []) no se puede bajar con la API: "
              "hay que hacerle 'Fork Dataset' en Roboflow, generar una version sin aumentos en su "
              "propio workspace, y apuntar workspace/project de SOURCES a esa copia.")


# ----------------------------------------------------------------------------- figshare
def cmd_wtbs(args):
    import zipfile
    from collections import Counter
    import requests
    dest = EXT_RAW / "wtbs2025"
    dest.mkdir(parents=True, exist_ok=True)
    zp = dest / "WTBs2025.zip"
    if not zp.exists():
        with requests.get(SOURCES["wtbs2025"]["download"], stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(zp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        print(len(names), "archivos |", dict(Counter(Path(n).suffix.lower() for n in names)))
        print("primeros:", names[:15])
        z.extractall(dest)
    zp.unlink()  # el zip ya esta extraido; no subirlo duplicado
    print(f"listo en {dest}. Mirar como vienen las anotaciones antes de definir su layout en el notebook.")


# ----------------------------------------------------------------------------- Zenodo (parcial)
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def _retry(fn, *args, tries=5, wait=2.0):
    """Zenodo devuelve 500 de forma intermitente cuando recibe muchos pedidos seguidos."""
    for k in range(tries):
        try:
            return fn(*args)
        except Exception as e:
            if k == tries - 1:
                raise
            print(f"\n  error ({type(e).__name__}); reintento {k + 1}/{tries - 1} en {wait * 2 ** k:.0f} s")
            time.sleep(wait * 2 ** k)


def scan_coatingdet(z, prefix="", cache_path=None, checkpoint_every=50):
    """Lee las etiquetas (un pedido HTTP por archivo: lento, ~1 por segundo) y clasifica cada imagen
    en con defecto (alguna caja clase 0), fondo limpio (etiqueta vacia) u otra (solo clase 1) / sin etiqueta.
    `prefix` limita el escaneo a una carpeta (p. ej. train/raw_data). El progreso se guarda cada
    `checkpoint_every` etiquetas y tambien si el proceso falla o se corta con Ctrl+C: volver a
    correr el mismo comando retoma donde quedo."""
    cache = json.loads(cache_path.read_text()) if cache_path and cache_path.exists() else {}
    if prefix in cache:
        print(f"escaneo de '{prefix}' tomado de la cache")
        return cache[prefix]
    names = z.namelist()
    nameset = set(names)
    # el zip puede tener una carpeta raiz delante (p. ej. CoatingDet_v2/train/raw_data/...): el prefijo se busca en cualquier parte
    images = [n for n in names if f"/{prefix.strip('/')}/" in f"/{n}" and "/images/" in n and Path(n).suffix.lower() in IMG_EXT]
    if prefix and not images:
        print(f"Ninguna imagen coincide con '{prefix}'. Ejemplos de nombres dentro del zip:")
        for n in names[:15]:
            print("  ", n)
    partial_key = f"{prefix}#partial"
    status = dict(cache.get(partial_key, {}))

    def label_of(n):
        head, _, tail = n.rpartition("/images/")
        return f"{head}/labels/{Path(tail).with_suffix('.txt').as_posix()}"

    def persist():
        if cache_path:
            cache[partial_key] = status
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache))

    todo = [n for n in images if n not in status]
    if status:
        print(f"retomando: {len(status)} ya leidas, faltan {len(todo)}")
    try:
        for i, n in enumerate(tqdm(todo, desc="leyendo etiquetas"), 1):
            lp = label_of(n)
            if lp not in nameset:
                status[n] = "nolabel"  # sin archivo de etiqueta no se puede afirmar que sea fondo limpio
            else:
                lines = [ln for ln in _retry(z.read, lp).decode("utf-8", "ignore").splitlines() if ln.strip()]
                status[n] = "pos" if any(ln.split()[0] == "0" for ln in lines) else ("neg" if not lines else "other")
            if i % checkpoint_every == 0:
                persist()
    finally:
        persist()  # tambien si falla o se corta con Ctrl+C
    result = dict(
        n_images=len(images),
        pos=[[n, label_of(n)] for n in images if status.get(n) == "pos"],
        neg=[[n, label_of(n)] for n in images if status.get(n) == "neg"],
        sin_etiqueta=sum(status.get(n) == "nolabel" for n in images))
    if cache_path:
        cache.pop(partial_key, None)
        cache[prefix] = result
        cache_path.write_text(json.dumps(cache))
    return result


def select_coatingdet(z, dest, max_pos=300, n_neg=200, dry_run=False, seed=42, prefix="", cache_path=None):
    """z: ZipFile o RemoteZip. Elige imagenes con al menos una caja clase 0 (defect) y
    fondo limpio (etiqueta vacia), con tope, y extrae solo esas mas metadatos."""
    res = scan_coatingdet(z, prefix, cache_path)
    rng = random.Random(seed)
    pick_pos = rng.sample(res["pos"], min(len(res["pos"]), max_pos))
    pick_neg = rng.sample(res["neg"], min(len(res["neg"]), n_neg))
    chosen = [tuple(x) for x in pick_pos + pick_neg]
    total = sum(z.getinfo(n).file_size for n, _ in chosen)
    print(f"{res['n_images']} imagenes en '{prefix or '(todo el zip)'}' | con defect: {len(res['pos'])} | "
          f"fondo limpio: {len(res['neg'])} | sin etiqueta: {res['sin_etiqueta']}")
    print(f"seleccion: {len(pick_pos)} con defect + {len(pick_neg)} fondo limpio = {total / 1e9:.2f} GB sin comprimir")
    if dry_run:
        print("--dry-run: no se extrae nada")
        return chosen
    extra = [n for n in z.namelist() if n.endswith(("metadata.csv", "class_labels.yaml"))]
    for n in extra:
        _retry(z.extract, n, dest)
    for img, lp in tqdm(chosen, desc="extrayendo"):
        _retry(z.extract, img, dest)
        _retry(z.extract, lp, dest)
    return chosen


def show_coatingdet_metadata(z, dest):
    """Baja SOLO metadata.csv (un pedido) y muestra columnas y conteos: sirve para decidir que
    imagenes traer sin leer miles de etiquetas."""
    import pandas as pd
    meta = [n for n in z.namelist() if n.endswith("metadata.csv")]
    if not meta:
        sys.exit("No encontre metadata.csv dentro del zip")
    _retry(z.extract, meta[0], dest)
    df = pd.read_csv(dest / meta[0], sep=";")
    print(len(df), "filas | columnas:", df.columns.tolist())
    print(df.head(3).to_string())
    for c in df.columns:
        if df[c].nunique() <= 15:
            print(f"\n{c}:\n" + df[c].value_counts(dropna=False).to_string())
    return df


def cmd_coatingdet(args):
    from remotezip import RemoteZip
    dest = EXT_RAW / "coatingdet"
    dest.mkdir(parents=True, exist_ok=True)
    with RemoteZip(SOURCES["coatingdet"]["download"]) as z:
        if args.metadata_only:
            return show_coatingdet_metadata(z, dest)
        select_coatingdet(z, dest, args.max_pos, args.neg, args.dry_run, prefix=args.prefix,
                          cache_path=EXT_DIR / "_coatingdet_scan_cache.json")


# ----------------------------------------------------------------------------- README y subida
def build_readme():
    rows = ["| Carpeta | Titulo | Autor / origen | Licencia | Fuente | Uso en el proyecto |", "|---|---|---|---|---|---|"]
    for n, s in SOURCES.items():
        rows.append(f"| `raw/{n}/` | {s['title']} | {s['author']} | {s['license']} | {s['url']} | {s['uso']} |")
    return "\n".join([
        "# Datasets externos para `coating_loss`", "",
        "Copias de datasets publicos usadas **solo en entrenamiento** (nunca en `val` ni `test`).",
        "Cada uno conserva su licencia; hay que mantener esta atribucion al redistribuirlo.", "",
        *rows, "",
        "- Roboflow Universe: la licencia es la que declaro quien subio el dataset en la pagina del proyecto.",
        "- `coatingdet` es una **seleccion parcial** (imagenes con defecto y fondo limpio, con tope), no el dataset completo.",
        "- Las etiquetas de cada fuente estan en su formato original; `notebooks/07_external_experiments.ipynb` "
        "las unifica a `0: coating_loss`.", ""])


def cmd_readme(args):
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    (EXT_DIR / "README.md").write_text(build_readme(), encoding="utf-8")
    print("escrito", EXT_DIR / "README.md")


def cmd_upload(args):
    from huggingface_hub import HfApi
    if not os.environ.get("HF_TOKEN"):
        sys.exit("Falta la variable de entorno HF_TOKEN")
    if not (EXT_DIR / "README.md").exists():
        cmd_readme(args)
    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)  # no cambia un repo existente
    api.upload_folder(
        folder_path=str(EXT_DIR), path_in_repo="external", repo_id=args.repo, repo_type="dataset",
        ignore_patterns=["*.zip", ".cache/**", "*_scan_cache.json"], commit_message="Agregar datasets externos (external/)")
    print(f"subido a https://huggingface.co/datasets/{args.repo}/tree/main/external")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("roboflow", help="descargar las 3 fuentes de Roboflow (YOLOv8)")
    p.add_argument("--list", action="store_true", help="listar versiones disponibles")
    p.add_argument("--versions", nargs="*", metavar="fuente=version",
                   help="Versiones elegidas de las fuentes listadas; las omitidas no se descargan.")
    p.set_defaults(fn=cmd_roboflow)
    p = sub.add_parser("wtbs", help="descargar WTBs2025 completo (0,48 GB)")
    p.set_defaults(fn=cmd_wtbs)
    p = sub.add_parser("coatingdet", help="seleccion parcial de CoatingDet v2 sin bajar los 15 GB")
    p.add_argument("--max-pos", type=int, default=300,
                   help="Máximo de imágenes con alguna caja clase 0 (por defecto: 300).")
    p.add_argument("--neg", type=int, default=200,
                   help="Máximo de imágenes con etiqueta vacía (por defecto: 200).")
    p.add_argument("--prefix", default="", help="carpeta dentro del zip a escanear, p. ej. train/raw_data (mucho mas rapido)")
    p.add_argument("--metadata-only", action="store_true", help="bajar solo metadata.csv y mostrar su contenido")
    p.add_argument("--dry-run", action="store_true",
                   help="Escanear y calcular la selección sin extraer imágenes; usa red y caché.")
    p.set_defaults(fn=cmd_coatingdet)
    p = sub.add_parser("readme", help="escribir data/external/README.md con atribucion")
    p.set_defaults(fn=cmd_readme)
    p = sub.add_parser("upload", help="subir data/external/ a Hugging Face como external/")
    p.add_argument("--repo", default=HF_REPO_DEFAULT)
    p.set_defaults(fn=cmd_upload)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
