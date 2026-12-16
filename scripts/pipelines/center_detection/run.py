"""Prepara las anotaciones de centros, entrena los experimentos y evalúa Val."""

import argparse
import json
import sys
from collections import Counter
from errno import EXDEV
from hashlib import sha256
from math import isfinite
from os import link
from os.path import relpath
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.dataset import CENTER_METADATA, CENTER_SYNTHETIC_METADATA, EXCLUDED_TOWERS
from src.labeling.centers.storage import (
    atomic_write,
    file_lock,
    read_label_reviews,
    read_label_rows,
)
from src.utils.config import load_config

CONFIG = ROOT / "config/center_detection/experiments.yaml"
ANNOTATIONS = CENTER_METADATA.parent
RUN_DIR = ROOT / "runs/center_detection/v5_epoch_budget"


def image_key(row):
    return row["tower_id"], row["file_name"]


def annotation_rows():
    return [
        {**row, "status": status}
        for row, status in read_label_reviews(CENTER_METADATA)
        if row["tower_id"] not in EXCLUDED_TOWERS
    ]


def test_annotation_rows():
    return [row for row in annotation_rows() if row["split"] == "test"]


def synthetic_rows(manifests, train, run_dir):
    variants = {}
    for manifest in manifests:
        # El manifiesto expandido incluye copias de registros de los otros lotes.
        # Si están disponibles los manifiestos vivos, mandan sus ediciones.
        brush = manifest.parent.parent
        live_collections = manifest.parent.name == "expanded_200" and all(
            brush / name in manifests
            for name in ("metadata_center.jsonl", "scratch_batch/metadata_center.jsonl")
        )
        for row in read_label_rows(manifest):
            if row["split"] != "train" or row["tower_id"] in EXCLUDED_TOWERS:
                continue
            if live_collections and row.get("synthetic_collection") == "existing":
                continue
            original = train.get((row["tower_id"], row["source_file_name"]))
            if original is None:
                continue
            folder = manifest.parent / row["image_root"]
            path = (folder / row["file_name"]).resolve()
            if path in variants:
                raise ValueError(f"Variante sintética repetida: {path}")
            if (row["width"], row["height"]) != (original["width"], original["height"]):
                raise ValueError(
                    f"La variante no coincide con el tamaño del original: {path}"
                )

            if "stroke_centers" in row:
                objects = original["objects"]
                ignored = set(map(tuple, objects.get("ignore", [])))
                centers = dict.fromkeys(map(tuple, objects["center"]))
                for stroke in row["stroke_centers"]:
                    centers.update(
                        dict.fromkeys(
                            tuple(point)
                            for point in stroke
                            if tuple(point) not in ignored
                        )
                    )
                row["objects"] = {
                    **objects,
                    "center": [list(point) for point in centers],
                }
                row["ignore_regions_xyxy"] = original.get("ignore_regions_xyxy", [])
            variants[path] = {
                **row,
                "image_root": relpath(folder, run_dir),
                "source": "synthetic",
            }
    return list(variants.values())


def download_synthetic(source, run_dir, cache_dir, train, count):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from huggingface_hub.errors import HfHubHTTPError, RemoteEntryNotFoundError

    repo_id = source["repo_id"]
    remote_manifest = source["manifest"]
    try:
        revision = HfApi().dataset_info(repo_id, revision=source.get("revision")).sha
        output = cache_dir / repo_id / revision
        manifest = Path(
            hf_hub_download(
                repo_id,
                remote_manifest,
                repo_type="dataset",
                revision=revision,
                local_dir=output,
            )
        )
    except RemoteEntryNotFoundError as exc:
        raise ValueError(f"Falta publicar {remote_manifest} en {repo_id}.") from exc
    except HfHubHTTPError as exc:
        raise ValueError(f"No se pudo abrir {repo_id} en Hugging Face: {exc}") from exc

    variants = synthetic_rows((manifest,), train, run_dir)[:count]
    if len(variants) < count:
        raise ValueError(
            f"{repo_id}/{remote_manifest} tiene {len(variants)} variantes válidas "
            f"de Train y la selección requiere {count}."
        )
    paths = []
    for row in variants:
        path = (run_dir / row["image_root"] / row["file_name"]).resolve()
        if not path.is_relative_to(output):
            raise ValueError(f"Variante fuera de la carpeta de descarga: {path}")
        paths.append(path.relative_to(output).as_posix())
    print(
        f"Descargando {len(paths)} sintéticas de {repo_id} ({revision[:8]}).",
        flush=True,
    )
    snapshot_download(
        repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=output,
        allow_patterns=paths,
    )
    return variants


def ensure_originals(rows):
    missing = [
        row["file_name"]
        for row in rows
        if not (ANNOTATIONS / row["image_root"] / row["file_name"]).is_file()
    ]
    if missing:
        from src.data.huggingface import download_dataset

        print(f"Descargando {len(missing)} fotos originales faltantes.", flush=True)
        download_dataset("tower-vision/tower-data", ROOT / "data/raw", include=missing)


def write_manifest(path, rows):
    atomic_write(
        path,
        "".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows
        ),
    )


def export_synthetic(manifest, destination):
    if destination.exists():
        raise FileExistsError(f"Elegí una carpeta nueva para exportar: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = read_label_rows(manifest)
    if not rows:
        raise ValueError("La corrida no contiene variantes sintéticas para exportar.")
    with TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / "bundle"
        (staging / "images").mkdir(parents=True)
        for row in rows:
            source = manifest.parent / row["image_root"] / row["file_name"]
            filename = Path("images") / source.name
            try:
                link(source, staging / filename)
            except OSError as exc:
                if exc.errno != EXDEV:
                    raise
                copyfile(source, staging / filename)
            row.update(image_root=".", file_name=filename.as_posix())
        write_manifest(staging / "metadata_center.jsonl", rows)
        (staging / "README.md").write_text(
            "# Deterioro sintético para Center Detection\n\n"
            f"{len(rows)} variantes de fotos revisadas de Train.\n\n"
            "El manifiesto `metadata_center.jsonl` contiene los centros confirmados "
            "de cada variante en `objects.center`, en coordenadas `[x, y]` de la foto "
            "original. Las rutas se resuelven desde esta carpeta. "
            "`source_file_name` identifica la foto base.\n",
            encoding="utf-8",
        )
        staging.rename(destination)
    print(f"{len(rows)} variantes exportadas a {destination}", flush=True)


def prepare(run_dir, config, manifests, limit, hf_source, cache_dir):
    from src.preprocessing.center_detection import prepare_data
    from src.preprocessing.center_detection.split import load_center_regions

    reviewed = [
        row
        for row in annotation_rows()
        if row["status"] == "reviewed" and row["split"] in {"train", "val"}
    ]
    real = [
        {**row, "image_root": relpath(ANNOTATIONS / row["image_root"], run_dir)}
        for row in reviewed
    ]
    counts = Counter(row["split"] for row in real)
    required = ("train", "val")
    if any(not counts[split] for split in required):
        raise ValueError("Se necesitan fotos revisadas en Train y Val.")
    train = {image_key(row): row for row in reviewed if row["split"] == "train"}
    variants = []
    if limit:
        if manifests:
            variants = synthetic_rows(manifests, train, run_dir)[:limit]
        elif hf_source["repo_id"] and hf_source["manifest"]:
            variants = download_synthetic(
                hf_source,
                run_dir,
                cache_dir,
                train,
                limit,
            )
        else:
            variants = synthetic_rows((CENTER_SYNTHETIC_METADATA,), train, run_dir)[:limit]
    if len(variants) < limit:
        raise ValueError(
            f"Se necesitan {limit} sintéticas de Train y hay {len(variants)}."
        )

    print(
        f"Fotos revisadas: Train {counts['train']}, Val {counts['val']}. "
        f"Variantes sintéticas de Train: {len(variants)}.",
        flush=True,
    )
    real_manifest = run_dir / "real.jsonl"
    synthetic_manifest = run_dir / "synthetic.jsonl"
    ensure_originals(reviewed)
    write_manifest(real_manifest, real)
    write_manifest(synthetic_manifest, variants)
    for split in required:
        load_center_regions(real_manifest, split)
    if variants:
        load_center_regions(synthetic_manifest, "train")

    return prepare_data(
        real_manifest,
        run_dir / "dataset",
        cropping=ROOT / config["cropping"],
        images_dir=ROOT / "data/raw",
        synthetic_data=synthetic_manifest if variants else None,
        validation=True,
    )


def refresh_validation(crops, dataset_dir):
    """Actualiza las etiquetas de Val en la grilla de recortes existente."""
    import numpy as np

    validation = {
        (ANNOTATIONS / row["image_root"] / row["file_name"]).resolve(): row
        for row in annotation_rows()
        if row["split"] == "val" and row["status"] == "reviewed"
    }
    parents = {
        (dataset_dir / row["parent_image"]).resolve()
        for row in crops
        if row["split"] == "val"
    }
    if not validation or parents != validation.keys():
        raise ValueError(
            "Cambiaron las fotos de Val. Prepará los recortes en otro --run-dir."
        )

    for row in crops:
        if row["split"] != "val":
            continue
        original = validation[(dataset_dir / row["parent_image"]).resolve()]
        x, y = row["crop_origin"]
        width, height = row["valid_width"], row["valid_height"]
        objects = {}
        for kind in ("center", "ignore"):
            points = np.asarray(original["objects"].get(kind, [])).reshape(-1, 2)
            local = points - (x, y)
            inside = ((local >= 0) & (local < (width, height))).all(axis=1)
            if kind == "center" or inside.any():
                objects[kind] = local[inside].tolist()
        row["objects"] = objects
        regions = np.asarray(original.get("ignore_regions_xyxy", [])).reshape(-1, 4)
        local = np.clip(regions - (x, y, x, y), 0, (width, height, width, height))
        inside = (local[:, 2:] > local[:, :2]).all(axis=1)
        row.pop("ignore_regions_xyxy", None)
        if inside.any():
            row["ignore_regions_xyxy"] = local[inside].tolist()


def experiment_datasets(data, synthetic_manifest, counts):
    variants = read_label_rows(synthetic_manifest)
    if len(variants) < max(counts):
        raise ValueError(
            f"Se necesitan {max(counts)} sintéticas de Train y hay {len(variants)} "
            "en el dataset preparado. Para agregar un lote, usá otro --run-dir "
            "con --synthetic."
        )
    sources = [
        (synthetic_manifest.parent / row["image_root"] / row["file_name"]).resolve()
        for row in variants[: max(counts)]
    ]
    crops = read_label_rows(data)
    refresh_validation(crops, data.parent)
    synthetic_crops = {
        row["file_name"]: (data.parent / row["parent_image"]).resolve()
        for row in crops
        if row["source"] == "synthetic"
    }
    missing = set(sources) - set(synthetic_crops.values())
    if missing:
        raise ValueError(f"Hay {len(missing)} variantes seleccionadas sin recortes.")

    datasets = {}
    for count in sorted(counts):
        allowed = set(sources[:count])
        target = data.with_name(f"metadata_center_sinteticas_{count}.jsonl")
        selected = [
            row
            for row in crops
            if row["source"] != "synthetic"
            or synthetic_crops[row["file_name"]] in allowed
        ]
        write_manifest(target, selected)
        train_crops = sum(row["split"] == "train" for row in selected)
        real_crops = sum(row["split"] == "train" and row["source"] == "real" for row in selected)
        datasets[count] = target, train_crops, real_crops
        print(f"Dataset con {count} imágenes sintéticas y {train_crops} recortes de Train: {target}", flush=True)
    return datasets


def run_experiment(config, data, run_dir, device):
    from src.pipelines.train import train

    name = config["name"]
    project = run_dir / "models"
    print(f"Entrenando {name}", flush=True)
    print(
        f"Val: F1@{config['val_match_radius']:g}, "
        f"fusión {config['val_merge_radius']:g} px, confianza {config['val_confidence']:g}.",
        flush=True,
    )
    settings = {**config, "data": str(data), "project": str(project)}
    # Las variantes ya están incluidas en el dataset de recortes.
    return train("center-voting", "imagenet", settings, device)


def prepare_test(run_dir):
    from src.preprocessing.center_detection.split import load_center_regions

    test_rows = test_annotation_rows()
    ensure_originals(test_rows)
    rows = [
        {**row, "image_root": relpath(ANNOTATIONS / row["image_root"], run_dir)}
        for row in test_rows
    ]
    test = run_dir / "test.jsonl"
    write_manifest(test, rows)
    load_center_regions(test, "test")
    statuses = dict(Counter(row["status"] for row in rows))
    digest = sha256(test.read_bytes()).hexdigest()
    print(f"Test con propuestas de IA: {len(rows)} fotos ({statuses}).", flush=True)
    return test, {"test_manifest_sha256": digest, "test_review_status": statuses}


def evaluate_best(config, best, test, test_info, device):
    """Evalúa un checkpoint final reentrenado con Train + Val."""
    evaluate_checkpoint(config, best, test, "test", test_info, device)


def evaluate_checkpoint(config, checkpoint, data, split, info, device):
    from src.cropping import CropConfig, Cropper
    from src.models.factory import create_model

    model = create_model(
        "center-voting", checkpoint, device=device, backbone=config["backbone"]
    )
    if split == "test":
        geometry = {"cropper": Cropper(CropConfig(**load_config(ROOT / config["cropping"])["crop"]))}
    else:
        geometry = {"imgsz": config["imgsz"]}
    protocol = {
        "confidence": config["val_confidence"],
        "match_radius": config["val_match_radius"],
        "merge_radius": config["val_merge_radius"],
    }
    metrics = model.evaluate(
        data,
        split,
        **geometry,
        **protocol,
    )
    report = {key: value if isfinite(value) else None for key, value in metrics.items()}
    report.update(info)
    report.update(protocol)
    report["split"] = split
    atomic_write(checkpoint.parent / f"{split}_metrics.json", json.dumps(report, indent=2) + "\n")
    print(
        f"{split.capitalize()} {config['name']}: F1@{protocol['match_radius']:g} {metrics['f1']:.4f} "
        f"(fusión {protocol['merge_radius']:g} px). Checkpoint: {checkpoint}",
        flush=True,
    )


def main():
    suite = load_config(CONFIG)
    experiments = {row["name"]: row for row in suite["experiments"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list", action="store_true", help="Lista los experimentos."
    )
    parser.add_argument(
        "--experiment",
        action="append",
        choices=experiments,
        help="Ejecuta este experimento. Repetí para seleccionar varios.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--prepare-only", action="store_true", help="Prepara los recortes."
    )
    mode.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Evalúa best.pt sobre los recortes de Val.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=RUN_DIR,
        help="Carpeta de la corrida. Usa otra para refrescar las etiquetas.",
    )
    parser.add_argument(
        "--synthetic",
        type=Path,
        action="append",
        help="Reemplaza el manifiesto sintético incluido en las anotaciones. Repetí para usar varios.",
    )
    parser.add_argument("--hf-repo", help="Repositorio de datasets de Hugging Face.")
    parser.add_argument("--hf-manifest", help="Ruta del JSONL dentro del repositorio.")
    parser.add_argument(
        "--hf-revision", help="Rama, etiqueta o commit de Hugging Face."
    )
    parser.add_argument(
        "--export-synthetic",
        type=Path,
        help="Exporta las imágenes y etiquetas a una carpeta nueva.",
    )
    parser.add_argument("--device", default="cpu", help="cpu, mps, cuda:0 o 0.")
    args = parser.parse_args()

    base = {**load_config(CONFIG.parent / suite["base"]), **suite["common"]}
    hf_source = {
        "repo_id": args.hf_repo,
        "manifest": args.hf_manifest,
        "revision": args.hf_revision,
    }
    custom_hf = bool(args.hf_repo or args.hf_manifest or args.hf_revision)
    if args.synthetic and custom_hf:
        parser.error("Usá --synthetic para archivos locales o las opciones --hf-*.")
    if custom_hf and not (args.hf_repo and args.hf_manifest):
        parser.error("Para usar Hugging Face, indicá --hf-repo y --hf-manifest.")
    if args.list:
        for name, experiment in experiments.items():
            print(f"{name} ({experiment['synthetic_count']} imágenes sintéticas)")
        return

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    selected = list(dict.fromkeys(args.experiment or experiments))
    if args.evaluate_only:
        available = [name for name in selected if (run_dir / "models" / name / "best.pt").is_file()]
        if not available or (args.experiment and len(available) != len(selected)):
            missing = ", ".join(name for name in selected if name not in available)
            parser.error(f"No se encontró best.pt para: {missing}.")
        selected = available
    counts = {experiments[name]["synthetic_count"] for name in selected}
    counts.update(
        reference
        for name in selected
        if (reference := experiments[name].get("epoch_reference_synthetic_count")) is not None
    )
    with file_lock(run_dir / ".lock"):
        # Reutiliza los recortes de un lote suficiente para la selección.
        prepared = [run_dir, *sorted((run_dir / "prepared").glob("*"))]
        limit = max(counts)
        matching = next(
            (
                folder
                for folder in prepared
                if (folder / "dataset/metadata_center.jsonl").is_file()
                and len(read_label_rows(folder / "synthetic.jsonl")) >= limit
            ),
            None,
        )
        if matching is not None:
            if args.synthetic or custom_hf:
                parser.error(
                    "El dataset ya está preparado. Omití los argumentos de origen "
                    "para reutilizarlo o elegí otro --run-dir."
                )
            prepared_dir = matching
            data = prepared_dir / "dataset/metadata_center.jsonl"
            print(f"Dataset preparado: {data}", flush=True)
        else:
            prepared_dir = run_dir / "prepared" / str(limit)
            prepared_dir.mkdir(parents=True, exist_ok=True)
            manifests = tuple(path.resolve() for path in (args.synthetic or ()))
            try:
                data = prepare(
                    prepared_dir,
                    base,
                    manifests,
                    limit,
                    hf_source,
                    run_dir / "downloads",
                )
            except (OSError, ValueError) as exc:
                parser.error(str(exc))
            print(f"Dataset preparado: {data}", flush=True)

        synthetic_manifest = prepared_dir / "synthetic.jsonl"
        if args.export_synthetic:
            export_synthetic(synthetic_manifest, args.export_synthetic.resolve())
        try:
            datasets = experiment_datasets(data, synthetic_manifest, counts)
        except ValueError as exc:
            parser.error(str(exc))
        if args.prepare_only:
            return
        for name in selected:
            output = run_dir / "models" / name
            config = {**base, **experiments[name]}
            count = config.pop("synthetic_count")
            reference = config.pop("epoch_reference_synthetic_count", None)
            data, train_crops, real_crops = datasets[count]
            if reference is not None:
                config["train_epoch_size"] = datasets[reference][1]
            default_epoch_size = real_crops if config["match_real_epoch_size"] else train_crops
            epoch_size = config.get("train_epoch_size", default_epoch_size)
            report = output / "val_metrics.json"
            best = output / "best.pt"
            info = {
                "dataset_manifest_sha256": sha256(data.read_bytes()).hexdigest(),
                "evaluation_unit": "crop",
                "train_samples_per_epoch": epoch_size,
            }
            if best.is_file() and report.is_file() and not args.evaluate_only:
                previous = json.loads(report.read_text())
                if previous.get("dataset_manifest_sha256") == info["dataset_manifest_sha256"] and all(
                    previous.get(metric) == config[f"val_{metric}"]
                    for metric in ("confidence", "match_radius", "merge_radius")
                ):
                    print(f"{name} ya completado. Métricas: {report}")
                    continue
            completed = best.is_file() and (report.is_file() or (output / "test_metrics.json").is_file())
            if not args.evaluate_only and not completed and output.exists():
                parser.error(
                    f"Corrida incompleta en {output}. Si existe best.pt, "
                    "podés evaluarlo con --evaluate-only."
                )
            if not args.evaluate_only and not completed:
                print(f"{name}: {epoch_size} recortes muestreados por época.", flush=True)
                best = run_experiment(config, data, run_dir, args.device)
            evaluate_checkpoint(config, best, data, "val", info, args.device)


if __name__ == "__main__":
    main()
