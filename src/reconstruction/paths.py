"""Rutas de la reconstrucción de T02 para notebooks y fusión."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class T02Reconstruction:
    sparse: Path
    fused: Path
    surface: Path


def t02_reconstruction(raw: Path, results: Path) -> T02Reconstruction:
    """Localiza el modelo disperso y su nube en la corrida local o publicada."""
    local = results / "T02_sfm"
    published = raw / "reconstruction/T02_dense_all"
    surface = results / "T02_surface"
    surface_summary = surface / "summary.json"
    if surface_summary.is_file():
        summary = json.loads(surface_summary.read_text(encoding="utf-8"))
        sparse_dir = summary["config"]["sparse_dir"]
        if not sparse_dir:
            raise ValueError(f"La nube limpia {surface} se generó sin --sparse.")
        sparse = Path(sparse_dir)
        fused = Path(summary["fused"])
        if not sparse.is_dir() or not fused.is_file():
            raise FileNotFoundError(
                f"La nube limpia {surface} referencia archivos faltantes: {sparse}, {fused}."
            )
        return T02Reconstruction(sparse, fused, surface)

    sfm_summary = local / "summary.json"
    if sfm_summary.is_file():
        summary = json.loads(sfm_summary.read_text(encoding="utf-8"))
        model_id = summary.get("reconstruction", {}).get("main_model_id")
        if model_id is not None:
            return T02Reconstruction(
                local / "sparse" / str(model_id), surface / "mvs/fused.ply", surface
            )
    legacy_dense = results / "T02_dense_all"
    legacy_surface = results / "T02_tower_mesh"
    if (
        not (surface / "cleaned.ply").is_file()
        and (legacy_dense / "sparse/0").is_dir()
        and (legacy_surface / "cleaned.ply").is_file()
    ):
        return T02Reconstruction(
            legacy_dense / "sparse/0", legacy_dense / "fused.ply", legacy_surface
        )
    return T02Reconstruction(published / "sparse/0", published / "fused.ply", surface)
