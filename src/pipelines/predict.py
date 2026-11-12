from pathlib import Path

from ..models.factory import create_model


def predict_images(
    model_name: str,
    weights: Path | str,
    source_dir: Path | str,
    output_dir: Path | str,
    imgsz: int,
    confidence: float,
    *,
    device: str = "cpu",
) -> Path:
    """
    Guarda imágenes con las predicciones dibujadas.

    Cada archivo se procesa independientemente, incluidos los recortes.

    Args:
        model_name (str): Nombre del modelo de detección o segmentación.
        weights (Path | str): Ruta o nombre de los pesos del modelo.
        source_dir (Path | str): Imagen o carpeta de imágenes de entrada.
        output_dir (Path | str): Carpeta donde se guardan los resultados.
            Se conserva la estructura de subcarpetas de entrada.
        imgsz (int): Tamaño de entrada de las imágenes en píxeles.
        confidence (float): Umbral mínimo de confianza de las predicciones.

    Returns:
        Path: Ruta absoluta a la carpeta con las imágenes procesadas.
    """
    source_dir = Path(source_dir).resolve()
    output_dir = Path(output_dir).resolve()

    if not source_dir.exists():
        raise FileNotFoundError(f"No existe la ruta de entrada: {source_dir}")

    input_dir = source_dir.parent if source_dir.is_file() else source_dir
    if input_dir == output_dir:
        raise ValueError("La carpeta de salida debe ser distinta de la entrada.")

    extensions = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
    paths = [source_dir] if source_dir.is_file() else source_dir.rglob("*")
    images = sorted(
        path
        for path in paths
        if path.is_file()
        and path.suffix.lower() in extensions
        and not (
            output_dir.is_relative_to(input_dir) and path.is_relative_to(output_dir)
        )
    )
    if not images:
        raise ValueError(f"No se encontraron imágenes en: {source_dir}")

    model = create_model(model_name, weights)
    output_dir.mkdir(parents=True, exist_ok=True)

    for image in images:
        relative_dir = image.parent.relative_to(input_dir)
        save_dir = output_dir / relative_dir
        model.predict(
            image=image,
            confidence=confidence,
            imgsz=imgsz,
            device=device,
            save=True,
            project=str(save_dir.parent),
            name=save_dir.name,
            exist_ok=True,
        )

    return output_dir
