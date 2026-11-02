from pathlib import Path

from .models import BaseModel


def predict_images(
    model: BaseModel,
    source: Path | str,
    output_dir: Path | str,
    imgsz: int,
    confidence: float,
) -> Path:

    source = Path(source)
    output_dir = Path(output_dir)

    if not source.exists():
        raise FileNotFoundError(f"No existe la ruta de entrada: {source}")

    # TODO
    pass
