from pathlib import Path

def predict_images(
    weights: Path,
    source: Path,
    output_dir: Path,
    imgsz: int = 1024,
    conf: float = 0.25,
) -> Path:
    pass