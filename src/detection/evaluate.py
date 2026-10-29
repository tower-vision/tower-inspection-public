from pathlib import Path

def evaluate_detector(
    weights: Path,
    data: Path,
    split: str = "val",
    imgsz: int = 1024,
) -> dict:
    pass