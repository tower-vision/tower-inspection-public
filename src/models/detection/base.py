from dataclasses import dataclass

from src.models import BaseModel


@dataclass
class Detection:
    """Una detección en píxeles de la entrada al detector, que puede ser un recorte."""

    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 en píxeles
    confidence: float
    class_id: int


class BaseDetector(BaseModel):
    """Modelo de detección: predice objetos como ``Detection``."""

    def predict_batch(self, images, confidence: float, **kwargs):
        """Alternativa simple para detectores sin soporte nativo de lotes."""
        return [self.predict(image, confidence=confidence, **kwargs) for image in images]
