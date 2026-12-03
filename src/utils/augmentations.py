"""Construye transformaciones de Albumentations a partir de un YAML."""

import albumentations as A


def build_albumentations(config: dict[str, dict]) -> list[A.BasicTransform]:
    """Instancia las transformaciones en el orden del YAML."""
    transforms = []
    for name, options in config.items():
        transform = getattr(A, name, None)
        if not isinstance(transform, type) or not issubclass(
            transform, A.BasicTransform
        ):
            raise TypeError(f"Transformación de Albumentations desconocida: {name}")
        transforms.append(transform(**options, strict=True))
    return transforms
