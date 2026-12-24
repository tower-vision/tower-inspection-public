# Center Voting sobre recortes

Cada centro de `coating_loss` es un punto `[x, y]` medido en píxeles de la foto original. La red produce un mapa de confianza y desplazamientos en una grilla de paso 4. Cada celda sobre el umbral vota por un centro. En fotos completas se combinan los votos de ventanas solapadas según su distancia y confianza.

## Preparar y entrenar

Antes de entrenar, descargá las [anotaciones privadas](reproduccion.md#anotaciones-privadas), las fotos y las [máscaras de segmentación](reproduccion.md#segmentación).

```sh
.venv/bin/python -m scripts.pipelines.center_detection.run \
  --experiment resnet18_baseline --device cpu
```

`config/crops/config.yaml` define ventanas nativas de 1024 px con un paso de 768 px. En entrenamiento, la máscara de estructura selecciona ventanas y se agregan ventanas de cobertura cuando hace falta incluir centros. Se conservan recortes positivos y se muestrean negativos. Validación y test conservan la grilla completa.

La preparación guarda los recortes de Train y Val y su `metadata_center.jsonl` en `runs/center_detection/experiments/prepared/`. El manifiesto guarda los puntos locales, la foto de origen, el desplazamiento de la ventana y sus dimensiones válidas. Elegí otra salida con `--run-dir` para conservar una corrida anterior.

La receta lee Train, Val y Test del [manifiesto de originales](reproduccion.md#anotaciones-privadas). Usa las fotos revisadas de T01 y T04 para entrenamiento y las revisadas de T05 para validación. Las recetas con variantes leen el [manifiesto sintético](reproduccion.md#anotaciones-privadas). La evaluación recorre las fotos completas de T02 por ventanas.

## Evaluar y visualizar

Center Voting empareja cada centro predicho con, como máximo, un centro anotado dentro de un radio en píxeles. La validación reporta precisión, recall y F1. El [notebook de Center Voting](../notebooks/04_center_voting.ipynb) muestra la comparación sobre una foto. El [notebook de fusión](../notebooks/06_fusion.ipynb) proyecta los centros de T02 a la superficie reconstruida. Ambos usan el mejor checkpoint de la receta de referencia.
