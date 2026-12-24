# Guía técnica de Tower Vision

[Inicio](../README.md) · [Informe final](../report/main.pdf) · [Póster de la exposición](../expo/Poster%20TPF%20Vision%20Artificial%20A1.pdf) · [Código](../src/)

Para explorar los resultados sin instalar dependencias, seguí la [demo local](../README.md#demo-local). Para ejecutar los modelos necesitás acceso a los datos y pesos correspondientes. Todos los comandos de esta guía parten de la raíz del repositorio.

## Qué hace cada etapa

| [Segmentación](../notebooks/02_segmentacion.ipynb) | [Recortes](../notebooks/03_recortes.ipynb) | [Center Voting](../notebooks/04_center_voting.ipynb) |
|:---:|:---:|:---:|
| ![Comparación entre la foto original y la máscara de la estructura](assets/segmentacion.jpg) | ![Ventanas de 1024 píxeles y un recorte ampliado](assets/recortes.jpg) | ![Puntos propuestos por el detector sobre la misma foto](assets/deteccion.jpg) |

En esta foto de la [demo](../expo/index.html), la máscara destaca 14 de las 20 ventanas para explorar la estructura. La inferencia de la foto completa recorre las 20 a resolución original. Una marca de pocos píxeles podría desaparecer al reducir la foto completa para pasarla por la red.

![Center Voting en el póster. Cada celda predice la posición de un posible centro y los votos vecinos se agrupan.](assets/center-voting.jpg)

En el modelo final, los votos con confianza de al menos 0,75 se fusionan con un radio de 17 px. La evaluación final usa 20 px para emparejar predicciones y anotaciones. La configuración base de entrenamiento usa 15 px para ese parámetro. Los [recortes](recortes.md) se solapan, por lo que los votos se expresan en coordenadas de la foto original antes de consolidarlos.

## Entorno y acceso

Usá Python 3.11 a 3.13 en macOS o Linux. El entorno incluye el kernel de Jupyter. Seleccioná ese intérprete en tu editor para ejecutar los notebooks.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

El [dataset de Hugging Face](https://huggingface.co/datasets/tower-vision/tower-data) es privado. Para descargarlo, iniciá sesión con una cuenta autorizada mediante `hf auth login` o configurá `HF_TOKEN` en el entorno. Los [pesos](https://huggingface.co/tower-vision/tower-weights) se descargan por separado.

| Objetivo | Datos necesarios |
|---|---|
| Explorar el [inventario de vuelos](../notebooks/01_datos.ipynb) | Fotos originales en `data/raw/` |
| Reproducir la fusión 3D | Fotos y reconstrucción de T02, manifiestos privados y detector final |
| Entrenar segmentación | Fotos, máscaras y etiquetas de `--segmentation` |
| Entrenar Center Voting | Fotos de detección, máscaras, anotaciones y variantes sintéticas |

Los scripts admiten `--revision` para fijar una versión de Hugging Face. Sin filtros, `python scripts/download/download_dataset.py` descarga el dataset en `data/raw/` y `python scripts/download/download_weights.py` descarga los archivos de pesos en `weights/`. El visor y los scripts de entrenamiento requieren los manifiestos en la ubicación indicada en [anotaciones privadas](#anotaciones-privadas).

## Anotaciones privadas

Los archivos de trabajo se distribuyen en [tower-data](https://huggingface.co/datasets/tower-vision/tower-data), con acceso restringido. Para ejecutar los notebooks de detección, el visor o el entrenamiento, descargá los tres manifiestos desde la raíz del proyecto. Si editaste anotaciones locales, guardá primero una copia privada.

```sh
python scripts/download/download_dataset.py --include "annotations/center_detection/**" --output-dir data
```

| Archivo dentro de `data/annotations/center_detection/` | Contenido |
|---|---|
| `originals/metadata_center.jsonl` | Centros y regiones dudosas en las fotos originales |
| `originals/metadata_center_review.json` | Estado de revisión de cada foto |
| `synthetic/metadata_center.jsonl` | Anotaciones del banco sintético local |

Las 630 máscaras revisadas están en `annotations/segmentation/masks/` en el mismo dataset. La opción [`--segmentation`](#segmentación) las descarga junto con las fotos y los polígonos en `data/raw/`. La demo incluye ejemplos visuales y predicciones precalculadas. Para verla, no se requiere acceso a los archivos privados.

## Reconstrucción y fusión de T02

Para evaluar la fusión, prepará las [anotaciones privadas](#anotaciones-privadas) y descargá T02 y el detector final. El primer comando incluye las tomas panorámicas y el modelo de COLMAP.

```sh
python scripts/download/download_dataset.py --include "T02/*"
python scripts/download/download_weights.py \
  --include "center_detection/train_val/resnet18_sinteticas_200_p20_t05_refit/last.pt"
```

Recortá la nube densa en una carpeta de salida nueva o vacía. La región corresponde al sistema de coordenadas de esta reconstrucción y su escala es arbitraria.

```sh
python -m scripts.pipelines.reconstruction.densify \
  --input data/raw/T02/reconstruction/T02_dense_all/fused.ply \
  --sparse data/raw/T02/reconstruction/T02_dense_all/sparse/0 \
  --output artifacts/reconstruction/T02_surface \
  --region 0.405 0.366 1.215 -17.75 3.5 \
  --voxel-size 0.005
```

1. En [05 · Reconstrucción](../notebooks/05_reconstruccion.ipynb), verificá las poses y la nube limpia. El informe identifica 15 fotos con poses incorrectas pese al bajo error medio de reproyección.
2. En [06 · Fusión](../notebooks/06_fusion.ipynb), ejecutá las celdas en orden. El notebook agrupa impactos con un radio de 0,02 unidades del modelo y exige dos fotos distintas por ubicación. Usá `GUARDAR = True` para exportar los CSV en `artifacts/fusion/T02/`. Si cambiás de detector o de umbral, usá otro directorio de salida para evitar reutilizar detecciones en caché.

Para procesar solo las imágenes desde la terminal, consultá `python scripts/pipelines/center_detection/inference.py --help`. El argumento `--photos` recibe un JSON que asocia cada nombre de imagen con su ruta.

Para reconstruir desde cero, el [script de SfM](../scripts/pipelines/reconstruction/reconstruct.py) requiere un YAML propio con `image_dirs` y `output_dir`. El YAML predeterminado no está incluido en Git. La densificación desde SfM requiere COLMAP con CUDA y recalibrar la región de recorte. El comando anterior parte de un PLY ya calculado.

## Datos y anotaciones

El [manifiesto de originales](#anotaciones-privadas) guarda los centros en `objects.center` como pares de píxeles `[x, y]`. El [estado de revisión](#anotaciones-privadas) permite distinguir las propuestas pendientes de las fotos revisadas.

| Partición de detección | Torres | Revisadas | Pendientes | Total |
|---|---|---:|---:|---:|
| Entrenamiento | T01 y T04 | 234 | 185 | 419 |
| Validación | T05 | 22 | 0 | 22 |
| Prueba | T02 | 53 | 114 | 167 |

Se fotografiaron seis torres. T03 es un monoposte y T06 presenta pérdida de recubrimiento generalizada. Ambas quedan fuera de estos experimentos. Las 608 fotos de la tabla son el inventario de detección. La segmentación usa su propio conjunto de imágenes.

Para abrir el [visor de anotaciones](etiquetado.md), prepará los [manifiestos privados](#anotaciones-privadas), descargá las fotos de detección y ejecutá el servidor local.

```sh
python scripts/download/download_dataset.py --include "*/detection/*"
python scripts/labeling/centers.py
```

Abrí <http://127.0.0.1:8767/>. El visor escribe en los manifiestos locales cuando guardás cambios. Las regiones dudosas se excluyen de la evaluación.

## Entrenamiento

### Segmentación

```sh
python scripts/download/download_dataset.py --segmentation
python scripts/pipelines/run_experiments.py \
  --config config/segmentation/experiments.yaml --device cpu
```

La [comparación](../config/segmentation/experiments.yaml) incluye YOLO11 y YOLO26 en tamaños S, M y L. YOLO26M obtuvo un mAP50–95 de 0,531 en T05. Tras reentrenarlo una época con entrenamiento y validación, alcanzó 0,648 en T02. La [guía de segmentación](segmentacion.md) detalla las máscaras y su preparación.

### Center Voting

Prepará las [anotaciones privadas](#anotaciones-privadas) y las máscaras de [segmentación](#segmentación). El lanzador descarga las variantes necesarias con el índice V5 de Hugging Face y conserva su estructura de carpetas.

```sh
python scripts/download/download_dataset.py --include "*/detection/*"
python -m scripts.pipelines.center_detection.run --list
python -m scripts.pipelines.center_detection.run \
  --experiment resnet18_sinteticas_200_p20 --device cpu \
  --hf-repo tower-vision/tower-data \
  --hf-manifest synthetic/center_detection/desgaste_v5_1000/metadata_center.jsonl
```

Para acelerar el entrenamiento, cambiá `--device cpu` por `--device mps` en un Mac compatible o `--device 0` con CUDA. La [configuración](../config/center_detection/experiments.yaml) controla la cantidad de variantes y la proporción de recortes sintéticos por época. La [guía de experimentos](etiquetado.md#experimentos-con-las-anotaciones-vigentes) explica cómo preparar recortes y reevaluar modelos.

El comando reproduce la **búsqueda en validación** y guarda `best.pt` y `val_metrics.json` bajo `runs/center_detection/v5_epoch_budget/models/`. Para la evaluación final se entrenó con T01, T04 y T05 durante 28 épocas, con 200 variantes y un 20 % de muestreo sintético.

| Uso | Archivo relativo a `weights/` |
|---|---|
| Umbral en T05 | `center_detection/search/resnet18_sinteticas_200_p20/best.pt` |
| Fusión final en T02 | `center_detection/train_val/resnet18_sinteticas_200_p20_t05_refit/last.pt` |
| Segmentación final | `segmentation/train_val/yolo26m_trainval_search_winner/last.pt` |

## Informe y exposición

La portada proviene del encabezado del póster HTML de la exposición. Las tres capturas muestran el [recorrido interactivo](../expo/index.html). Las figuras del proceso y de Center Voting provienen del [póster A1 presentado](../expo/Poster%20TPF%20Vision%20Artificial%20A1.pdf).

El póster conserva los resultados de la exposición original. La demo usa los modelos finales. Para comparar modelos usá las tablas del [informe final](../report/main.pdf). El póster muestra un mAP50–95 de 0,713 en segmentación y 494 ubicaciones multivista. El informe documenta 0,648 y 798, respectivamente. La comparación 3D usa etiquetas derivadas de fotos y depende de cuánto se fotografió cada zona.

- **Vista 3D.** El recorrido incluye [Plotly.js](../expo/vendor/plotly.min.js) 4.1.1 con su [licencia MIT](../expo/vendor/plotly.LICENSE.txt). La pantalla de inferencia usa [WebGL](../expo/fusion3d.js).
- **Informe.** Compilá [main.tex](../report/main.tex) con `latexmk -cd -pdf report/main.tex`. Para regenerar la figura del detector, ejecutá `python -m scripts.report.center_voting_figure`.

## Regenerar la demo

El recorrido y las diez fotos interactivas usan la [misma configuración](../scripts/expo/detector.py). Center Voting toma el checkpoint final de [la configuración del proyecto](../src/utils/config.py), con el umbral y el radio de [la evaluación](../config/center_detection/base.yaml). El segmentador es YOLO26M reentrenado con entrenamiento y validación.

Prepará la [reconstrucción y el detector de T02](#reconstrucción-y-fusión-de-t02). El exportador muestra predicciones del detector y omite las coordenadas de los manifiestos privados. Después, desde la raíz del proyecto, ejecutá lo siguiente.

```sh
python scripts/download/download_weights.py \
  --include "segmentation/train_val/yolo26m_trainval_search_winner/last.pt"
python scripts/expo/build_data.py
python expo/build_pipeline.py --n 10 --nube
```

En un Mac compatible podés agregar `--device mps` a `build_data.py`. El segundo exportador reutiliza las detecciones en caché si coinciden los pesos, las fotos y los parámetros. Ambos escriben en `expo/data/`. El navegador lee los resultados precalculados y no necesita acceso a Hugging Face. Las fotos de la selección y las vistas de cada grupo se guardan como JPEG dentro de `pipeline.js` y `ronda.js`. Esto permite que WebGL lea sus píxeles al abrir `expo/index.html` directamente.

La exportación incluida usa la revisión [dd18e8f de los pesos](https://huggingface.co/tower-vision/tower-weights/tree/dd18e8fe5ac2b4073dca55561e7e5a7fabd08668) y [9d8ac30 del dataset](https://huggingface.co/datasets/tower-vision/tower-data/tree/9d8ac3076fe6073fe3b9b30128f9cea3a27a2583). La nueva ejecución en Apple Silicon con PyTorch y MPS dio los siguientes resultados sobre las mismas 167 fotos.

| Etapa | Informe final | Demo actual |
|---|---:|---:|
| Centros 2D | 14.254 | 14.252 |
| Impactos en la torre | 10.087 | 10.083 |
| Grupos 3D | 2.475 | 2.477 |
| Ubicaciones con dos o más vistas | 798 | 800 |

El control de confianza filtra la vista de la foto. El mapa 3D conserva el umbral de 0,75 y agrupa impactos a 0,02 unidades de la reconstrucción.
