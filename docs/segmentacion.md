# Preparar el dataset de segmentación

El dataset revisado contiene 630 pares de máscaras y polígonos de la torre del
frente. En Hugging Face vive en `annotations/segmentation/`, con `masks/<torre>/`,
`labels/<torre>/` y `manifest.json`. Hay una sola máscara por foto, con el nombre
completo de la imagen seguido de `.png`, por ejemplo `foto.JPG.png`.
El manifiesto registra los hashes de máscaras y etiquetas y la revisión realizada.

## Descargar y entrenar en el servidor

Desde la raíz del proyecto, con el código actualizado y acceso al dataset privado:

```sh
python scripts/download/download_dataset.py --segmentation
python scripts/pipelines/run_experiments.py --config config/segmentation/experiments.yaml --device 0
```

La descarga conserva la estructura de Hugging Face bajo `data/raw/`. Incluye las
630 fotos, las máscaras, las etiquetas revisadas y el manifiesto, fijados al mismo
commit. Prefiere fotos en `detection` y recurre a `panoramic` cuando hace falta.

Después de validar todos los hashes, aparta las máscaras y etiquetas antiguas que
ya no pertenecen al manifiesto en `data/raw/.segmentation_backups/<fecha>/`.
Esto corrige también una descarga anterior con dos máscaras para la misma foto.
Los filtros arbitrarios de `--include` conservan archivos anteriores y no activan
esta sincronización; para actualizar segmentación usar `--segmentation`.

Los experimentos y el preparador detectan automáticamente las máscaras descargadas
en `data/raw/annotations/segmentation/masks/`. Si esa carpeta no existe, usan
`data/annotations/segmentation/masks/`, la ubicación del bundle local revisado.
`--masks` permite elegir explícitamente otra raíz.

Los datasets de experimentos se escriben en
`data/processed/experiments/<nombre-del-experimento>/`, con `images/`, `labels/` y
`data.yaml`. Cada salida debe ser nueva o vacía. Si una ejecución anterior ya dejó
archivos, usar `--output data/processed/experiments_v2` para conservarlos.

Cada partición exportada es plana: por ejemplo, `images/train/T01_foto.JPG` y
`labels/train/T01_foto.txt`. El prefijo conserva la torre y evita colisiones entre
fotos homónimas.

## Aumentos durante el entrenamiento

YOLO aplica Albumentations con los parámetros de
[`augmentations`](../config/segmentation/base_yolo.yaml).
El orden es flip horizontal, transformación afín (rotación, traslación y escala
uniforme), brillo y contraste, y desenfoque gaussiano. Las dos primeras
transformaciones mueven juntos la imagen y sus anotaciones. Las dos últimas
afectan solo la imagen. Los aumentos se aplican al cargar cada muestra de
`train`, después de preparar el dataset. En `val` y `test` se conserva el
preprocesamiento determinista del modelo.

## Preparar el dataset sin entrenar

```sh
python scripts/pipelines/segmentation/prepare_dataset.py
```

Genera `data/processed/yolo_seg/`, con la clase `0: structure`. Comprueba dimensiones
y emparejamiento, preserva los polígonos revisados y verifica sus hashes. Las fotos
se enlazan con rutas relativas; usar `--image-mode copy` para copiarlas.
La salida debe ser nueva o vacía; `--output` permite elegir otra carpeta.

El reparto de `config/dataset.py` se aplica antes de entrenar:

| Split | Torres | Imágenes de segmentación |
|---|---|---:|
| train | T01, T04 | 431 |
| val | T05 | 22 |
| test | T02 | 170 |

Se exportan 623 pares. T03 (monoposte) y T06 quedan fuera de los tres splits.

La receta `base_yolo.yaml` usa un tamaño de entrada de
1056 px para entrenamiento y validación. YOLO conserva el aspecto con lotes
rectangulares en validación. El entrenamiento dura hasta 200 épocas, con
paciencia 40, AdamW a 0.0001 y batch efectivo 16.
1056 es múltiplo de 24 y 32, válido para ambas familias. El comando de inferencia
recibe `--weights` con el checkpoint local y usa 1056 px por defecto.

Las máscaras (versión 2 del manifiesto) cubren la estructura de la torre del frente
como una superficie continua: los huecos entre barras, donde se ve el fondo, están
rellenos. Se obtuvieron de la versión anterior con un cierre morfológico de kernel
proporcional al ancho de la torre más relleno de huecos, que solo agrega píxeles, y
se revisaron una por una, con retoques de pincel donde hizo falta. El manifiesto
registra para cada máscara si quedó rellena, retocada u original. Las etiquetas
TXT son los contornos externos de esas máscaras.

Para convertir solamente máscaras de otra fuente a TXT:

```sh
python scripts/pipelines/segmentation/convert_sam2yolo.py --source-dir ruta/masks --output-dir ruta/labels_nuevos
```

Si la fuente incluye un manifiesto revisado, conserva sus TXT y valida los hashes.
Para otras máscaras extrae contornos externos; los polígonos no conservan huecos.

## Descargar pesos entrenados

Con `HF_TOKEN` configurado o después de ejecutar `hf auth login`:

```sh
.venv/bin/python scripts/download/download_weights.py
```

Descarga todos los `.pt` y `.pth` de `tower-vision/tower-weights` en `weights/`,
conservando las carpetas de Hugging Face. Los pesos quedan bajo
`weights/segmentation/<experimento>/`. Para descargar solo los mejores checkpoints:

```sh
.venv/bin/python scripts/download/download_weights.py --include "*/best.pt"
```

Ese filtro incluye los `best.pt` disponibles en la revisión elegida. Para limitar la descarga a segmentación usá `--include "segmentation/*/best.pt"`.

La descarga omite los pesos locales cuyo tamaño y hash coinciden con la revisión
remota. Solo baja los faltantes, incompletos o distintos. Si ya están todos,
informa que están verificados y termina sin descargar archivos.

Para descargar únicamente los pesos de YOLO26x:

```sh
.venv/bin/python scripts/download/download_weights.py --include "segmentation/yolo26x*/*.pt"
```

`--output-dir` cambia el destino, `--repo-id` cambia el repositorio de modelos
y `--revision` permite fijar una rama, etiqueta o commit. Si el filtro no encuentra
pesos, el script informa el error. La lógica de descarga está en
`src/data/huggingface.py`.

## Subir los pesos a Hugging Face

Después de entrenar, configurar `HF_TOKEN` con permisos de escritura o ejecutar
`hf auth login` en el servidor. Para subir los pesos y resultados de todos los
experimentos, conservando sus subcarpetas:

```sh
.venv/bin/python scripts/upload/upload_weights.py \
  --folder artifacts/segmentation \
  --repo-id tower-vision/tower-weights
```

Para subir únicamente la carpeta de pesos de un experimento:

```sh
.venv/bin/python scripts/upload/upload_weights.py \
  --folder artifacts/segmentation/yolo26l_seg_1056_seed42/weights \
  --repo-id tower-vision/tower-weights \
  --path-in-repo yolo26l_seg_1056_seed42/weights
```

El script sube todo el contenido de `--folder`. El destino predeterminado es la
raíz del repositorio; `--path-in-repo` permite elegir una subcarpeta. Crea un
repositorio de modelos privado si no existe y conserva la visibilidad si ya
existe. Los archivos que coincidan en destino se actualizan en un nuevo commit.
