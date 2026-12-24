# Anotación de centros de deterioro

Marcá un punto sobre la superficie donde se vea deterioro del recubrimiento. La clase `coating_loss` incluye pérdida localizada de pintura, descascarado y desgaste visible. Para una franja larga, distribuí los puntos a lo largo del daño. Una foto revisada con una lista de centros vacía representa una negativa para esa vista.

El manifiesto conserva cada centro como `[x, y]` en píxeles de la imagen original. El estado de revisión, las notas y el repaso se guardan en archivos separados del manifiesto.

## Visor de centros

Descargá las [anotaciones privadas](reproduccion.md#anotaciones-privadas) y las [fotos de detección](reproduccion.md#datos-y-anotaciones). Para marcar a mano los centros de `coating_loss` que usa el detector de puntos:

```sh
.venv/bin/python scripts/labeling/centers.py
```

Abrí <http://127.0.0.1:8767>. El visor abre las [anotaciones vigentes](reproduccion.md#anotaciones-privadas) con la asignación de Mathi. Usá **Split** para elegir Train, Val o Test. **✓ Revisada y siguiente** actualiza los centros y el estado de revisión que lee el entrenamiento.

- **Clic** sobre un daño agrega un centro. Arrastrá un punto para moverlo. Al seleccionarlo, aparece una **×** arriba para borrarlo. También podés usar **Supr** para borrar y **Ctrl+Z** o **⌘Z** para deshacer.
- La **rueda** amplía donde está el cursor. Arrastrá sobre la foto para moverla. En el modo **Dibujar zona dudosa**, usá **Espacio + arrastrar** o el botón central del mouse para mover la foto. **F** vuelve a ajustar la foto y **← / →** cambian de imagen.
- **Mapa de calor (H)** muestra u oculta la confianza del modelo como una capa semitransparente debajo de los puntos. Podés seguir agregando y corrigiendo centros mientras se calcula. La capa sigue activada al cambiar de foto.
- En un defecto alargado, distribuí los puntos sobre el daño visible.
- **✓ Revisada y siguiente** (o **Enter**) marca la imagen como revisada, guarda y pasa a la próxima pendiente. Al revisarla, `center_source` pasa a `manual`.

Para habilitar el mapa de calor en la revisión vigente, iniciá el visor con `--weights ruta/al/checkpoint.pt`. El visor calcula el mapa la primera vez que lo pedís para una foto y lo reutiliza mientras el servidor sigue abierto.

El visor guarda el estado de revisión en `data/annotations/center_detection/originals/metadata_center_review.json` y los respaldos en `data/annotations/center_detection/originals/manual_labeling_backups/`. Podés cargar un reparto con `--batches ruta/al/reparto.json` o una ronda de repaso con `--round ruta/a/la/ronda.json`. El guardado usa bloqueo y control de versiones. Si otra sesión editó la misma foto, recargá antes de volver a guardar.

## Deterioro sintético

En el mismo visor, elegí **Modo → Deterioro sintético**. La lista muestra las fotos revisadas del manifiesto activo. Podés filtrar por **Lote de revisión**, **Split** y **Torre**.

- Elegí **Descascarado**, **Raspón lineal** o **Picado**. Podés usar **Negro**, **Gris** o **Gris claro** y ajustar el ancho de **5 a 40 px** en la foto original y la intensidad. Hacé clic para una marca localizada o arrastrá para una franja. La textura se adapta a la iluminación de la superficie. El pincel marca un centro por trazo corto y dos por trazo largo si quedan suficientemente separados.
- Los centros nuevos aparecen en naranja. **Centros y dudas** permite ocultar las anotaciones para mirar la textura. Usá **Deshacer** para quitar el último trazo y **Espacio + arrastrar** para mover la foto.
- **Guardar variante** exporta un PNG de la misma resolución y suma sus centros a los de la foto base. Con **Enter**, el visor guarda la variante y pasa a la siguiente imagen del filtro. La copia hereda los puntos y rectángulos dudosos. Podés volver a la misma foto durante la sesión para retomar un borrador, o usar **Nueva variante** tras guardar para pintar otra copia desde cero.

La foto base y el manifiesto original se conservan. Las variantes se guardan en `synthetic_brush/images/` junto a `synthetic_brush/metadata_center.jsonl`, al lado del manifiesto que abrió el visor.

Para entrenar Center Voting con originales y variantes, usá el manifiesto original como `data` y el que muestra **Guardar variante** como `synthetic_data` en el experimento. Para usar las variantes guardadas con el pincel, configurá estas rutas.

```yaml
data: data/annotations/center_detection/originals/metadata_center.jsonl
synthetic_data: data/annotations/center_detection/originals/synthetic_brush/metadata_center.jsonl
```

La preparación agrega las variantes de **Train** al entrenamiento para mantener cada copia en la misma partición que su foto base. Las variantes de **Val** y **Test** se guardan con su partición y quedan fuera del entrenamiento.

### Lote de deterioros

Elegí **Modo → Lote de deterioros** para recorrer las variantes generadas a partir de las fotos revisadas. En la lista, el número, el tipo, el ancho y la intensidad de cada marca sirven para ubicarlo en la foto. Hacé clic en sus datos para ampliarlo o en **Quitar** para borrar ese trazo y sus centros de la variante. El cambio se guarda en el momento. Al quitar la última marca, la variante sale del lote.

Para abrir las variantes guardadas, iniciá el visor de centros y abrí [Lote de deterioros](http://127.0.0.1:8767/?mode=scratch-batch). Para pintar sobre fotos revisadas del manifiesto activo, abrí [Deterioro sintético](http://127.0.0.1:8767/?mode=synthetic).

El navegador recuerda la última foto que abriste en el lote y la vuelve a mostrar cuando retomás. Debajo del selector aparece tu posición en la lista, por ejemplo **Imagen 30/45**. Si aplicás filtros, el contador usa las fotos que coinciden.

El lote tiene su propio manifiesto en `synthetic_brush/scratch_batch/metadata_center.jsonl`, junto al manifiesto de originales. Podés pasar esa ruta como `synthetic_data` para usar las variantes de Train que queden después de revisar el lote.

### Lote adaptado a la superficie

Para generar las siete formas de `coating_loss` de V4 sobre todas las fotos revisadas, ejecutá desde la raíz del repositorio y elegí una carpeta de salida nueva:

```sh
.venv/bin/python -m scripts.labeling.adaptive_batch --version 4 --output artifacts/desgaste_v4 --seed 427
```

Para probar otra distribución, cambiá la semilla y la carpeta. La semilla de cada foto depende de su identidad, así que incorporar nuevas revisiones no reordena las marcas de las anteriores.

El script usa las fotos con estado `reviewed` del manifiesto de originales. Las fotos originales, los centros y las zonas dudosas se conservan.

**Comparar V3 con V4** muestra pares con la misma versión de la foto anotada, posición de generación, pintura, forma y semilla del trazo. El índice usa los pares PNG de ambas carpetas mediante rutas relativas. Los centros corresponden a V4 y pueden desplazarse hacia la parte más visible. Para ver los dos tipos nuevos, desactivá la comparación.

V4 conserva una sola clase. El acabado combina pintura residual, imprimación y metal expuesto. Estima la profundidad de la pérdida con la distancia al borde y campos de textura irregulares. En las zonas más gastadas deja restos de color. Aplica el desenfoque al cambio de material y conserva el detalle de la foto original.

El generador parte de cinco formas visuales. Las proporciones iniciales son escama irregular (34 %), pérdida en arista (26 %), abrasión difusa (16 %), raspón interrumpido (12 %) y picado agrupado (12 %). Son pesos de muestreo elegidos para explorar las formas. Las anotaciones reales indican centros y no distinguen esos subtipos. Si una marca no cabe, el generador intenta una escama pequeña. La cantidad propuesta varía entre 1 y 8 por copia y crece con la raíz cuadrada del número de centros originales más uno. Una marca larga puede aportar dos centros.

En copias con dos o más marcas, V4 puede reemplazar la última por desgaste junto a un bulón o en un borde de unión. Busca grupos de fijaciones de tamaño similar sobre pintura roja. El primer tipo sigue un sector irregular del contorno y protege el centro de la fijación. El segundo requiere una línea cercana con pintura a ambos lados y una diferencia de luminosidad sostenida. Si no encuentra una opción válida, vuelve a las formas generales. Estas ubicaciones son estimaciones visuales y no anotaciones verificadas de bulones o placas.

El generador busca continuidad de pintura dentro de la máscara, estima la dirección y el foco del perfil y conserva el detalle local. Evita las regiones dudosas y deja 20 px de margen alrededor de centros confirmados e ignorados. La máscara de estructura puede incluir fondo entre perfiles. Conviene revisar la ubicación y el contraste de las marcas antes de entrenar.

`variants.jsonl` registra las coordenadas originales, semillas, formas, procedencia y suma de verificación de cada variante. Conservá la carpeta `pairs/` junto al archivo. Los pares PNG permiten reconstruir la imagen completa sin recomprimir la foto base. Para materializar las copias revisadas de Train en una carpeta nueva con espacio para los PNG, ejecutá lo siguiente.

```sh
.venv/bin/python -m scripts.labeling.adaptive_batch --output artifacts/desgaste_v4 \
  --export-train data/synthetic/desgaste_v4_train
```

El manifiesto para `synthetic_data` es `data/synthetic/desgaste_v4_train/metadata_center.jsonl`. El exportador verifica que la revisión siga vigente y reconstruye solo las fotos revisadas de Train. Val y Test quedan para comparación visual. Para los experimentos que requieren un mínimo de variantes, comprobá que el tamaño del lote alcance antes de elegir la receta.

## Revisar propuestas de IA

Las propuestas guardadas aparecen como puntos verdes y las zonas dudosas como rectángulos violetas cuando la foto tiene procedencia de IA. Usá **Centros IA** y **Dudas IA** para alternar su visibilidad. Cambiá el filtro de estado a **Pendientes** para continuar la revisión.

- Seleccioná un punto o una zona y tocá la **×** encima de la marca o presioná **Supr** para borrarla. El selector en **Comparación con IA** también selecciona la marca y amplía esa parte de la foto. **Deshacer** revierte la última edición.
- Marcá un centro nuevo con un clic. Dentro de una zona dudosa, usá **Mayús + clic**. Presioná **C** para alternar entre marcar centros y **Dibujar zona dudosa**. En modo de dibujo, arrastrá sobre la foto para crear el rectángulo. También podés pasar un punto seleccionado a dudoso o volver a confirmarlo.
- Confirmá un centro cuando veas una interrupción localizada del recubrimiento. Dejá como dudoso el gris que pueda ser sombra, suciedad, un borde o una fijación. Una foto sin propuestas sigue pendiente hasta que la revises. Si queda algo por resolver antes de usarla como negativa, podés guardar **Necesita revisión** con una nota y seguir con la foto siguiente.

La carpeta guarda los centros confirmados en `objects.center`, los puntos dudosos en `objects.ignore` y los rectángulos dudosos en `ignore_regions_xyxy` dentro de `metadata_center.jsonl`. Los puntos y rectángulos usan píxeles originales. El progreso y el origen de las marcas IA quedan en `metadata_center_review.json`. Después de guardar un borrado, la marca sigue fuera al volver a abrir la foto.

Para retomar el avance, volvé a usar el mismo comando. Los archivos se pueden cruzar por `tower_id` y `file_name` para seleccionar las fotos con `status: reviewed`. El campo `split` conserva la partición original.

Para reetiquetar **Train** con el mapa de calor del modelo entrenado con **Test** y **Val**, iniciá el visor con ese checkpoint:

```sh
.venv/bin/python scripts/labeling/centers.py \
  --weights artifacts/center_detection/resnet18_val_test_as_train/last.pt \
  --port 8768
```

Abrí [Train con mapa de calor](http://127.0.0.1:8768/?split=train&heatmap=1). Usá **H** para mostrar u ocultar el mapa mientras corregís los centros.

## Experimentos con las anotaciones vigentes

El script entrena con las fotos revisadas de Train y elige `best.pt` por F1 en Val (T05). La pérdida de Val desempata. Cada corrida dura hasta 80 épocas y se detiene tras 20 épocas consecutivas sin mejora en Val.

La suite calcula F1 con un radio de acierto de 20 px y fusiona votos vecinos a 17 px, tanto en Val como en Test.

Cada corrida de búsqueda guarda `val_metrics.json` junto a `best.pt`, con las métricas por recorte de T05. Los modelos finales reentrenados con Train + Val se evalúan en las 167 fotos de T02 y guardan `test_metrics.json`. El [manifiesto de originales](reproduccion.md#anotaciones-privadas) contiene 53 fotos revisadas a mano y 114 con propuestas de IA pendientes de revisión en T02.

El [manifiesto sintético V5](reproduccion.md#anotaciones-privadas) reúne 1.000 JPEG a resolución original, calidad 95 y crominancia 4:4:4. Las 234 fotos de Train revisadas al generar el banco (58 de T01 y 176 de T04) aportan cuatro rondas completas y una parcial de 64 fotos. Las semillas van de 527 a 531. Cada ronda mezcla ambas torres proporcionalmente. El primer bloque de 300 incluye todas las fuentes.

El generador mide contraste y dimensiones aproximadas alrededor de los centros reales, estratifica por torre, color y luz y elige entre siete formas. Cada original pasa por cuatro franjas de densidad de 1 a 4, 5 a 8, 9 a 13 y 14 a 20 marcas en orden aleatorio. La ronda parcial usa de 4 a 15. En perfiles con poca superficie disponible se admite reducir el total solicitado. Los daños largos y continuos tienen un centro sobre el área visible. Los separados por pintura sana pueden conservar dos. La selección de best.pt durante el entrenamiento usa ventanas de Val. Para medir el F1 global por foto usá wear_score.

Para reproducir desde la raíz del proyecto con las mismas anotaciones, fotos y máscaras, ejecutá los siguientes comandos en un entorno con las dependencias del proyecto. La carpeta de trabajo es `artifacts/desgaste_v5_1000`. Ahí se guardan la calibración, los registros intermedios y la auditoría. Para regenerar desde cero o con nuevas revisiones, exportá `WEAR_BANK_DIR` y `WEAR_BANK_CACHE` apuntando a dos carpetas nuevas antes de ejecutar los tres comandos. El verificador exige que Train siga coincidiendo con las fuentes medidas. Sólo con `--publish` actualiza el manifiesto vigente.

```sh
.venv/bin/python -m scripts.labeling.wear_bank
.venv/bin/python -m scripts.labeling.check_wear_bank --publish
.venv/bin/python -m scripts.labeling.wear_bank_examples
```

Para preparar los recortes de las 1.000 imágenes en una carpeta nueva sin iniciar el entrenamiento ni evaluar Test:

```sh
.venv/bin/python -m scripts.pipelines.center_detection.run --prepare-only
```

Ejecutá toda la suite con un solo comando:

```sh
.venv/bin/python -m scripts.pipelines.center_detection.run --device 0
```

La suite cruza ocho recetas de ResNet18 con tres porcentajes de muestreo sintético (20 %, 25 % y 30 %). Los bancos de 200, 300, 400, 500 y 700 variantes usan tantos recortes por época como haya en su dataset de Train. Las recetas con sufijo `_epoca300` usan los bancos completos de 500, 700 y 1.000 variantes con el mismo número de extracciones por época que la receta de 300. El porcentaje fija la proporción esperada de recortes sintéticos en el muestreo con reemplazo. Cada banco usa el comienzo del manifiesto V5. La aumentación de Train incluye escala uniforme de 0,97 a 1,03, giro de hasta 5° y traslación de hasta 1 % por eje, con probabilidad de 30 %, y brillo y contraste de hasta ±10 %, con probabilidad de 30 %.

```sh
.venv/bin/python -m scripts.pipelines.center_detection.run --list
.venv/bin/python -m scripts.pipelines.center_detection.run \
  --experiment resnet18_sinteticas_300_p25 --device 0
```

Las recetas con sintéticas usan el manifiesto V5 descargado del dataset privado y buscan sus JPEG en `data/synthetic/desgaste_v5_1000/images/`. Para elegir otro banco, pasá un manifiesto local con `--synthetic` o indicá el repositorio y el manifiesto de Hugging Face con `--hf-repo` y `--hf-manifest`. `--hf-revision` permite fijar un commit. Para acceso privado usá `hf auth login` o `HF_TOKEN`. El script descarga las variantes válidas de Train que requiere la selección y las fotos originales faltantes.

Por defecto, las descargas, los recortes y los resultados quedan en `runs/center_detection/v5_epoch_budget/`. Usá `--run-dir` para elegir un volumen con espacio para las imágenes y los recortes. Los recortes se reutilizan en las corridas que usan el mismo lote preparado. Para preparar sin entrenar, agregá `--prepare-only`. Para reevaluar checkpoints existentes sobre Val, usá `--evaluate-only` con su `--run-dir`. Para evaluar en T02 un checkpoint final de Train + Val, usá `evaluate_splits.py --final-test --checkpoint RUTA`. En un Mac compatible usá `--device mps` y para CPU, `--device cpu`.
