# Center Voting con 200 fotos revisadas

> **Propuesta del 14 de diciembre de 2026.** Este documento registra las decisiones previas al entrenamiento final. Para reproducir la evaluación de T02, consultá la [guía técnica](reproduccion.md) y el [informe](../report/main.pdf).

El mejor F1 de la comparación histórica aportada por el equipo fue **19,4 % con 300 sintéticas**. La suite actual usa el banco V4 oscuro y las doce recetas de la sección 5. El F1 de la suite se mide a 20 px y los votos se fusionan a 17 px.

La primera decisión es si los daños agregados ayudan a encontrar deterioro real **a igual cantidad de falsas alarmas**. La segunda es cuánto aporta ampliar el banco de variantes. Para el uso en reconstrucción, importa especialmente el rendimiento en fotos fijas.

## 1. Qué datos tenemos

Crucé los [centros](reproduccion.md#anotaciones-privadas) con el [estado de revisión](reproduccion.md#anotaciones-privadas) por torre y archivo. Incluí solo las filas revisadas de las cuatro torres activas.

| Partición | Torre | Revisadas | Centros | Sin centros | Zonas dudosas | Recortes |
|---|---|---:|---:|---:|---:|---:|
| Train | T01 | 58 | 1.460 | 0 | 907 | 570 |
| Train | T04 | 142 | 2.464 | 6 | 7.402 | 1.070 |
| **Train total** | | **200** | **3.924** | **6** | **8.309** | **1.640** |
| Val | T05 | 22 | 230 | 6 | 2.427 | 496 |
| Test revisado | T02 | 53 de 167 | 1.912 | 0 | 5.935 | — |

Calculé las ventanas con la [configuración local](../config/crops/config.yaml), las máscaras y las reglas del [preparador](../src/preprocessing/center_detection/prepare_data.py), sin escribir los JPG. Train tiene 1.106 recortes positivos y 534 negativos. Val tiene 66 positivos y 430 negativos. En Val, los solapamientos convierten 230 centros únicos en 376 apariciones. Por eso conviene validar sobre la foto entera tras fusionar votos.

- **Distribución entre torres.** T01 aporta el 29 % de las fotos, el 35 % de los recortes y el 37 % de los centros. Empezaría sin balanceo 50/50. Las seis fotos sin centros son de T04. Mantenerlas como originales y respetar las zonas dudosas evita enseñar que todo lo ambiguo es fondo sano.
- **Densidad.** En T01, 592/1.460 centros tienen otro a 17 px o menos. En T04 son 35/2.464 y en Val, 29/230. La fusión de 17 px puede suprimir vecinos legítimos. Medir una variante de 12 px sobre los mismos votos antes de pensar en cambiar la pérdida. Para ese análisis, mantener fijo el radio de acierto de la suite en 20 px.
- **Captura.** Train contiene 194 fotos con cámara FC9113 y seis fotogramas. Las seis fotos fijas de Val y las 53 revisadas de Test indican FC9184 en EXIF. De las seis de Val, cuatro son de 4.032 px de ancho y dos de 8.064. Las otras 16 imágenes de Val proceden de solo cuatro videos. Cámara, escala, torre e iluminación pueden influir a la vez.
- **Cobertura de test.** Quedan 114 fotos pendientes de T02. Las 53 revisadas son positivas y pertenecen a una torre ya consultada en experimentos anteriores. No representan por sí solas la tasa de falsas alarmas en fotos sanas. Congelar recetas antes de abrir resultados nuevos y terminar la revisión sin mirar predicciones de los candidatos. Si hacen falta resultados intermedios, separar las 53 del total mixto y marcarlo como provisional.

## 2. Qué evidencia aportan las corridas anteriores

### Resultados del gráfico aportado por el equipo

En T02, con ResNet18 y confianza 0,75, la corrida con 300 sintéticas obtuvo 19,4 % de F1. Tanto 1.000 como 1.000 con layer3 obtuvieron 18,0 %. La aumentación fuerte con 1.000 dio 13,7 % y el baseline, 11,2 %. La ventaja de 300 fue de 1,4 puntos sobre 1.000 y 8,2 puntos sobre el baseline. La captura no especifica el radio de coincidencia, la versión de las anotaciones ni la fracción de recortes sintéticos. Los nuevos experimentos vuelven a probar el tamaño ganador con el mismo presupuesto de entrenamiento.

### Comparación histórica con 3.000 variantes

En la corrida de `compu_1` del commit `f440731` había 159 originales revisadas, 58 de T01 y 101 de T04, con 2.669 centros. Las 159 siguen iguales. Las 41 nuevas aportan 1.255 centros. En cambio, las 22 imágenes de Val pasaron de 87 a 230 centros. Los dos modelos usaron T02 completo con 20 revisadas y 147 pendientes, 7.225 centros, confianza 0,75, coincidencia 15 px y fusión 17 px.

| Entrenamiento | TP | FP | Precisión | Recall | F1@15 | FP/foto |
|---|---:|---:|---:|---:|---:|---:|
| 159 reales | 595 | 2.768 | 17,69 % | 8,24 % | 0,1124 | 16,57 |
| 159 + 3.000 editadas | 2.012 | 16.279 | 11,00 % | 27,85 % | 0,1577 | 97,48 |

**El segundo modelo recuperó 1.417 centros más a cambio de 13.511 falsas alarmas adicionales**, unas 9,5 por cada acierto extra. El F1 mejoró 4,53 puntos porcentuales. Usé el mejor checkpoint final de la época 23, con parada en la 43. El F1 de 0,1271 de la época 2 era provisional.

La duración de una época pasó de 1.394 a 40.957 recortes. Con batch 2 son 697 frente a 20.479 actualizaciones, **29,4 veces más**. El 96,6 % de los recortes del segundo conjunto venía de imágenes editadas, incluyendo recortes sin daños agregados visibles. Cambiaron a la vez el presupuesto, la proporción de fuentes y el número de variantes. Esa comparación justifica probar sintéticas, pero no identifica la cantidad óptima.

### Comparaciones más antiguas

En la serie por recortes de T02, con 3.612 ventanas, confianza 0,75 y fusión 12 px, los F1 fueron los siguientes.

| Originales + editadas | Val @10 | Test @10 | Test @20 |
|---|---:|---:|---:|
| 43 + 0, solo T01 | 0,0000 | 0,0375 | 0,0431 |
| 43 + 43, solo T01 | 0,0000 | 0,0409 | 0,0480 |
| 65 + 65, T01 y T04 | 0,0687 | 0,1178 | 0,1391 |
| 100 + 100 | 0,0344 | 0,1317 | 0,1560 |
| 131 + 302 | 0,0331 | 0,1531 | 0,1803 |

La serie favorece estudiar la mezcla en las dos torres. Entre 65 y 131 cambiaron simultáneamente las fotos, las variantes y el entrenamiento. El orden de Val se invirtió en Test. También hubo una corrida solo sintética con 0,0295 en Test @10. Estos resultados por ventana no se comparan numéricamente con el F1@15 de foto completa.

En la suite histórica se usaban otras anotaciones, 419 reales, coincidencia 10 px y fusión 12 px. La última columna aplica en T02 la confianza elegida en T05.

| Receta | Test a 0,75 | Confianza elegida | Val calibrada | Test calibrado |
|---|---:|---:|---:|---:|
| ResNet18 layer4 | 0,1037 | 0,85 | 0,1946 | 0,1283 |
| 25 % de sintéticas de otras torres | 0,1316 | 0,73 | 0,1909 | 0,1263 |
| Aumentación combinada | 0,1161 | 0,81 | 0,1776 | 0,1293 |
| Focal γ = 0 | 0,1033 | 0,96 | 0,1939 | 0,1214 |
| ResNet18 layer3 + layer4 | 0,1195 | 0,81 | 0,1995 | 0,1351 |
| RegNet Y 1.6 GF | 0,1225 | 0,74 | 0,1629 | 0,1201 |
| Solo escala | 0,1007 | 0,80 | 0,1883 | 0,1170 |

El aparente beneficio del 25 % cambió de +0,0279 a −0,0020 al calibrar. Esa tanda usaba 280 imágenes de T07–T21, salvo T09, distintas de las ediciones V4. La ventaja de layer3 fue pequeña. En 5.000 remuestreos pareados de las 167 fotos con semilla 42, el intervalo percentil 95 % de su diferencia frente a layer4 fue de −0,0023 a +0,0152. Para las sintéticas fue de −0,0086 a +0,0046. Es una estimación descriptiva con umbrales fijos, sensible a la correlación entre tomas de una torre. No estima variación entre entrenamientos o torres.

Otra ResNet18 anterior llegó a 0,1553 en ese protocolo. La variante con solo las cabezas entrenables completó 55 épocas, con máximo 0,1670 en recortes de Val. Falta su evaluación por foto en la tabla histórica. El piloto de negativos difíciles bajó de 76,8 a 60,4 FP/foto con F1 casi igual, 0,1351 a 0,1359. La fusión multivista alcanzó 0,1713 explorando T02. La evaluaría aparte como parte del sistema 3D.

## 3. Reevaluación sobre las 22 imágenes actuales de T05

Volví a inferir con tres checkpoints disponibles, sobre los originales a resolución nativa, con el [detector del repositorio](../src/models/center_detection/inference.py) en CPU. Usé la misma grilla para todos, fusión a 17 px, emparejamiento uno a uno a 15 px y exclusión de predicciones sin pareja en zonas dudosas. Barrí 70 umbrales entre 0,30 y 0,99. [Curvas completas por tipo de captura](centros_200_t05.csv).

| Checkpoint | F1 a 0,75 | FP/foto a 0,75 | Umbral de máximo F1 | F1 máximo | FP/foto allí | F1 por bloques |
|---|---:|---:|---:|---:|---:|---:|
| 419 reales históricas | 0,0730 | 59,18 | 0,81 | 0,0815 | 31,27 | 0,0786 |
| 65 reales + 65 editadas | 0,0678 | 2,50 | 0,67 | 0,0829 | 5,32 | 0,0637 |
| 159 reales + 3.000 editadas | **0,1091** | 15,55 | 0,82 | **0,1222** | 10,50 | **0,1152** |

El F1 máximo usa los mismos datos para elegir y medir el umbral. Para comprobar sensibilidad separé seis grupos, las ráfagas 0611–0612 y 0613–0616 y los videos 0617, 0618, 0619 y 0621. Elegí el umbral en cinco grupos y lo apliqué al restante, rotando y sumando los conteos. Para 159 + 3.000, los umbrales fueron de 0,81 a 0,85. Esto controla parcialmente el optimismo de calibración. Los checkpoints ya fueron seleccionados con versiones anteriores de T05.

| Mayor recall observado en la curva | Hasta 5 FP/foto | Hasta 10 FP/foto | Hasta 20 FP/foto |
|---|---:|---:|---:|
| 419 históricas | 1,74 % | 5,22 % | 10,43 % |
| 65 + 65 | **5,65 %** | 8,26 % | 10,43 % |
| 159 + 3.000 | 5,22 % | **11,74 %** | **15,22 %** |

A 5 FP/foto la diferencia entre 65 + 65 y 159 + 3.000 es **un solo acierto**. A 10, el modelo de 3.000 recupera 27 centros, frente a 19 y 12. A confianza 0,85 logra F1 de 0,1205 con 8,68 FP/foto. La curva es específica del checkpoint. Ninguno de estos tres es el futuro control de 200 revisadas.

**El resultado global esconde un problema en fotos fijas.** A 0,75 el de 3.000 obtiene 33/145 centros en video y 0/85 en las seis fotos fijas, cuatro de ellas positivas. En las mismas fotos, 65 + 65 obtiene 0/85 y el histórico 3/85 con 285 falsos positivos. En el primero, una única toma de video aporta 11 de los 33 aciertos. Las seis imágenes sin centros de T05 acumulan 95 de sus 342 falsos positivos.

Comprobé dimensiones y orientación EXIF de los originales. El modelo de 3.000 sigue en 0/85 a confianza 0,30 a escala nativa. Al reducir las seis fotos a la mitad con interpolación bilineal y devolver los votos a píxeles originales antes de fusionar, recupera 1/85 a 0,75 y 9/85 a 0,30, estos últimos con 119 FP. Esto justifica probar escala y apariencia en condiciones controladas. Hay muy pocas escenas para atribuir el problema a una cámara o para recomendar media resolución por defecto.

## 4. Cómo preparar las sintéticas

El lote V4 actual contiene 163 variantes de Train con versión vigente, una por original de T01 y 105 de T04. Faltan **37 originales de T04**, que concentran 1.221 de los 3.924 centros reales. No reutilizaría ese lote como si cubriera el conjunto completo.

1. Generar tres rondas de 200 variantes y media ronda de 100, con semillas 427 a 430. Cada ronda completa incluye una variante por original.
2. Ordenar cada ronda en dos mitades aleatorias de 29 bases de T01 y 71 de T04 cada una. Usar los primeros 300, 500 y 700 registros del mismo manifiesto. Guardar las rondas en carpetas separadas para evitar colisiones de nombres.
3. Conservar centros reales, regiones dudosas y escala original. Mantener la densidad de V4 como referencia. En las 163 imágenes hay 657 marcas que suman 684 centros nuevos, 4,2 por variante. De las marcas, 633 están en rojo y 24 en blanco. Auditar ejemplos rojos, blancos, tornillos, uniones, sombras y bordes por torre, comparándolos con defectos reales. No forzar una proporción 50/50 sin medir la superficie disponible.
4. Registrar por separado el origen del archivo y la presencia de una marca nueva en la ventana. Con el preparador actual las 163 variantes darían 1.611 recortes, de los cuales **692 (43 %) incluyen al menos un centro agregado**. Si se muestrea 25 % de fuente sintética, solo alrededor de 11 % del total contendría un centro nuevo bajo esa distribución. Las ventanas restantes pueden incluir fragmentos o repetir contexto. Medir ese porcentaje en cada banco.
5. Para atribuir la mejora al render, usar igual grilla, máscara de la foto padre, cobertura y política de negativos en ambos orígenes. Conservar fijos los recortes negativos entre corridas y equipos.

## 5. Matriz de entrenamiento

Todas las filas mantienen las 200 fotos originales disponibles. Las proporciones son probabilidades por recorte. La columna de recortes muestra cantidades esperadas por época, con muestreo con reemplazo en las mezclas. Cada época equivale a 820 pasos del optimizador.

| ID | Variantes | Fracción de variantes | Reales + variantes por época | Pregunta |
|---|---:|---:|---:|---|
| R | 0 | 0 % | 1.640 + 0 | ¿Qué logra la receta real con barajado normal? |
| S300 | 300 | 25 % | 1.230 + 410 | ¿Se mantiene la ventaja histórica de 300? |
| S300-P35 | 300 | 35 % | 1.066 + 574 | ¿Ayuda aumentar el muestreo con las mismas 300 variantes? |
| S400 | 400 | 25 % | 1.230 + 410 | ¿Qué cambia al ampliar el banco de 300 a 400? |
| S500 | 500 | 25 % | 1.230 + 410 | ¿Ayudan 200 variantes adicionales? |
| S700 | 700 | 25 % | 1.230 + 410 | ¿Aporta variedad el banco completo al 25 %? |
| S700-P35 | 700 | 35 % | 1.066 + 574 | ¿Aporta variedad el banco completo al 35 %? |
| S300-L3 | 300 | 25 % | 1.230 + 410 | ¿Mejora S300 al descongelar también layer3? |
| S400-L3 | 400 | 25 % | 1.230 + 410 | ¿Mejora S400 al descongelar también layer3? |
| S500-L3-P35 | 500 | 35 % | 1.066 + 574 | ¿Cómo rinde layer3 con 500 variantes al 35 %? |
| S700-L3 | 700 | 25 % | 1.230 + 410 | ¿Cómo rinde layer3 con el banco completo al 25 %? |
| S700-L3-P35 | 700 | 35 % | 1.066 + 574 | ¿Cómo rinde layer3 con el banco completo al 35 %? |

Las doce corridas usan la semilla 42 y hasta 80 épocas, con parada tras 20 épocas consecutivas sin mejora en T05. El F1 elige el mejor checkpoint y la pérdida de Val desempata. Cada par de igual tamaño usa las mismas variantes.

**Receta común.** ResNet18 con pesos ImageNet, layer4 y cabezas entrenables, grilla nativa 1.024/768, batch 2, acumulación 1, AdamW, tasas 0,0003 y 0,00003 para cabezas y backbone, decaimiento 0,0005, focal γ = 2 y peso de offsets 1,5. En Train se usa escala uniforme de 0,97 a 1,03 y traslación de hasta 1 % por eje con probabilidad de 30 %. Los cambios de brillo y contraste son de hasta ±10 %, con probabilidad de 30 %. Usar `balance_towers: false`, `match_real_epoch_size: true` y `synthetic_fraction` según la fila. Congelar versión del código, máscaras, manifiestos, semillas y hashes de las ventanas.

## 6. Protocolo propuesto para analizar la validación por foto

1. **Unidad de evaluación.** Inferir sobre la foto original completa, fusionar globalmente a 17 px, emparejar uno a uno a 15 px y descontar predicciones sin pareja dentro de zonas dudosas. Calcular micro-F1 como 2TP/(2TP+FP+FN). Guardar también @10 y @20, precisión, recall, FP/foto, FP en imágenes sin centros y distancias mediana y p90. Informar por separado las predicciones ignoradas y las emitidas antes de descontar dudas. Estas últimas reflejan la carga real del revisor.
2. **Elegir en T05.** Medir por foto cada dos épocas. Guardar votos y puntuaciones para evaluar umbrales 0,30–0,99 de a 0,01. Incluir siempre 0,75 para continuidad. Para cada checkpoint, estimar el F1 dejando fuera un bloque de captura por vez, calibrando en los otros cinco y acumulando TP, FP y FN de los bloques omitidos. Elegir la época con mayor F1 agrupado, desempatar con menor pérdida y luego con la época anterior. Ajustar el umbral final sobre T05 completa una vez elegido el checkpoint. Es validación para selección y no una estimación independiente.
3. **Comparar a costo operativo similar.** Medir también el mayor recall con hasta 5, 10 y 20 FP/foto en Val. Usaría 10 como referencia provisional, sin asumir que sea un límite del proyecto. Elegir esos umbrales en Val y aplicarlos intactos en Test. Reportar la tasa que efectivamente resulte allí. Una mejora que desaparece al equiparar FP puede deberse a la calibración.
4. **Decisión.** Comparar el micro-F1 y el recall a 10 FP/foto contra el baseline. Verificar que las mejoras se sostengan al separar fotos fijas y videos. Con una sola semilla por configuración, las diferencias pequeñas son preliminares. Reservar T02 para el informe final.

## 7. Antes de lanzar

- Verificar las doce recetas de [experiments.yaml](../config/center_detection/experiments.yaml) con `python -m scripts.pipelines.center_detection.run --list`. Usar las 700 variantes V4 oscuras de Train ordenadas por rondas.
- El split Test del [manifiesto de originales](reproduccion.md#anotaciones-privadas) conserva exactamente las etiquetas de las 53 revisadas. Las otras 114 tienen 7.541 centros pendientes de revisión. El total mixto suma 9.453, frente a 7.225 en la comparación histórica. Antes de comparar modelos sobre este conjunto, volver a evaluar todos los finalistas con la misma versión congelada.
- Actualmente se filtran por máscara solo los originales. El [entrenador](../src/models/center_detection/training.py) selecciona por recorte y el lanzador evalúa automáticamente todas las fotos de Test, incluso las pendientes. Unificar la grilla de los pares, implementar la selección por foto y separar el test final. Preparar un directorio nuevo para no heredar recortes de otra versión de Train.
- Verificar si se usó el mapa de calor entrenado con Val y Test al revisar Train, posibilidad documentada en la [guía de etiquetado](etiquetado.md). Si se usó, declararlo como asistencia al etiquetado y reservar una torre nueva para una futura medición independiente. Inicializar desde ImageNet y excluir de la comparación los checkpoints entrenados con T02 o T05.

### Trazabilidad de las mediciones

Los resultados históricos de 65 + 65, 100 + 100, 131 + 302 y `compu_1` se recuperaron de los reportes guardados de la conversación «Entrenar baseline center-voting». Para la corrida de 3.000 también verifiqué el archivo de métricas, el log y el commit del paquete exportado. Para la suite del 4 de diciembre usé los totales y los conteos por foto. Los archivos de análisis de esta etapa se conservaron fuera del repositorio.

Identificadores SHA-256 de los pesos usados en la nueva inferencia de T05.

| Modelo del CSV | SHA-256 de best.pt |
|---|---|
| 419_historico | `f3832acadbc1e000e6f54347369f114078c44fe4f94605c507822c0137923894` |
| 65+65 | `d91ff7996027470edbe8aba8958cb111a77e6c52f8f5362d5a8b0af35ab18080` |
| 159+3000 y 159+3000_mitad | `7d03d81ff9ec441d670d32ed365d1ef34bce20446122173ec35358c3acf4dadd` |

El CSV contiene totales, fotos fijas y fotogramas para la escala nativa. La prueba de media resolución solo incluye las fotos fijas. La columna `ignoradas` cuenta predicciones sin pareja que caen en zonas dudosas. Los FP ya las excluyen. Los resultados son de inferencia sobre checkpoints existentes. El diseño de la sección 5 queda propuesto para entrenar.

<details>
<summary>Rutas locales de los experimentos históricos</summary>

- Suite histórica · `artifacts/center_detection/center_suite_20261204/verificacion_fotos/metricas.json`
- Piloto de negativos difíciles · `artifacts/center_detection/investigacion_f1_20261204/piloto_negativos_dificiles.json`
- Fusión multivista · `artifacts/center_detection/investigacion_f1_20261204/multivista.json`
- Lote V4 actual · `artifacts/desgaste_v4/variants.jsonl`
- Conteos por foto · `artifacts/center_detection/center_suite_20261204/verificacion_fotos/por_foto.json`

</details>
