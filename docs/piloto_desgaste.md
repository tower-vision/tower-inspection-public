# Pérdida de recubrimiento · comparación controlada de Center Voting

> Informe histórico. Los bancos sintéticos V4 fueron retirados al publicar V5. Los comandos de este informe requieren restaurar las fuentes y los bancos históricos en un entorno aparte. Para el banco vigente consultá [etiquetado.md](etiquetado.md).

## Qué quedó medido

El manifiesto activo es `data/annotations/center_detection/originals/metadata_center.jsonl`, junto con `metadata_center_review.json`. Para evitar que las revisiones en curso cambien el experimento, se toman las 200 fuentes únicas de las primeras 300 filas de `data/annotations/center_detection/synthetic/metadata_center.jsonl` y se exige el mismo hash de cada anotación revisada. Son 58 T01 y 142 T04 con semilla 427, más 29 y 71 con 428. La revisión adicional de T04 queda fuera de esta cohorte. Los JPEG oscuros están en `data/synthetic/desgaste_v4_700`. El manifiesto anterior está en `artifacts/desgaste_v4_700_1a15` sin los JPEG. Los 300 regenerados coinciden con los SHA-256 archivados. Los bancos y etiquetas originales se mantienen intactos.

| Banco | Variantes | Marcas | Centros agregados | Recortes con agregado / seleccionados | Mediana de centros nuevos por foto | Mediana del vecino nuevo más próximo |
|---|---:|---:|---:|---:|---:|---:|
| previous | 300 | 2128 | 2198 | 1499/3134 (47,83 %) | 7 | 110,3 px |
| dark | 300 | 2674 | 2763 | 1578/3172 (49,75 %) | 8,5 | 87,7 px |
| calibrated | 300 | 2674 | 2763 | 1578/3172 (49,75 %) | 8,5 | 87,7 px |
| connected | 300 | 2674 | 2677 | 1577/3170 (49,75 %) | 8 | 95,1 px |
| dark en los índices 1, 26, …, 276 | 12 | 89 | 90 | 48/105 (45,71 %) | | |
| thin12 en esos índices | 12 | 47 | 48 | 32/102 (31,37 %) | 3 | 153,8 px |

Se usa la grilla de 1024 con paso 768 y el cupo exacto de negativos del preparador. Todos los positivos entran, incluidos los que solo contienen centros manuales. Train real usa máscara, las variantes usan la grilla completa. Los solapamientos cuentan por ventana. Los 200 originales aportan 3924 centros, 1106 recortes positivos y 1640 totales. Con muestreo ponderado con reemplazo, 25 % sintético equivale en expectativa a 11,96 % y 12,44 % de ventanas con daño nuevo en previous y dark, antes de aumentos. La mediana y el p90 de agregados por ventana activa son 2/6 y 2/7, frente a 4/17 reales. 

La fracción de imagen cubierta por la máscara se usa como indicador indirecto de escala, sensible al encuadre. Por debajo o en la mediana (27,16 %) hay 25,5 centros reales por foto en mediana, por encima hay 8,5. En previous se agregan 7 y 7, en dark 8 y 9. El generador no reproduce esa dependencia. Los centros reales tienen 35 px de distancia mediana al vecino más próximo. Hubo 391 pares reales a 17 px o menos, con 285 supresiones simulando votos exactos de igual confianza en orden del manifiesto. Ningún par que involucre un centro agregado quedó dentro de ese radio. La simulación es orientativa, los votos reales se desplazan y se ordenan por puntuación.

## Acabado y limitaciones

Se estima Δ como luminancia mediana de pintura en un anillo de 10 a 18 px menos la mediana del centro de 3×3. Positivo indica oscurecimiento. Se exige al menos 30 % de anillo rojo o blanco según los filtros de V4. Se mide borde por p90 del módulo del gradiente y textura por desviación del residuo gaussiano en 9×9. Largo y proporción proceden del rectángulo mínimo del componente de contraste del mismo signo que el centro, con umbral máximo entre 10 y 45 % del contraste absoluto. Se excluyen los componentes cortados por el parche de 49×49. Son aproximaciones sesgadas hacia daños compactos. Los centros manuales no aportan segmentaciones.

| Muestra | Centros con anillo | Δ p10 / mediana / p90 | Borde mediano | Textura mediana | Componentes | Largo mediano px | Proporción |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 2598/3924 | −60 / −5 / 43 | 14,19 | 3,90 | 784 | 11,26 | 2,40 |
| previous | 2193/2198 | −58 / −18 / 22 | 16,38 | 4,75 | 1292 | 11,00 | 2,00 |
| dark | 2751/2763 | 20 / 45 / 105 | 23,58 | 7,11 | 1876 | 13,02 | 2,10 |
| calibrated | 2752/2763 | −57 / −13 / 23 | 14,77 | 4,22 | 1607 | 11,00 | 2,13 |

En rojo con luminancia inferior a 145, las medianas Train/dark/calibrated son −48/+32/−42 en T01 y −5/+38/−11 en T04. En blanco iluminado son +35/+115/+30 y +27/+96/+24. El 98,2 % de centros medibles de dark es más oscuro, frente a 34,1 % real y 27,9 % calibrado. El piloto toma los cuantiles 10, 25, 50, 75 y 90 por torre, pintura y luz con al menos 20 ejemplos. Usa la banda alta si falta la baja. La amplitud objetivo se limita a 13–95 para evitar propuestas imperceptibles o extremas. Se conserva el soporte de las capas antes de comprimir y se verifica la reconstrucción por hash. La geometría **visible** puede cambiar por el contraste. Persisten menos extremos de textura y un sesgo a aclarar T04. El ajuste y su comprobación usan Train, por lo que acercar estas distribuciones no demuestra generalización.

- **Bulones y uniones.** Dark tiene 194 marcas de collar y 118 de junta. El contorno circular alrededor de fijaciones y el seguimiento de uniones pueden convertirse en atajos. El ejemplo 2 muestra una marca entre junta y bulón. Conviene categorizar los FP sobre esas piezas antes de aumentar su peso.
- **Cables y sombras.** La continuidad de pintura reduce cruces, pero un cable o una sombra sobre una cara del mismo color no tiene máscara semántica propia. La banda de luz aproxima sombras. No se atribuyen FP a estos objetos sin inspección humana.
- **Aristas y dudas.** Hay 474 marcas de arista en dark. El filtro de color y la máscara son necesarios pero no garantizan que una chapa clara sea el perfil correcto. El control de la foto 3 muestra una marca de contraste bajo cerca de una duda. Se respetan los rectángulos, puntos ignorados y centros reales. Las rondas de cinco formas sin repetición y el cupo de fijaciones también son patrones artificiales.
- **Etiquetas.** V4 podía partir un trazo por extensión de 62 px con dos centros a 21 px o más. El brazo connected usa el mismo JPEG oscuro. De 89 dobles, 86 pasan a uno. Con caída de al menos 10, cierre elíptico de 7 px y dos componentes separados de al menos 13 píxeles de señal cada uno se mantienen dos. En los otros casos se conserva el punto previo de mayor contraste medio 5×5. Es una heurística para las dobles existentes, no detecta divisiones faltantes. En calibrated se retienen todas las etiquetas de dark para aislar acabado.
- **Control.** Coordenadas, dimensiones, inventario, versión, torres, SHA, centros originales, regiones y soporte de cada centro agregado se verificaron en los JPEG. Para los nuevos renders se exige diferencia absoluta de luminancia de al menos 5 en el centro y en seis o más píxeles de 5×5. Es un piso de señal, no una garantía de identificación humana. La galería está en `artifacts/wear_trial/examples.png`. Los archivos por brazo de esa carpeta incluyen cuantiles por estrato.

## Protocolo de detección

El selector de `src/models/center_detection/training.py` llama a `_evaluate_samples` sobre los recortes de Val sin cropper. Acumula TP, FP y FN tras fusionar dentro de cada ventana. Puede contar el mismo daño varias veces. Maximiza (F1, −pérdida de Val). Para el resultado por foto se reproyectan **todos** los votos, se suprimen vecinos a 17 px globalmente y se hace matching uno a uno a 20 px. Predicciones sin pareja en rectángulos dudosos no suman FP. Los puntos ignore afectan el entrenamiento y el evaluador del repo sólo excluye rectángulos. La curva de T05 reutiliza votos fusionados desde 0,50 porque la supresión greedy estable nunca elimina un voto más fuerte por uno más débil.

Se ejecutó en CPU el checkpoint local `artifacts/center_detection/resnet18_t01_t04_reviewed_edited/best.pt` (SHA-256 d91ff7996027470edbe8aba8958cb111a77e6c52f8f5362d5a8b0af35ab18080). Referencia exploratoria, sin atribuirlo a ningún brazo ni al checkpoint de Hugging Face.

| T05 a 0,75 | TP / FP / FN | Precisión | Recall | F1@20 | FP/foto |
|---|---:|---:|---:|---:|---:|
| 22 imágenes | 12 / 53 / 218 | 18,46 % | 5,22 % | 8,14 % | 2,41 |
| 6 fijas | 0 / 1 / 85 | 0 % | 0 % | 0 % | 0,17 |
| 16 fotogramas | 12 / 52 / 133 | 18,75 % | 8,28 % | 11,48 % | 3,25 |
| Video 0617 (4) | 5 / 17 / 30 | 22,73 % | 14,29 % | 17,54 % | 4,25 |
| Video 0618 (1) | 3 / 2 / 22 | 60 % | 12 % | 20 % | 2 |
| Video 0619 (5) | 4 / 7 / 79 | 36,36 % | 4,82 % | 8,51 % | 1,40 |
| Video 0621 (6) | 0 / 26 / 2 | 0 % | 0 % | 0 % | 4,33 |

El F1 medio con igual peso para las diez capturas es 4,61 % (F1 cero si no hay positivos ni predicciones). Un único video aporta 26 de los 53 FP. A 0,74 y 0,76 el mismo checkpoint da recall 5,65 % y 4,78 % con 2,77 y 2,14 FP/foto. Son puntos de la misma curva. Falta comparar modelos a igual carga de FP. No se eligió otro umbral.

No había CUDA ni MPS disponibles ni best.pt identificados de ambos V4 actuales. No se ejecutaron los entrenamientos de 80 épocas ni se abrió T02 para inferencia. Los números históricos combinan cambios de datos y de receta. No se puede derivar el F1 pendiente restando los F1 de Test y revisadas.

## Reproducción desde la raíz

Requiere las fotos y máscaras locales, los JPEG oscuros vigentes y el entorno del proyecto. Usar Python sin -O. Para reconstruir en otras carpetas ejecutar el bloque siguiente. Para usar los resultados ya generados omitirlo y dejar sin definir ambas variables.

```sh
export WEAR_TRIAL_DIR=data/synthetic/wear_replica
export WEAR_REPORT_DIR=artifacts/wear_replica
.venv/bin/python -m scripts.labeling.wear_trial
.venv/bin/python -m scripts.labeling.wear_audit real previous dark
.venv/bin/python -m scripts.labeling.wear_pilot calibrated
.venv/bin/python -m scripts.labeling.wear_labels
.venv/bin/python -m scripts.labeling.wear_pilot thin --sample
.venv/bin/python -m scripts.labeling.wear_audit calibrated connected thin12
.venv/bin/python -m scripts.labeling.wear_examples
```

Controles y referencia reproducibles. Cada salida debe ser nueva.

```sh
.venv/bin/python -m scripts.pipelines.center_detection.wear_compare --check --out runs/check_v4 --banks previous dark calibrated connected
.venv/bin/python -m scripts.pipelines.center_detection.wear_smoke
.venv/bin/python -m scripts.pipelines.center_detection.wear_score artifacts/center_detection/resnet18_t01_t04_reviewed_edited/best.pt runs/ref_t05.json
```

La prueba corta exporta recortes de una foto por torre de Train, dos variantes y una foto de Val por brazo. Verifica la masa sintética del sampler, tamaño de época, aumento, tensores y coincidencia de ventanas y etiquetas dark/calibrated. Los conteos completos de arriba se planificaron sin escribir todos los recortes. Para el entrenamiento se usa el preparador real en una carpeta temporal por brazo y la semilla de ventanas negativas sintéticas depende del nombre de variante para evitar que cambie al cambiar de directorio.

Primera prueba en una máquina con CUDA, pesos ImageNet de torchvision y espacio para los recortes. Se usa la receta resnet18_sinteticas_300_p25 de experiments.yaml, layer4, semilla 42, Affine y RandomBrightnessContrast, 1640 muestras por época, 80 épocas máximas y paciencia 20. El pipeline general run.py ejecuta Test automáticamente. El comando dedicado reutiliza run_experiment sin ese paso.

```sh
.venv/bin/python -m scripts.pipelines.center_detection.wear_compare --device 0 --banks previous dark
for b in previous dark; do
  .venv/bin/python -m scripts.pipelines.center_detection.wear_score runs/wear_trial/$b/models/resnet18_sinteticas_300_p25/best.pt runs/wear_trial/$b.json --device 0
done
.venv/bin/python -m scripts.pipelines.center_detection.wear_compare --compare runs/wear_trial/previous.json runs/wear_trial/dark.json
```

Después, aislar cada factor frente a dark. El modo thin completo conserva una mitad redondeada hacia arriba de las capas por foto, con el mismo acabado. Al reducir densidad puede cambiar el conjunto de ventanas positivas. El tratamiento incluye ese efecto.

```sh
.venv/bin/python -m scripts.labeling.wear_pilot thin
.venv/bin/python -m scripts.labeling.wear_audit thin
.venv/bin/python -m scripts.pipelines.center_detection.wear_compare --device 0 --banks calibrated connected thin
for b in calibrated connected thin; do
  .venv/bin/python -m scripts.pipelines.center_detection.wear_score runs/wear_trial/$b/models/resnet18_sinteticas_300_p25/best.pt runs/wear_trial/$b.json --device 0
done
.venv/bin/python -m scripts.pipelines.center_detection.wear_compare --compare runs/wear_trial/dark.json runs/wear_trial/calibrated.json runs/wear_trial/connected.json runs/wear_trial/thin.json
```

El primer JSON fija el presupuesto de FP/foto a 0,75. Para los demás se informa el punto más cercano entre 0,50 y 1,00 por centésimas, con desempate por umbral mayor. Verificar la diferencia efectiva de FP/foto antes de comparar recall. Esta curva es diagnóstica. Para seleccionar, priorizar F1@20 a 0,75 sin aumentar FP/foto frente a la referencia, comprobar recall a carga similar y revisar si la tendencia se sostiene por captura. No considerar independientes los fotogramas. Si no hay ganador claro, repetir con más semillas antes de abrir Test.

Sólo tras fijar la receta en T05, apuntar CHECKPOINT_ELEGIDO al best.pt elegido. El informe final separa reference.reviewed (53 manuales) y reference.pending (114 provisionales), además del total. El umbral queda fijo en 0,75.

```sh
.venv/bin/python -m scripts.pipelines.center_detection.wear_score "${CHECKPOINT_ELEGIDO:?Falta la receta elegida en T05}" runs/wear_trial/final_T02.json --device 0 --final
```
