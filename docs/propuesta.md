# Propuesta del grupo — Inspección visual de torres de telecomunicaciones

> **Propuesta inicial del equipo.** Para conocer el método implementado y los resultados finales, consultá el [informe](../report/main.pdf) y la [guía de reproducción](reproduccion.md).

## Resumen

Proponemos un sistema de visión artificial para inspeccionar torres de telecomunicaciones a partir de imágenes y video capturados con dron. El sistema combina dos etapas complementarias:

1. **Reconstrucción 3D** de la torre mediante *Structure-from-Motion* (SfM), que ubica cada vista de la cámara en el espacio y produce una nube de puntos dispersa de la estructura.
2. **Detección de despinturas** (pérdida o deterioro visible del recubrimiento superficial, clase `coating_loss`) sobre las fotografías, con un detector de objetos de una sola clase.

La idea central es que ambas etapas compartan los mismos identificadores de imagen, de modo que cada detección 2D pueda enlazarse con la vista reconstruida y, a futuro, localizarse sobre el modelo 3D de la torre. Así pasamos de "hay una despintura en esta foto" a "hay una despintura en esta región de *esta* torre".

## Motivación y objetivo

La inspección manual de torres es costosa, lenta y riesgosa. Con un dron se pueden capturar cientos de imágenes por torre (fotografías, recortes y fotogramas de video), pero revisarlas a mano para encontrar deterioro del recubrimiento no escala.

El objetivo del trabajo es **localizar deterioro visible del recubrimiento** de forma reproducible y, además, **situar esas detecciones respecto de la geometría de la torre** reconstruida desde las mismas capturas. La etiqueta describe *evidencia visual* de deterioro; no determina el material expuesto, la causa ni la gravedad estructural.

## Datos

Center Voting usa un manifiesto con 608 imágenes de cuatro torres. T01 y T04 se usan para entrenamiento, T05 para validación y T02 para evaluación y reconstrucción. T03 (monoposte) y T06 quedan fuera de los experimentos.

## Etapa 1 — Reconstrucción 3D (SfM)

La reconstrucción se realiza íntegramente en Python/CPU (con `pycolmap`), sin requerir GPU NVIDIA, y produce la **nube dispersa de puntos más las poses de cámara**. El flujo previsto es:

1. **Preparación de vistas.** El dron sube por la torre tomando panorámicas 360° equirectangulares a distintas alturas. Como COLMAP asume cámara perspectiva (pinhole), cada panorámica equirectangular se convierte en **varias vistas perspectivas virtuales** con intrínsecos conocidos y fijos. El GPS del EXIF de cada panorama se usa como *prior* de posición.
2. **Structure-from-Motion incremental:** extracción de *features* (SIFT reforzado para la estructura reticulada y repetitiva de la torre) → *matching* → mapeo incremental.
3. **Exportación** de la nube dispersa a `.ply` y un resumen de la reconstrucción.

**Decisiones de diseño** (frente a una primera reconstrucción rala y fragmentada):

- **Muestreo denso:** usar todas las panorámicas, no una de cada N, porque los saltos de punto de vista entre alturas son grandes.
- **Matching espacial por GPS** (o exhaustivo con pocas panorámicas) en lugar de secuencial, ya que al partir cada panorama en N vistas el orden de nombres deja de reflejar el recorrido y el solape cae.
- **Sin MVS/paso denso:** la reconstrucción densa requiere CUDA; el entregable es la nube dispersa con poses.

## Etapa 2 — Detección de centros con Center Voting

Cada punto de `coating_loss` marca evidencia visible de pérdida de recubrimiento sobre la estructura. El modelo trabaja en recortes de la foto a resolución original. Sus celdas predicen confianza y desplazamientos hacia centros cercanos. Los votos vuelven a las coordenadas de la foto y se fusionan por distancia.

La evaluación 2D empareja puntos por distancia con los centros anotados. T05 y T01 se usan para elegir umbrales y T02 se reserva para la evaluación final de la receta de referencia.

## Integración: enlazar detecciones con la torre 3D

El punto de unión entre ambas etapas es el **identificador de imagen**. Para la reconstrucción se seleccionan vistas originales relacionadas y se conservan los mismos identificadores que usa el detector. De este modo, cada centro detectado en 2D queda asociado a una vista con pose conocida dentro de la reconstrucción, habilitando a futuro proyectar las detecciones sobre el modelo 3D y ubicar el deterioro sobre la estructura de la torre.

## Alcance y estado

- **Implementado:** manifiesto y visor de centros, preparación de recortes, entrenamiento e inferencia de Center Voting.
- **En desarrollo:** la reconstrucción 3D de T02 (etapa SfM sobre panorámicas) y el entrenamiento/inferencia del detector.
- **Trabajo futuro:** proyección de las detecciones sobre el modelo 3D para localizar el deterioro en la torre.

## Limitaciones

- La concentración de datos (T04 aporta 361 de las 419 imágenes reales de entrenamiento de la receta de referencia) y las diferencias de procedencia (fotos, recortes, fotogramas) deben acompañar la interpretación de los resultados.
- La reconstrucción entrega nube dispersa y poses, no un modelo denso.
- La etiqueta describe evidencia visual, no condición estructural; una negativa confirmada vale por una vista, no certifica que toda la torre esté sana.
