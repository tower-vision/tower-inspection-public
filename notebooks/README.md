# Del vuelo al mapa 3D

[Inicio](../README.md) · [Guía técnica](../docs/reproduccion.md) · [Informe](../report/main.pdf)

Para reproducir los experimentos de detección y fusión, descargá las [anotaciones privadas](../docs/reproduccion.md#anotaciones-privadas).

Los notebooks conservan las salidas de los experimentos. Para recorrer una foto sin descargar datos, abrí la [demo local](../README.md#demo-local). Las figuras interactivas de Plotly se exploran desde un kernel de Jupyter.

| Notebook | Pregunta | Para volver a ejecutarlo |
|---|---|---|
| [01 · Datos](01_datos.ipynb) | ¿Qué imágenes aporta cada vuelo? | Fotos originales |
| [02 · Segmentación](02_segmentacion.ipynb) | ¿Qué modelo separa mejor la estructura del fondo? | Fotos y pesos de búsqueda y reentrenamiento de YOLO |
| [03 · Recortes](03_recortes.ipynb) | ¿Cómo preservar detalles de pocos píxeles? | Fotos, máscaras y anotaciones |
| [04 · Center Voting](04_center_voting.ipynb) | ¿Dónde predice la red el centro de cada daño? | Fotos, anotaciones y pesos de detección |
| [05 · Reconstrucción](05_reconstruccion.ipynb) | ¿Dónde estaba cada cámara respecto de la torre? | Fotos de T02, poses de COLMAP y nube de puntos |
| [06 · Fusión](06_fusion.ipynb) | ¿Qué observaciones corresponden al mismo lugar? | Reconstrucción de T02, fotos, centros y detector final |

Para ver la fusión directamente, prepará [T02 y el detector](../docs/reproduccion.md#reconstrucción-y-fusión-de-t02) y empezá por **05**. La [comparación visual de segmentación](../report/figures/05_segmentacion_ejemplos.jpg) y el [mapa de daños](../report/figures/13_mapa_danos.jpg) también están disponibles como imágenes.
