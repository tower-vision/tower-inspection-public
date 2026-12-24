[![Tower Vision · Mapeo 3D de pérdida de pintura en torres de telecomunicaciones. La nube de puntos de T02 está rodeada por las posiciones del dron.](docs/assets/portada.png)](report/main.pdf)

<p align="center">
  <a href="README.en.md">English</a> ·
  <a href="report/main.pdf"><strong>Informe&nbsp;en&nbsp;PDF</strong></a> ·
  <a href="expo/Poster%20TPF%20Vision%20Artificial%20A1.pdf">Póster&nbsp;A1</a> ·
  <a href="#demo-local">Probar&nbsp;la&nbsp;demo</a> ·
  <a href="notebooks/">Notebooks</a> ·
  <a href="docs/reproduccion.md">Guía&nbsp;técnica</a>
</p>

Un dron fotografía una torre de telecomunicaciones desde cientos de ángulos. Si la pintura que falta en una barra aparece en cinco fotos, ¿cómo evitamos contar cinco veces el mismo daño?

**Tower Vision** combina detección de puntos y reconstrucción 3D para reunir esas observaciones en un mapa. En la torre de prueba, el informe documenta **798 ubicaciones** que aparecían en al menos dos fotos. El mapa ayuda a decidir dónde revisar primero. Cada ubicación requiere verificación humana.

## De la foto al mapa

[![De la imagen del dron a la segmentación, los recortes, los centros, la reconstrucción y la fusión 3D](docs/assets/pipeline.png)](expo/Poster%20TPF%20Vision%20Artificial%20A1.pdf)

- **[Localización 2D](notebooks/04_center_voting.ipynb).** Entrenamos [YOLO26M](notebooks/02_segmentacion.ipynb) con máscaras de SAM 3 revisadas a mano. Sobre [recortes](notebooks/03_recortes.ipynb) de 1024 × 1024 píxeles, una ResNet-18 con FPN predice centros de deterioro mediante *Center Voting*.
- **[Reconstrucción 3D](notebooks/05_reconstruccion.ipynb).** COLMAP estima la posición de las cámaras y reconstruye la torre a partir de las fotos del vuelo. Al retirar el entorno quedan 946.972 puntos.
- **[Fusión multivista](notebooks/06_fusion.ipynb).** Para cada detección trazamos un rayo desde la cámara hasta la nube de puntos. Agrupamos los impactos cercanos y contamos cuántas fotos distintas respaldan cada ubicación.

<details>
<summary>Ver cómo el detector agrupa los votos en un recorte real</summary>

![Recorte de entrada, mapa de calor, votos por celda y centros resultantes en la torre](docs/assets/center-voting.jpg)

Cada celda de la red indica dónde ubicaría el centro de una posible pérdida de pintura. Cuando varias celdas señalan casi el mismo lugar, el detector combina sus votos.

</details>

## Resultados en una torre nueva

Separamos las [608 fotos de detección](notebooks/01_datos.ipynb) por torre para evitar que dos vistas casi idénticas quedaran en entrenamiento y prueba. Reservamos T02 para la evaluación final. La reconstrucción también incorpora tomas panorámicas.

| Etapa | Resultado en T02 |
|---|---|
| Segmentación | IoU medio de 0,71 y mAP50–95 de 0,648 |
| Detección en 167 fotos | 22,7 % de precisión, 27,6 % de *recall* y 24,9 % de F1 |
| Reconstrucción | 443 de 443 fotos registradas y 1,15 px de error medio de reproyección |
| Fusión | 14.254 detecciones → 10.087 impactos sobre la torre → 2.475 grupos → **798 con dos o más vistas** |

**¿Qué cambia al exigir una segunda vista?** En la comparación 3D del [informe](report/main.pdf), la precisión subió del 28 % al 44 %, pero el *recall* bajó del 39 % al 19 %. Algunos bulones confundían al detector desde varios ángulos y algunas pérdidas de pintura solo se distinguían en una foto.

La referencia 3D se construyó con anotaciones de imágenes. Solo 53 de las 167 fotos de prueba tenían revisión manual. No hubo verificación en campo.

## Demo local

1. [Descargá el proyecto en ZIP](https://github.com/tower-vision/tower-inspection-public/archive/refs/heads/main.zip) y descomprimilo.
2. Abrí **`expo/index.html`** en un navegador de escritorio con WebGL.
3. Elegí **Empezar el recorrido** para seguir una detección hasta el mapa 3D. En **Realizar inferencia** podés elegir entre diez fotos y examinar los mapas de calor y los votos de la red.

La demo funciona sin conexión. Las predicciones ya están calculadas, así que podés explorar los resultados sin instalar Python ni descargar los pesos o el dataset privado.

<details>
<summary>Ejecutar desde la terminal con Git y Python 3</summary>

```sh
git clone --depth 1 https://github.com/tower-vision/tower-inspection-public.git
cd tower-inspection-public
python3 -m http.server 8179 --bind 127.0.0.1 --directory expo
```

Abrí <http://127.0.0.1:8179/>. Para detener el servidor, presioná `Ctrl+C`.

</details>

La demo usa el [detector final](scripts/expo/detector.py). Al repetir la inferencia en Apple Silicon obtuvimos **800 ubicaciones** con dos o más vistas, frente a las **798** del [informe](report/main.pdf). El póster conserva las 494 de la exposición original. Para trabajar con los modelos, consultá la [guía de instalación, datos y experimentos](docs/reproduccion.md).

Las fotos originales, las máscaras revisadas y los manifiestos de anotación se distribuyen mediante un [dataset privado](docs/reproduccion.md#anotaciones-privadas). La demo conserva ejemplos visuales y resultados del modelo.

## Equipo

[Agustín Patruno Carranza](https://github.com/agustinpatruno) · [Catalina Hirsch](https://github.com/catahirsch) · [Mathias Kneipp](https://github.com/mathikneipp)

Proyecto final de **Visión Artificial (I308)** · Escuela de Ingeniería · Universidad de San Andrés · 2026

[Cómo citar este proyecto](CITATION.cff) · [Contribuir y ejecutar las pruebas](CONTRIBUTING.md)

## Derechos de uso

© 2026 Agustín Patruno Carranza, Catalina Hirsch y Mathias Kneipp. Todos los derechos reservados.

Podés consultar el código y la documentación, descargar o clonar el repositorio y ejecutar la demo localmente para evaluación personal. Para modificar, redistribuir o usar comercialmente el trabajo del equipo, necesitás autorización previa por escrito. Los materiales de terceros conservan sus propias condiciones. Consultá los [términos completos](LICENSE).
