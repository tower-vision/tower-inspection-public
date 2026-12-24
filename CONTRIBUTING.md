# Colaborar en Tower Vision

Para informar un problema, indicá qué paso estabas probando, el resultado esperado y qué ocurrió. Si es un error de la [demo](README.md#demo-local), incluí el navegador, el sistema operativo y el número de foto. Con una captura de la demo alcanza. Evitá adjuntar originales del vuelo, coordenadas, tokens o datos de acceso.

## Probar un cambio

Las instrucciones de desarrollo están dirigidas al equipo y a quienes tengan autorización para modificar el proyecto. Para evaluar la demo, seguí la [guía de inicio](README.md#demo-local). Consultá los [derechos de uso](LICENSE) antes de preparar cambios.

Desde la raíz de un clon limpio, con Python 3.12, podés ejecutar las comprobaciones sin GPU ni acceso a Hugging Face.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r tests/requirements.txt
ruff check --select F src scripts config expo tests
python -m unittest discover -s tests -v
```

[GitHub Actions](.github/workflows/checks.yml) también verifica la sintaxis del JavaScript con Node.js. Para entrenar los modelos, seguí la [guía técnica](docs/reproduccion.md#entorno-y-acceso).

## Preparar un pull request

- **Demo.** Abrí `expo/index.html` y probá ambos recorridos. En la vista de inferencia, elegí una foto y comprobá que aparezcan los votos y las vistas 3D. Para actualizar resultados, usá los [exportadores](docs/reproduccion.md#regenerar-la-demo) y revisá los cambios antes de incluirlos.
- **Evaluación.** Indicá las torres, el estado de las anotaciones, la versión de los pesos y los umbrales. Conservá T02 como prueba final. Si cambia una métrica, explicá con qué referencia la comparaste.
- **Datos.** Mantené los originales, las máscaras, las anotaciones, los pesos y las reconstrucciones fuera de Git. Las correcciones al dataset se comparten en el [repositorio privado de datos](docs/reproduccion.md#anotaciones-privadas).

Incluí en la descripción qué cambió y cómo lo verificaste. Para cambios visuales, agregá una captura de la vista afectada.
