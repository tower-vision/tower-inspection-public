"""Sirve el visor local y las poses de las reconstrucciones de COLMAP.

Desde la raíz del proyecto, iniciar con::

    .venv/bin/python scripts/viewer/server.py

Luego abrir http://127.0.0.1:8768 en el navegador. Por defecto, las
reconstrucciones se buscan en artifacts/reconstruction. Se puede cambiar
la carpeta con --root /ruta/a/reconstrucciones y el puerto con --port 8769.
Para detener el servidor, presionar Ctrl+C.
"""

import argparse
import json
import math
import shutil
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = ROOT / "viewer"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/formats.js": ("formats.js", "text/javascript; charset=utf-8"),
    "/renderer.js": ("renderer.js", "text/javascript; charset=utf-8"),
}


def resolve_ply(root: Path, name: str) -> Path:
    """Resuelve un PLY existente, restringido a la carpeta de reconstrucciones."""
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() != ".ply":
        raise ValueError("La ruta debe ser un .ply de la carpeta de reconstrucciones.")
    if not path.is_file():
        raise FileNotFoundError("No se encontró el archivo PLY.")
    return path


def camera_positions(ply_path: Path) -> dict:
    """Lee los centros ópticos registrados del submodelo asociado al PLY."""
    parent = ply_path.parent
    portable_path = parent / "cameras.json"
    if portable_path.is_file():
        data = json.loads(portable_path.read_text(encoding="utf-8"))
        positions = data.get("positions") if isinstance(data, dict) else None
        if not isinstance(positions, list) or not positions:
            raise ValueError("cameras.json no contiene posiciones de cámaras.")
        vectors = positions + [data.get("up", [0, 1, 0])]
        if not all(
            isinstance(vector, list) and len(vector) == 3
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in vector)
            for vector in vectors
        ):
            raise ValueError("cameras.json contiene coordenadas inválidas.")
        return {"positions": positions, "up": vectors[-1], "source": "cameras.json"}

    import pycolmap

    from src.reconstruction.sfm import camera_metadata

    summary_path = parent / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        model_id = summary.get("reconstruction", {}).get("main_model_id")
        if model_id is None:
            raise ValueError("El resumen no identifica un modelo principal.")
        model_path = parent / "sparse" / str(int(model_id))
    elif (parent / "images.bin").is_file() or (parent / "images.txt").is_file():
        model_path = parent
    else:
        raise ValueError(
            "Este PLY no tiene poses asociadas. Cargá images.bin, images.txt "
            "o un JSON con las posiciones de las cámaras."
        )
    model = pycolmap.Reconstruction(model_path)
    return {
        **camera_metadata(model),
        "source": model_path.relative_to(parent).as_posix(),
    }


def make_handler(root: Path) -> type[BaseHTTPRequestHandler]:
    """Crea un servidor de archivos y metadatos de solo lectura."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            """Evita un mensaje por cada recurso solicitado."""

        def send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            """Envía una respuesta pequeña con tipo y tamaño explícitos."""
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, data: object, status: int = 200) -> None:
            """Serializa los metadatos sin permitir valores numéricos inválidos."""
            body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            self.send_bytes(body, "application/json; charset=utf-8", status)

        def do_GET(self) -> None:
            """Sirve la interfaz, la lista de PLY y sus cámaras asociadas."""
            url = urlsplit(self.path)
            try:
                if url.path in ASSETS:
                    name, content_type = ASSETS[url.path]
                    self.send_bytes((STATIC_DIR / name).read_bytes(), content_type)
                elif url.path == "/api/reconstructions":
                    entries = [
                        {
                            "id": path.relative_to(root).as_posix(),
                            "name": path.parent.name,
                            "bytes": path.stat().st_size,
                        }
                        for path in sorted(root.rglob("*.ply"))
                        if path.is_file() and path.resolve().is_relative_to(root)
                    ]
                    self.send_json(entries)
                elif url.path in {"/api/ply", "/api/cameras"}:
                    name = parse_qs(url.query).get("file", [""])[0]
                    path = resolve_ply(root, name)
                    if url.path == "/api/cameras":
                        self.send_json(camera_positions(path))
                    else:
                        with path.open("rb") as stream:
                            self.send_response(200)
                            self.send_header("Content-Type", "application/octet-stream")
                            self.send_header("Content-Length", str(path.stat().st_size))
                            self.end_headers()
                            shutil.copyfileobj(stream, self.wfile)
                else:
                    self.send_json({"error": "Recurso no encontrado."}, 404)
            except (BrokenPipeError, ConnectionResetError):
                return
            except (ValueError, OSError, RuntimeError) as exc:
                self.send_json({"error": str(exc)}, 400)

    return Handler


def main() -> None:
    """Inicia el visor en localhost sin dependencias web adicionales."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument(
        "--root", type=Path, default=ROOT / "artifacts" / "reconstruction"
    )
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f"No existe la carpeta de reconstrucciones: {root}")
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(root)) as server:
        print(f"Visor 3D: http://127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(ROOT))
    main()
