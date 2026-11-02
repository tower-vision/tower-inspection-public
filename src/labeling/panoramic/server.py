"""Revisión local de imágenes panorámicas sin borrar originales."""
import argparse
import hashlib
import json
import mimetypes
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[3]
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff'}


class Store:
    def __init__(self, images, state, suggestions=None):
        self.images = Path(images).resolve()
        self.archive = self.images / '.panoramic_review_removed'
        self.state = Path(state).resolve()
        self.suggestions = Path(suggestions).resolve() if suggestions else None
        self.lock = threading.RLock()
        self.reviewed = json.loads(self.state.read_text(encoding='utf-8')) if self.state.exists() else {}
        if not isinstance(self.reviewed, dict):
            raise ValueError('El archivo de estado no es válido')

    def paths(self, key):
        p = PurePosixPath(key)
        if (len(p.parts) != 3 or p.parts[1] != 'panoramic' or p.parts[0] in ('.', '..')
                or not p.parts[0].startswith('T') or p.suffix.lower() not in EXTENSIONS
                or any(part in ('.', '..') for part in p.parts) or p.is_absolute()):
            raise ValueError('Ruta de imagen inválida')
        paths = [self.images / p, self.images / p.parts[0] / 'zoom' / p.name, self.archive / p]
        for path in paths:
            if not path.resolve().is_relative_to(self.images):
                raise ValueError('Ruta fuera del dataset')
        return paths

    @staticmethod
    def same(a, b):
        if a.stat().st_size != b.stat().st_size:
            return False
        def digest(path):
            h = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    h.update(chunk)
            return h.digest()
        return digest(a) == digest(b)

    def list(self):
        with self.lock:
            suggestions = {}
            if self.suggestions and self.suggestions.exists():
                data = json.loads(self.suggestions.read_text(encoding='utf-8'))
                if not isinstance(data, dict) or data.get('version') != 1 or not isinstance(data.get('suggestions'), dict):
                    raise ValueError('El archivo de propuestas no tiene un formato válido')
                suggestions = data['suggestions']
            keys = set()
            for base in (self.images, self.archive):
                if not base.exists():
                    continue
                for tower in sorted(base.iterdir()):
                    directory = tower / 'panoramic'
                    if not tower.name.startswith('T') or not directory.is_dir():
                        continue
                    for path in directory.iterdir():
                        if path.is_file() and path.suffix.lower() in EXTENSIONS:
                            key = f'{tower.name}/panoramic/{path.name}'
                            self.paths(key)
                            keys.add(key)
            rows = []
            for key in sorted(keys):
                source, zoom, archived = self.paths(key)
                suggestion = suggestions.get(key)
                outdated = False
                if isinstance(suggestion, dict) and ('source_bytes' in suggestion or 'source_mtime_ns' in suggestion):
                    current = source if source.is_file() else archived
                    try:
                        stat = current.stat()
                        outdated = (suggestion.get('source_bytes') != stat.st_size or
                                    suggestion.get('source_mtime_ns') != stat.st_mtime_ns)
                    except OSError:
                        outdated = True
                if not isinstance(suggestion, dict) or suggestion.get('decision') not in ('zoom', 'no_zoom', 'uncertain'):
                    suggestion = None
                elif outdated:
                    suggestion = None
                else:
                    suggestion = {'decision': suggestion['decision'],
                                  'reason': str(suggestion.get('reason', '')),
                                  'confidence': suggestion.get('confidence', '')}
                rows.append({'path': key, 'tower': PurePosixPath(key).parts[0],
                             'archived': archived.is_file(), 'in_panoramic': source.is_file(),
                             'zoom_exists': zoom.is_file(), 'reviewed': bool(self.reviewed.get(key)),
                             'suggestion': suggestion, 'suggestion_outdated': outdated})
            return rows

    def save_state(self):
        self.state.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=self.state.parent, delete=False) as f:
                temporary = f.name
                json.dump(self.reviewed, f, ensure_ascii=False, indent=2)
                f.write('\n')
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, self.state)
        finally:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)

    def action(self, key, action):
        with self.lock:
            source, zoom, archived = self.paths(key)
            if action == 'copy':
                if not source.is_file():
                    raise ValueError('La imagen ya no está en panoramic')
                zoom.parent.mkdir(parents=True, exist_ok=True)
                if zoom.exists():
                    if not zoom.is_file() or not self.same(source, zoom):
                        raise ValueError('Ya existe otra imagen con ese nombre en zoom; no se sobrescribió')
                else:
                    temp = None
                    try:
                        with tempfile.NamedTemporaryFile(dir=zoom.parent, delete=False) as f:
                            temp = Path(f.name)
                        shutil.copy2(source, temp)
                        # link fails if a destination appeared during the copy.
                        os.link(temp, zoom)
                    finally:
                        if temp and temp.exists():
                            temp.unlink()
                self.reviewed[key] = True
            elif action in ('archive', 'restore'):
                origin, target = (source, archived) if action == 'archive' else (archived, source)
                if not origin.is_file():
                    raise ValueError('La imagen de origen no existe')
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise ValueError('Ya existe una imagen en el destino; no se sobrescribió')
                os.link(origin, target)
                try:
                    origin.unlink()
                except OSError:
                    target.unlink()
                    raise
                self.reviewed[key] = action == 'archive'
            elif action in ('review', 'pending'):
                if not source.is_file() and not archived.is_file():
                    raise ValueError('La imagen no existe')
                self.reviewed[key] = action == 'review'
            else:
                raise ValueError('Acción desconocida')
            self.save_state()


def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        def json_response(self, status, data):
            payload = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            url = urlsplit(self.path)
            try:
                if url.path == '/':
                    data = Path(__file__).with_name('index.html').read_bytes()
                    kind = 'text/html; charset=utf-8'
                elif url.path == '/api/images':
                    return self.json_response(200, store.list())
                elif url.path == '/api/image':
                    key = parse_qs(url.query).get('path', [''])[0]
                    source, _, archived = store.paths(key)
                    path = source if source.is_file() else archived
                    if not path.is_file():
                        raise FileNotFoundError('No se encontró la imagen')
                    data = path.read_bytes()
                    kind = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
                else:
                    return self.json_response(404, {'error': 'No encontrado'})
                self.send_response(200)
                self.send_header('Content-Type', kind)
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(data)
            except (OSError, ValueError) as e:
                self.json_response(400, {'error': str(e)})

        def do_POST(self):
            try:
                # A cross-origin web page cannot send this header without a preflight,
                # and this server does not allow cross-origin requests.
                if self.headers.get('X-Labeling-Request') != '1':
                    return self.json_response(403, {'error': 'Solicitud inválida'})
                if urlsplit(self.path).path != '/api/action':
                    return self.json_response(404, {'error': 'No encontrado'})
                length = int(self.headers.get('Content-Length', '0'))
                if length <= 0 or length > 16384:
                    raise ValueError('Solicitud inválida')
                payload = json.loads(self.rfile.read(length))
                store.action(payload['path'], payload['action'])
                self.json_response(200, {'ok': True})
            except (ValueError, OSError, KeyError, TypeError) as e:
                self.json_response(400, {'error': str(e)})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, default=ROOT / 'data/raw')
    parser.add_argument('--state', type=Path, default=ROOT / 'artifacts/panoramic_review.json')
    parser.add_argument('--suggestions', type=Path, default=ROOT / 'artifacts/panoramic_suggestions.json')
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    if not args.images.is_dir():
        parser.error(f'No existe el directorio: {args.images}')
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(Store(args.images, args.state, args.suggestions)))
    print(f'Visor disponible en http://127.0.0.1:{args.port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
