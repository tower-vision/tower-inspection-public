"""Revisión local de imágenes panorámicas sin borrar originales."""
import argparse
import hashlib
import json
import mimetypes
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from config.dataset import REVIEW_EXCLUDED_TOWERS

INDEX = ROOT / 'src/labeling/panoramic/index.html'
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff'}


class Store:
    def __init__(self, images, state, suggestions=None, inventory=None, batches=None):
        """
        Inicializa el almacén de revisión de imágenes panorámicas.

        Args:
            images (Path | str): Raíz del dataset con subcarpetas <torre>/panoramic y
                detection.
            state (Path | str): Archivo JSON con el estado persistente de revisión.
            suggestions (Path | str | None): Archivo opcional de propuestas de revisión.
            inventory (Path | str | None): Destino opcional del inventario de
                ubicaciones locales.
            batches (Path | str | None): Archivo opcional de asignación de imágenes a
                lotes.

        Returns:
            None: No devuelve ningún valor.
        """
        self.images = Path(images).resolve()
        self.archive = self.images / '.panoramic_review_removed'
        self.state = Path(state).resolve()
        self.suggestions = Path(suggestions).resolve() if suggestions else None
        self.inventory = Path(inventory).resolve() if inventory else None
        self.batches = Path(batches).resolve() if batches else None
        self.lock = threading.RLock()
        self.same_cache = {}
        self.reviewed = json.loads(self.state.read_text(encoding='utf-8')) if self.state.exists() else {}
        if not isinstance(self.reviewed, dict):
            raise ValueError('El archivo de estado no es válido')

    def paths(self, key):
        """
        Valida una clave y obtiene sus rutas de origen, detección y archivo.

        Rechaza rutas que escapan del dataset, incluidas las que usan enlaces
        simbólicos.

        Args:
            key (str): Ruta POSIX con formato Txx/panoramic/<imagen> y extensión
                admitida.

        Returns:
            list[Path]: Rutas de panoramic, detection y recuperación, en ese orden.
        """
        p = PurePosixPath(key)
        if (len(p.parts) != 3 or p.parts[1] != 'panoramic' or p.parts[0] in ('.', '..')
                or not p.parts[0].startswith('T') or p.parts[0] in REVIEW_EXCLUDED_TOWERS
                or p.suffix.lower() not in EXTENSIONS
                or any(part in ('.', '..') for part in p.parts) or p.is_absolute()):
            raise ValueError('Ruta de imagen inválida')
        paths = [self.images / p, self.images / p.parts[0] / 'detection' / p.name, self.archive / p]
        for path in paths:
            if not path.resolve().is_relative_to(self.images):
                raise ValueError('Ruta fuera del dataset')
        return paths

    @staticmethod
    def same(a, b):
        """
        Compara el contenido de dos archivos mediante tamaño y SHA-256.

        Args:
            a (Path): Primer archivo a comparar.
            b (Path): Segundo archivo a comparar.

        Returns:
            bool: True si ambos tienen el mismo tamaño y hash SHA-256.
        """
        if a.stat().st_size != b.stat().st_size:
            return False
        def digest(path):
            """
            Calcula el hash SHA-256 de un archivo sin cargarlo completo en memoria.

            Args:
                path (Path): Archivo que se lee en bloques de un MiB.

            Returns:
                bytes: Digest binario SHA-256 del archivo.
            """
            h = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    h.update(chunk)
            return h.digest()
        return digest(a) == digest(b)

    def list(self):
        """
        Lista panorámicas activas y archivadas con su contexto de revisión.

        Valida los archivos de propuestas y lotes. Una propuesta con tamaño o fecha de
        modificación desactualizados se omite sin cambiar el estado de revisión.

        Returns:
            list[dict]: Entradas ordenadas por ruta con torre, ubicaciones, revisión,
                propuesta vigente y lote.
        """
        with self.lock:
            assignments = {}
            if self.batches and self.batches.exists():
                batches = json.loads(self.batches.read_text(encoding='utf-8'))
                if not isinstance(batches, dict) or batches.get('version') != 1 or not isinstance(batches.get('asignaciones'), dict):
                    raise ValueError('El archivo de lotes no tiene un formato válido')
                assignments = batches['asignaciones']
                if any(value not in ('lote_1', 'lote_2', 'lote_3') for value in assignments.values()):
                    raise ValueError('El archivo de lotes contiene una asignación inválida')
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
                    if (not tower.name.startswith('T') or tower.name in REVIEW_EXCLUDED_TOWERS
                            or not directory.is_dir()):
                        continue
                    for path in directory.iterdir():
                        if path.is_file() and path.suffix.lower() in EXTENSIONS:
                            key = f'{tower.name}/panoramic/{path.name}'
                            self.paths(key)
                            keys.add(key)
            rows = []
            for key in sorted(keys):
                source, detection, archived = self.paths(key)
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
                             'detection_exists': detection.is_file(), 'reviewed': bool(self.reviewed.get(key)),
                             'suggestion': suggestion, 'suggestion_outdated': outdated,
                             'batch': assignments.get(key)})
            return rows

    def save_state(self):
        """
        Guarda de forma atómica el estado de revisión en un archivo JSON.

        Crea el directorio padre si hace falta y sincroniza el temporal antes del
        reemplazo.

        Returns:
            None: No devuelve ningún valor.
        """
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

    def matching_detection(self, key, source, detection):
        """
        Compara una panorámica con su archivo homónimo en detection.

        Reutiliza la caché mientras coincidan tamaños y fechas de modificación. Lanza
        ValueError si los archivos cambian durante la comparación.

        Args:
            key (str): Clave de la imagen usada para almacenar el resultado en caché.
            source (Path): Archivo original, activo o archivado.
            detection (Path): Archivo de detection que se compara con el original.

        Returns:
            bool: True si los archivos son el mismo o tienen contenido idéntico.
        """
        a, b = source.stat(), detection.stat()
        fingerprint = (a.st_size, a.st_mtime_ns, b.st_size, b.st_mtime_ns)
        cached = self.same_cache.get(key)
        if cached and cached[0] == fingerprint:
            return cached[1]
        matched = source.samefile(detection) or self.same(source, detection)
        after_a, after_b = source.stat(), detection.stat()
        if fingerprint != (after_a.st_size, after_a.st_mtime_ns, after_b.st_size, after_b.st_mtime_ns):
            raise ValueError(f'Los archivos cambiaron durante la comparación: {key}')
        self.same_cache[key] = (fingerprint, matched)
        return matched

    def save_inventory(self):
        """
        Guarda el inventario de ubicaciones y revisiones locales.

        Si no se configuró inventory, no escribe nada. Registra panoramic, detection,
        recuperación y conflictos de nombres. El estado de revisión procede de las
        acciones del visor y no se infiere de las propuestas.

        Returns:
            None: No devuelve ningún valor.
        """
        if self.inventory is None:
            return
        with self.lock:
            entries = {}
            matched_detection = set()
            for row in self.list():
                key = row['path']
                source, detection, archived = self.paths(key)
                paths = {}
                states = []
                if row['in_panoramic']:
                    paths['panoramic'] = source.relative_to(self.images).as_posix()
                    states.append('panoramic')
                if row['archived']:
                    paths['recuperacion'] = archived.relative_to(self.images).as_posix()
                    if not row['in_panoramic']:
                        states.append('eliminada')
                original = source if row['in_panoramic'] else archived
                conflict = False
                if row['detection_exists']:
                    if self.matching_detection(key, original, detection):
                        paths['detection'] = detection.relative_to(self.images).as_posix()
                        states.append('detection')
                        matched_detection.add(paths['detection'])
                    else:
                        conflict = True
                entries[key] = {'torre': row['tower'], 'estados': states,
                                'archivos': paths, 'revisada': row['reviewed'],
                                'conflicto_nombre_detection': conflict}
            for directory in sorted(self.images.glob('T*/detection')):
                if directory.parent.name in REVIEW_EXCLUDED_TOWERS or not directory.is_dir():
                    continue
                for path in sorted(directory.iterdir()):
                    if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                        continue
                    resolved = path.resolve()
                    if not resolved.is_relative_to(self.images):
                        raise ValueError('Ruta fuera del dataset')
                    relative = path.relative_to(self.images).as_posix()
                    if relative not in matched_detection:
                        entries[relative] = {'torre': directory.parent.name, 'estados': ['detection'],
                                             'archivos': {'detection': relative}, 'revisada': None,
                                             'conflicto_nombre_detection': False}
            self.inventory.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=self.inventory.parent, delete=False) as f:
                    temporary = f.name
                    json.dump({'version': 1, 'imagenes': entries}, f, ensure_ascii=False, indent=2)
                    f.write('\n')
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(temporary, self.inventory)
            finally:
                if temporary and os.path.exists(temporary):
                    os.unlink(temporary)

    def action(self, key, action):
        """
        Ejecuta una acción de revisión y persiste el estado y el inventario.

        Preserva el original al copiar y rechaza sobrescrituras de archivos distintos.
        Lanza ValueError si la ruta, la acción o el estado de los archivos no permiten
        completar la operación.

        Args:
            key (str): Clave POSIX de la imagen, con formato Txx/panoramic/<imagen>.
            action (str): copy copia a detection; archive mueve a recuperación; restore
                restaura; review marca revisada; pending la deja pendiente.

        Returns:
            None: No devuelve ningún valor.
        """
        with self.lock:
            source, detection, archived = self.paths(key)
            if action == 'copy':
                if not source.is_file():
                    raise ValueError('La imagen ya no está en panoramic')
                detection.parent.mkdir(parents=True, exist_ok=True)
                if detection.exists():
                    if not detection.is_file() or not self.same(source, detection):
                        raise ValueError('Ya existe otra imagen con ese nombre en detection; no se sobrescribió')
                else:
                    temp = None
                    try:
                        with tempfile.NamedTemporaryFile(dir=detection.parent, delete=False) as f:
                            temp = Path(f.name)
                        shutil.copy2(source, temp)
                        # link fails if a destination appeared during the copy.
                        os.link(temp, detection)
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
            self.save_inventory()


def make_handler(store):
    """
    Crea el manejador HTTP del visor de panorámicas.

    Args:
        store (Store): Almacén que consulta y modifica el estado de las panorámicas.

    Returns:
        type[BaseHTTPRequestHandler]: Clase de manejador vinculada al almacén.
    """
    class Handler(BaseHTTPRequestHandler):
        def json_response(self, status, data):
            """
            Envía una respuesta HTTP con un cuerpo JSON en UTF-8.

            Args:
                status (int): Código de estado HTTP de la respuesta.
                data (object): Contenido serializable a JSON que se envía al cliente.

            Returns:
                None: No devuelve ningún valor.
            """
            payload = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            """
            Sirve la interfaz, el listado y las imágenes activas o archivadas.

            Atiende /, /api/images y /api/image?path=...; devuelve 404 para rutas
            desconocidas y 400 si falla la lectura o la validación.

            Returns:
                None: No devuelve ningún valor.
            """
            url = urlsplit(self.path)
            try:
                if url.path == '/':
                    data = INDEX.read_bytes()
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
            """
            Procesa una acción de revisión recibida como JSON en /api/action.

            Requiere X-Labeling-Request: 1 y un cuerpo de hasta 16384 bytes. Devuelve
            403 si falta la cabecera, 404 para otra ruta y 400 para acciones inválidas.

            Returns:
                None: No devuelve ningún valor.
            """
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
    """
    Procesa los argumentos e inicia el visor local de panorámicas.

    Actualiza el inventario al iniciar, escucha en 127.0.0.1 y cierra el servidor al
    recibir Ctrl+C.

    Returns:
        None: No devuelve ningún valor.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, default=ROOT / 'data/raw')
    parser.add_argument('--state', type=Path, default=ROOT / 'artifacts/panoramic/panoramic_review.json')
    parser.add_argument('--suggestions', type=Path, default=ROOT / 'artifacts/panoramic/panoramic_suggestions.json')
    parser.add_argument('--inventory', type=Path, default=ROOT / 'artifacts/panoramic/panoramic_inventory.json')
    parser.add_argument('--batches', type=Path, default=ROOT / 'artifacts/panoramic/panoramic_batches.json')
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    if not args.images.is_dir():
        parser.error(f'No existe el directorio: {args.images}')
    store = Store(args.images, args.state, args.suggestions, args.inventory, args.batches)
    print('Actualizando inventario de imágenes…', flush=True)
    store.save_inventory()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(store))
    print(f'Visor disponible en http://127.0.0.1:{args.port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
