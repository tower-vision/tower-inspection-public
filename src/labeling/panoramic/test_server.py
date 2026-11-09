import json
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.labeling.panoramic.server import Store, make_handler


class ReviewTest(unittest.TestCase):
    def setUp(self):
        """
        Crea una panorámica temporal y su almacén de revisión para cada prueba.

        Returns:
            None: No devuelve ningún valor.
        """
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.images = self.root / 'raw'
        self.source = self.images / 'T01/panoramic/example.JPG'
        self.source.parent.mkdir(parents=True)
        self.source.write_bytes(b'original')
        self.store = Store(self.images, self.root / 'state.json')
        self.key = 'T01/panoramic/example.JPG'

    def tearDown(self):
        """
        Elimina los archivos temporales creados por la prueba de panorámicas.

        Returns:
            None: No devuelve ningún valor.
        """
        self.tmp.cleanup()

    def test_copy_preserves_original_and_is_idempotent(self):
        """
        Comprueba que copiar a detection preserva el original y puede repetirse.

        Returns:
            None: No devuelve ningún valor.
        """
        self.store.action(self.key, 'copy')
        self.store.action(self.key, 'copy')
        self.assertEqual(self.source.read_bytes(), b'original')
        self.assertEqual((self.images / 'T01/detection/example.JPG').read_bytes(), b'original')
        self.assertTrue(Store(self.images, self.root / 'state.json').list()[0]['reviewed'])

    def test_conflicting_detection_is_not_overwritten(self):
        """
        Comprueba que una copia no sobrescribe una imagen diferente en detection.

        Returns:
            None: No devuelve ningún valor.
        """
        target = self.images / 'T01/detection/example.JPG'
        target.parent.mkdir()
        target.write_bytes(b'different')
        with self.assertRaises(ValueError):
            self.store.action(self.key, 'copy')
        self.assertEqual(target.read_bytes(), b'different')
        self.assertFalse(self.store.list()[0]['reviewed'])

    def test_archive_and_restore(self):
        """
        Comprueba que una panorámica se puede archivar y restaurar con su estado.

        Returns:
            None: No devuelve ningún valor.
        """
        self.store.action(self.key, 'archive')
        self.assertFalse(self.source.exists())
        self.assertTrue(self.store.list()[0]['archived'])
        self.store.action(self.key, 'restore')
        self.assertEqual(self.source.read_bytes(), b'original')
        self.assertFalse(self.store.list()[0]['reviewed'])

    def test_archive_and_restore_never_overwrite(self):
        """
        Comprueba que restaurar no sobrescribe una nueva imagen en la ruta original.

        Returns:
            None: No devuelve ningún valor.
        """
        self.store.action(self.key, 'archive')
        self.source.write_bytes(b'new original')
        with self.assertRaises(ValueError):
            self.store.action(self.key, 'restore')
        self.assertEqual(self.source.read_bytes(), b'new original')
        self.assertTrue(self.store.list()[0]['archived'])

    def test_rejects_paths_outside_dataset(self):
        """
        Comprueba que las acciones rechazan rutas ajenas a las panorámicas del dataset.

        Returns:
            None: No devuelve ningún valor.
        """
        for key in ('../panoramic/file.jpg', '/T01/panoramic/file.jpg', 'T01/panoramic/../file.jpg', 'T01/detection/file.jpg'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.store.action(key, 'copy')

    def test_proposals_are_read_without_changing_files_or_review_status(self):
        """
        Comprueba que leer propuestas no modifica imágenes ni marca revisiones.

        Returns:
            None: No devuelve ningún valor.
        """
        proposals = self.root / 'suggestions.json'
        proposals.write_text(json.dumps({'version': 1, 'suggestions': {
            self.key: {'decision': 'zoom', 'reason': 'Detalle visible', 'confidence': 'high'}
        }}), encoding='utf-8')
        store = Store(self.images, self.root / 'state.json', proposals)
        row = store.list()[0]
        self.assertEqual(row['suggestion']['decision'], 'zoom')
        self.assertFalse(row['reviewed'])
        self.assertFalse(row['detection_exists'])
        self.assertTrue(self.source.exists())
        proposals.write_text(json.dumps({'version': 1, 'suggestions': {}}), encoding='utf-8')
        self.assertIsNone(store.list()[0]['suggestion'])

    def test_changed_image_invalidates_proposal_with_fingerprint(self):
        """
        Comprueba que cambiar una imagen invalida una propuesta con huella
        desactualizada.

        Returns:
            None: No devuelve ningún valor.
        """
        proposals = self.root / 'suggestions.json'
        stat = self.source.stat()
        proposals.write_text(json.dumps({'version': 1, 'suggestions': {
            self.key: {'decision': 'zoom', 'source_bytes': stat.st_size, 'source_mtime_ns': stat.st_mtime_ns}
        }}), encoding='utf-8')
        store = Store(self.images, self.root / 'state.json', proposals)
        self.assertEqual(store.list()[0]['suggestion']['decision'], 'zoom')
        self.source.write_bytes(b'changed image data')
        row = store.list()[0]
        self.assertIsNone(row['suggestion'])
        self.assertTrue(row['suggestion_outdated'])

    def test_inventory_tracks_locations_and_review_actions(self):
        """
        Comprueba que el inventario refleja copias, archivo, restauración y revisión.

        Returns:
            None: No devuelve ningún valor.
        """
        inventory = self.root / 'inventory.json'
        store = Store(self.images, self.root / 'state.json', inventory=inventory)
        store.save_inventory()
        def entry():
            """
            Lee la entrada de la panorámica de prueba desde el inventario guardado.

            Returns:
                dict: Ubicaciones, estados y revisión de la panorámica de prueba.
            """
            return json.loads(inventory.read_text())['imagenes'][self.key]
        self.assertEqual(entry()['estados'], ['panoramic'])
        self.assertFalse(entry()['revisada'])
        store.action(self.key, 'copy')
        self.assertEqual(entry()['estados'], ['panoramic', 'detection'])
        self.assertTrue(entry()['revisada'])
        store.action(self.key, 'archive')
        self.assertEqual(entry()['estados'], ['eliminada', 'detection'])
        self.assertIn('recuperacion', entry()['archivos'])
        store.action(self.key, 'restore')
        self.assertEqual(entry()['estados'], ['panoramic', 'detection'])
        self.assertFalse(entry()['revisada'])
        store.action(self.key, 'review')
        self.assertTrue(entry()['revisada'])

    def test_inventory_distinguishes_same_name_with_different_content(self):
        """
        Comprueba que el inventario distingue archivos homónimos con contenido
        diferente.

        Returns:
            None: No devuelve ningún valor.
        """
        detection = self.images / 'T01/detection/example.JPG'
        detection.parent.mkdir()
        detection.write_bytes(b'different')
        inventory = self.root / 'inventory.json'
        store = Store(self.images, self.root / 'state.json', inventory=inventory)
        store.save_inventory()
        entries = json.loads(inventory.read_text())['imagenes']
        self.assertEqual(entries[self.key]['estados'], ['panoramic'])
        self.assertTrue(entries[self.key]['conflicto_nombre_detection'])
        self.assertEqual(entries['T01/detection/example.JPG']['estados'], ['detection'])
        self.assertIsNone(entries['T01/detection/example.JPG']['revisada'])

    def test_batch_assignment_survives_archive_and_restore(self):
        """
        Comprueba que el lote asignado persiste al archivar y restaurar una panorámica.

        Returns:
            None: No devuelve ningún valor.
        """
        batches = self.root / 'batches.json'
        batches.write_text(json.dumps({'version': 1, 'asignaciones': {self.key: 'lote_2'}}), encoding='utf-8')
        store = Store(self.images, self.root / 'state.json', batches=batches)
        self.assertEqual(store.list()[0]['batch'], 'lote_2')
        store.action(self.key, 'archive')
        self.assertEqual(store.list()[0]['batch'], 'lote_2')
        store.action(self.key, 'restore')
        self.assertEqual(store.list()[0]['batch'], 'lote_2')

    def test_http_requires_custom_header_for_writes(self):
        """
        Comprueba que las acciones HTTP exigen la cabecera X-Labeling-Request.

        Returns:
            None: No devuelve ningún valor.
        """
        server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(self.store))
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            url = f'http://127.0.0.1:{server.server_port}/api/action'
            body = json.dumps({'path': self.key, 'action': 'copy'}).encode()
            with self.assertRaises(HTTPError) as error:
                urlopen(Request(url, data=body, headers={'Content-Type': 'application/json'}))
            self.assertEqual(error.exception.code, 403)
            with urlopen(Request(url, data=body, headers={'Content-Type': 'application/json', 'X-Labeling-Request': '1'})) as response:
                self.assertEqual(response.status, 200)
        finally:
            server.shutdown()
            worker.join()
            server.server_close()


if __name__ == '__main__':
    unittest.main()
