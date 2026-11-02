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
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.images = self.root / 'raw'
        self.source = self.images / 'T01/panoramic/example.JPG'
        self.source.parent.mkdir(parents=True)
        self.source.write_bytes(b'original')
        self.store = Store(self.images, self.root / 'state.json')
        self.key = 'T01/panoramic/example.JPG'

    def tearDown(self):
        self.tmp.cleanup()

    def test_copy_preserves_original_and_is_idempotent(self):
        self.store.action(self.key, 'copy')
        self.store.action(self.key, 'copy')
        self.assertEqual(self.source.read_bytes(), b'original')
        self.assertEqual((self.images / 'T01/zoom/example.JPG').read_bytes(), b'original')
        self.assertTrue(Store(self.images, self.root / 'state.json').list()[0]['reviewed'])

    def test_conflicting_zoom_is_not_overwritten(self):
        target = self.images / 'T01/zoom/example.JPG'
        target.parent.mkdir()
        target.write_bytes(b'different')
        with self.assertRaises(ValueError):
            self.store.action(self.key, 'copy')
        self.assertEqual(target.read_bytes(), b'different')
        self.assertFalse(self.store.list()[0]['reviewed'])

    def test_archive_and_restore(self):
        self.store.action(self.key, 'archive')
        self.assertFalse(self.source.exists())
        self.assertTrue(self.store.list()[0]['archived'])
        self.store.action(self.key, 'restore')
        self.assertEqual(self.source.read_bytes(), b'original')
        self.assertFalse(self.store.list()[0]['reviewed'])

    def test_archive_and_restore_never_overwrite(self):
        self.store.action(self.key, 'archive')
        self.source.write_bytes(b'new original')
        with self.assertRaises(ValueError):
            self.store.action(self.key, 'restore')
        self.assertEqual(self.source.read_bytes(), b'new original')
        self.assertTrue(self.store.list()[0]['archived'])

    def test_rejects_paths_outside_dataset(self):
        for key in ('../panoramic/file.jpg', '/T01/panoramic/file.jpg', 'T01/panoramic/../file.jpg', 'T01/zoom/file.jpg'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.store.action(key, 'copy')

    def test_proposals_are_read_without_changing_files_or_review_status(self):
        proposals = self.root / 'suggestions.json'
        proposals.write_text(json.dumps({'version': 1, 'suggestions': {
            self.key: {'decision': 'zoom', 'reason': 'Detalle visible', 'confidence': 'high'}
        }}), encoding='utf-8')
        store = Store(self.images, self.root / 'state.json', proposals)
        row = store.list()[0]
        self.assertEqual(row['suggestion']['decision'], 'zoom')
        self.assertFalse(row['reviewed'])
        self.assertFalse(row['zoom_exists'])
        self.assertTrue(self.source.exists())
        proposals.write_text(json.dumps({'version': 1, 'suggestions': {}}), encoding='utf-8')
        self.assertIsNone(store.list()[0]['suggestion'])

    def test_changed_image_invalidates_proposal_with_fingerprint(self):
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

    def test_http_requires_custom_header_for_writes(self):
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
