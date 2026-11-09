"""Persistence and validation checks using an isolated dataset."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image
from src.labeling.boxes.server import Store, ConflictError, version, REVIEWERS, atomic_write


class StoreTests(unittest.TestCase):
    def setUp(self):
        """
        Crea un dataset temporal y una edición válida para cada prueba de cajas.

        Returns:
            None: No devuelve ningún valor.
        """
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        Image.new('RGB', (100, 80)).save(self.root / 'image.png')
        self.record = dict(tower_id='T01', file_name='image.png', width=100, height=80,
                           objects=dict(bbox=[]), status='pending', custom='preserved')
        self.other = dict(self.record, file_name='other.png')
        self.path = self.root / 'metadata.jsonl'
        self.path.write_text('\n'.join(json.dumps(r) for r in [self.record, self.other])+'\n')
        self.original = self.path.read_bytes()
        self.store = Store(self.path, self.root)
        self.payload = dict(index=0, version=version(self.record), reviewer=self.store.assigned_reviewer(self.record), status='reviewed',
                            note='', objects=dict(bbox=[[1, 2, 10, 20], [50, 50, 50, 30]]))

    def test_save_preserves_other_fields_records_and_backup(self):
        """
        Comprueba que el guardado conserva campos, otros registros y un respaldo
        original.

        Returns:
            None: No devuelve ningún valor.
        """
        result = self.store.save(self.payload)
        rows = self.store.read()
        self.assertEqual(rows[0]['reviewer'], self.payload['reviewer'])
        self.assertEqual(rows[0]['objects'], self.payload['objects'])
        self.assertEqual(rows[0]['custom'], 'preserved')
        self.assertEqual(rows[1], self.other)
        self.assertEqual(result['version'], version(rows[0]))
        backups = list((self.root / 'manual_labeling_backups').glob('*.jsonl'))
        self.assertEqual(backups[0].read_bytes(), self.original)

    def test_save_removes_legacy_categories(self):
        """
        Comprueba que el guardado elimina categorías antiguas y conserva otros campos.

        Returns:
            None: No devuelve ningún valor.
        """
        legacy = {**self.record, 'objects': {'bbox': [], 'categories': [], 'extra': 'preserved'}}
        self.path.write_text('\n'.join(json.dumps(r) for r in [legacy, self.other]) + '\n')
        self.payload['version'] = version(legacy)
        result = self.store.save(self.payload)
        self.assertEqual(result['record']['objects'], {'bbox': self.payload['objects']['bbox'], 'extra': 'preserved'})

    def test_conflicting_session_cannot_overwrite(self):
        """
        Comprueba que una versión obsoleta no puede sobrescribir una edición guardada.

        Returns:
            None: No devuelve ningún valor.
        """
        self.store.save(self.payload)
        with self.assertRaises(ConflictError):
            self.store.save(self.payload)

    def test_invalid_annotations_do_not_change_file(self):
        """
        Comprueba que revisores, estados y cajas inválidos no modifican el inventario.

        Returns:
            None: No devuelve ningún valor.
        """
        cases = [dict(reviewer='Otra persona'), dict(reviewer=next(r for r in REVIEWERS if r != self.payload['reviewer'])), dict(reviewer=' '), dict(status='invalid'), dict(status='needs_review'),
                 dict(objects=dict(bbox=[[90, 0, 20, 10]])),
                 dict(objects=dict(bbox=None)),
                 dict(objects=dict(bbox=[[0, 0, float('nan'), 1]])),
                 dict(objects=dict(bbox=[[0, 0, 1, 1]]*2))]
        for change in cases:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.store.save({**self.payload, **change})
            self.assertEqual(self.path.read_bytes(), self.original)

    def test_negative_image_and_note(self):
        """
        Comprueba que una imagen sin cajas puede guardar una nota de revisión.

        Returns:
            None: No devuelve ningún valor.
        """
        self.payload.update(objects=dict(bbox=[]), status='needs_review', note='Zona borrosa')
        self.store.save(self.payload)
        self.assertEqual(self.store.read()[0]['note'], 'Zona borrosa')

    def test_partition_is_complete_balanced_and_persistent(self):
        """
        Comprueba que el reparto cubre el inventario, es equilibrado y persiste al
        reiniciar.

        Returns:
            None: No devuelve ningún valor.
        """
        records = [dict(self.record, file_name=f'image-{i}.png') for i in range(672)]
        path = self.root / 'full.jsonl'
        path.write_text(''.join(json.dumps(r)+'\n' for r in records))
        store = Store(path, self.root)
        self.assertEqual(len(store.assignments), 672)
        self.assertEqual({name: list(store.assignments.values()).count(name) for name in REVIEWERS},
                         {name: 224 for name in REVIEWERS})
        before = store.batches_path.read_bytes()
        self.assertEqual(Store(path, self.root).assignments, store.assignments)
        self.assertEqual(store.batches_path.read_bytes(), before)
        self.assertEqual(set(store.assignments), {(r['tower_id'], r['file_name']) for r in records})

    def test_explicit_batches_path_is_created_and_reused(self):
        """
        Comprueba que una ruta explícita de lotes se crea y reutiliza sin alterar
        etiquetas.

        Returns:
            None: No devuelve ningún valor.
        """
        batches = self.root / 'boxes' / 'assignments.json'
        store = Store(self.path, self.root, batches)
        self.assertTrue(batches.is_file())
        self.assertEqual(Store(self.path, self.root, batches).assignments, store.assignments)
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_save_separates_labels_from_viewer_state_and_survives_restart(self):
        """
        Comprueba que etiquetas y revisión se guardan por separado y sobreviven al
        reinicio.

        Returns:
            None: No devuelve ningún valor.
        """
        state_dir = self.root / 'artifacts' / 'boxes'
        store = Store(self.path, self.root, state_dir=state_dir)
        payload = {**self.payload, 'reviewer': store.assigned_reviewer(self.record),
                   'status': 'needs_review', 'note': 'Zona borrosa'}
        saved = store.save(payload)
        labels = [json.loads(line) for line in self.path.read_text().splitlines()]
        self.assertEqual(labels[0]['objects']['bbox'], payload['objects']['bbox'])
        for row in labels:
            self.assertFalse({'status', 'reviewer', 'note'} & row.keys())
        state = json.loads(store.review_path.read_text())
        self.assertEqual(state['records'][0]['note'], 'Zona borrosa')
        self.assertEqual(state['records'][0]['status'], 'needs_review')
        self.assertTrue(store.lock_path.is_relative_to(state_dir.resolve()))
        self.assertTrue(store.batches_path.is_relative_to(state_dir.resolve()))
        restarted = Store(self.path, self.root, state_dir=state_dir)
        self.assertEqual(restarted.entry(restarted.read()[0]), saved)
        self.assertEqual(next(store.backup_dir.glob('*.jsonl')).read_bytes(), self.original)
        self.assertFalse(store.transaction_path.exists())

    def test_interrupted_save_recovers_both_labels_and_review_context(self):
        """
        Comprueba que un reinicio recupera etiquetas y revisión tras un guardado
        interrumpido.

        Returns:
            None: No devuelve ningún valor.
        """
        def interrupted_write(path, body):
            """
            Simula una interrupción al escribir el archivo de revisión.

            Lanza OSError para review_path y delega las demás escrituras a atomic_write.

            Args:
                path (Path): Archivo de destino de la escritura atómica.
                body (str): Contenido que se escribiría en UTF-8.

            Returns:
                None: No devuelve ningún valor.
            """
            if path == self.store.review_path:
                raise OSError('Simulated interruption')
            atomic_write(path, body)

        with patch('src.labeling.boxes.server.atomic_write', side_effect=interrupted_write):
            with self.assertRaisesRegex(OSError, 'Simulated interruption'):
                self.store.save(self.payload)
        self.assertTrue(self.store.transaction_path.exists())
        restarted = Store(self.path, self.root)
        recovered = restarted.read()[0]
        self.assertEqual(recovered['objects'], self.payload['objects'])
        self.assertEqual(recovered['status'], self.payload['status'])
        self.assertEqual(recovered['reviewer'], self.payload['reviewer'])
        self.assertFalse(restarted.transaction_path.exists())
        with self.assertRaises(ConflictError):
            restarted.save(self.payload)

    def test_removing_note_persists_only_in_review_state(self):
        """
        Comprueba que eliminar una nota persiste al volver a leer el estado de revisión.

        Returns:
            None: No devuelve ningún valor.
        """
        self.payload.update(status='needs_review', note='Revisar borde')
        saved = self.store.save(self.payload)
        saved = self.store.save({**self.payload, 'version': saved['version'],
                                 'status': 'reviewed', 'note': ''})
        self.assertNotIn('note', saved['record'])
        self.assertNotIn('note', Store(self.path, self.root).read()[0])

    def test_image_paths_cannot_escape_root(self):
        """
        Comprueba que se rechazan rutas de imágenes fuera de la raíz del dataset.

        Returns:
            None: No devuelve ningún valor.
        """
        with self.assertRaises(ValueError):
            self.store.image_path(dict(file_name='../outside.png'))

    def test_invalid_record_reports_line(self):
        """
        Comprueba que un registro inválido informa su número de línea en el JSONL.

        Returns:
            None: No devuelve ningún valor.
        """
        self.path.write_text(json.dumps(self.record) + '\n\nnull\n')
        with self.assertRaisesRegex(ValueError, 'línea 3'):
            self.store.read()


if __name__ == '__main__':
    unittest.main()
