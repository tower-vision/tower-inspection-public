"""Preserve reviewed vector geometry and reject stale mask/label bundles."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from src.preprocessing.segmentation.convert_sam2yolo import convert_masks


class ReviewedOutlineLabelsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.mask = self.root / "bundle/masks/T01/photo.JPG.png"
        self.label = self.root / "bundle/labels/T01/photo.JPG.txt"
        self.mask.parent.mkdir(parents=True)
        self.label.parent.mkdir(parents=True)
        mask = Image.new("L", (32, 32), 0)
        ImageDraw.Draw(mask).polygon([(0, 0), (31, 0), (31, 31)], fill=255)
        mask.save(self.mask)
        self.text = (
            "0 0.00000000 0.00000000 0.96875000 0.00000000 0.96875000 0.96875000\n"
        )
        self.label.write_text(self.text)
        manifest = {
            "format": "foreground_tower_outlines_v1",
            "images": [
                {
                    "mask": "T01/photo.JPG.png",
                    "mask_sha256": hashlib.sha256(self.mask.read_bytes()).hexdigest(),
                    "label_sha256": hashlib.sha256(self.label.read_bytes()).hexdigest(),
                }
            ],
        }
        (self.root / "bundle/manifest.json").write_text(json.dumps(manifest))

    def tearDown(self):
        self.temp.cleanup()

    def test_keeps_reviewed_vertices_and_serialization(self):
        output = self.root / "converted"
        convert_masks([self.mask], output)
        self.assertEqual((output / "photo.JPG.txt").read_text(), self.text)

    def test_rejects_changed_mask(self):
        Image.new("L", (32, 32), 0).save(self.mask)
        with self.assertRaisesRegex(ValueError, "Cambió un archivo"):
            convert_masks([self.mask], self.root / "converted")

    def test_rejects_changed_label(self):
        self.label.write_text("0 0 0 1 0 1 1\n")
        with self.assertRaisesRegex(ValueError, "Cambió un archivo"):
            convert_masks([self.mask], self.root / "converted")


if __name__ == "__main__":
    unittest.main()
