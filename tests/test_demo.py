"""Validar los archivos distribuidos sin ejecutar los modelos."""

import base64
import json
import unittest
from pathlib import Path

from scripts.expo.detector import DET_CONF, DETECTOR, FUS_EPS, MERGE_PX

EXPO = Path(__file__).resolve().parents[1] / "expo"


def read_assignment(path, expected):
    name, value = path.read_text(encoding="utf-8").split("=", 1)
    if name.strip() != expected:
        raise ValueError(f"{path} debe asignar {expected}")
    return json.loads(value.strip().removesuffix(";"))


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = read_assignment(EXPO / "data/data.js", "window.DATA")
        cls.pipeline = read_assignment(EXPO / "data/pipeline.js", "window.PIPELINE")

    def check_jpeg(self, url):
        header, encoded = url.split(",", 1)
        self.assertEqual(header, "data:image/jpeg;base64")
        jpeg = base64.b64decode(encoded, validate=True)
        self.assertEqual(jpeg[:2], b"\xff\xd8")
        self.assertEqual(jpeg[-2:], b"\xff\xd9")

    def test_demo_omits_annotation_coordinates(self):
        det = self.demo["deteccion"]
        for key in ("manual", "referencia", "revisada"):
            self.assertNotIn(key, det)
        examples = read_assignment(EXPO / "data/dataset.js", "window.DATASET")
        for group in examples["grupos"].values():
            for example in group:
                self.assertNotIn("cross", example)
                self.assertTrue((EXPO / example["src"]).is_file(), example["src"])

    def test_model_and_totals(self):
        det = self.demo["deteccion"]
        self.assertEqual(det["modelo"], DETECTOR)
        self.assertEqual(self.pipeline["detector"], DETECTOR)
        self.assertEqual((det["umbral"], det["radio"]), (DET_CONF, MERGE_PX))
        fusion, totals = self.demo["fusion"], self.demo["totales"]
        self.assertEqual(len(fusion["px"]), len(fusion["xyz"]))
        self.assertEqual(len(fusion["danos"]), totals["danos"])
        self.assertEqual(len(fusion["confirmado"]), totals["danos"])
        self.assertEqual(sum(fusion["confirmado"]), totals["confirmados"])
        self.assertLessEqual(totals["ubicadas"], totals["detecciones"])
        for asset in [
            self.demo["foto"],
            self.demo["mascara"],
            self.demo["recortes"]["ejemplo"],
        ]:
            self.assertTrue((EXPO / asset["src"]).is_file(), asset["src"])

    def test_interactive_photos(self):
        photos = self.pipeline["fotos"]
        self.assertEqual(len({f["nombre"] for f in photos}), len(photos))
        self.assertGreater(len(photos), 0)
        for f in photos:
            with self.subTest(photo=f["nombre"]):
                self.check_jpeg(f["src"])
                det, seg, fusion = f["deteccion"], f["seg"], f["fusion"]
                self.assertEqual((det["umbral"], det["radio"]), (DET_CONF, MERGE_PX))
                self.assertEqual(len(det["foto"]), f["detecciones"])
                self.assertTrue(all(p[2] >= DET_CONF for p in det["foto"]))
                self.assertEqual(fusion["eps"], FUS_EPS)
                folder = EXPO / seg["dir"]
                atlas = fusion["atlas"]
                self.assertEqual(len(atlas["tiles"]), len(fusion["vistas"]) - 1)
                self.check_jpeg(
                    read_assignment(
                        folder / atlas["src"], "document.currentScript.image"
                    )
                )
                for prefix, stage in [("L", seg), ("D", det)]:
                    for layer in stage["capas"]:
                        path = folder / f"{prefix}{layer['idx']}.webp"
                        self.assertTrue(path.is_file(), path)
                for name in (
                    "mascara.png",
                    "entrada.jpg",
                    "det_crop.webp",
                    "det_zone.webp",
                    "det_heat.webp",
                    "zoom_full.webp",
                    "zoom_low.webp",
                    "suave.webp",
                    f["recortes"]["atlas"]["src"],
                    *(a["src"] for a in seg["atlas"].values()),
                ):
                    self.assertGreater((folder / name).stat().st_size, 0, name)

    def test_cloud_buffers(self):
        cloud = read_assignment(EXPO / "data/nube.js", "window.NUBE")
        for name, size in [("xyz", 6), ("rgb", 3), ("capa", 1)]:
            buf = base64.b64decode(cloud[name], validate=True)
            self.assertEqual(len(buf), size * cloud["n"], name)
