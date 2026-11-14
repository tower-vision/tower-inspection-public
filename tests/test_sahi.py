"""Integración SAHI: etiquetas, máscara, lotes y fusión en coordenadas originales."""

import contextlib
import csv
import io
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import yaml

from src.cropping import CropConfig, Cropper, predict_sliced
from src.cropping.geometry import grid_windows
from src.cropping.labels import TrainingCropConfig
from src.models import Detection
from src.pipelines.predict import predict_images
from src.pipelines.prepare_crops import prepare_crops
from src.utils.images import read_image, write_image


class SAHITests(unittest.TestCase):
    def test_stride_preserves_pixel_overlap(self):
        self.assertEqual([w.x0 for w in grid_windows(28, 10, 10, 9)], [0, 9, 18])

    def test_automatic_slices_support_rectangles(self):
        config = CropConfig(None, None, 0)
        windows = Cropper(config).plan((1024, 3072)).windows
        self.assertNotEqual(windows[0].width, windows[0].height)
        for values in [(None, 768), (1024, None)]:
            with self.assertRaises(ValueError):
                CropConfig(*values, 0)

    def test_overlapping_detections_merge_by_class_and_keep_bgr(self):
        image = np.full((8, 12, 3), (10, 20, 30), dtype=np.uint8)
        original = image.copy()
        detector = Mock()
        detector.predict_batch.return_value = [
            [Detection((5, 1, 7, 6), 0.9, 0)],
            [Detection((1, 1, 3, 6), 0.8, 0), Detection((1, 1, 3, 6), 0.7, 1)],
        ]
        results = predict_sliced(detector, image, crop_config=CropConfig(8, 4, 0))
        self.assertEqual(len(results), 2)
        self.assertEqual({item.class_id for item in results}, {0, 1})
        self.assertTrue(all(item.bbox == (5, 1, 7, 6) for item in results))
        for crop in detector.predict_batch.call_args.args[0]:
            np.testing.assert_array_equal(crop, original[:, :8])
        np.testing.assert_array_equal(image, original)

    def test_mask_filters_inference_and_preserves_global_offsets(self):
        image = np.zeros((8, 24, 3), np.uint8)
        mask = np.zeros((8, 24), np.uint8)
        mask[2:6, 18:22] = 1
        detector = Mock()
        detector.predict_batch.return_value = [[Detection((1, 1, 4, 5), 0.9, 0)]]
        results = predict_sliced(
            detector,
            image,
            mask,
            crop_config=CropConfig(8, 8, 0, min_component_area_px=0),
        )
        self.assertEqual([item.bbox for item in results], [(17, 1, 20, 5)])
        self.assertEqual(len(detector.predict_batch.call_args.args[0]), 1)

    def test_padding_detections_are_clipped_or_removed(self):
        detector = Mock()
        detector.predict_batch.return_value = [
            [
                Detection((6, 4, 8, 8), 0.9, 0),
                Detection((-1, -1, 4, 2), 0.9, 0),
                Detection((4, 2, 7, 4), 0.9, 0),
            ]
        ]
        results = predict_sliced(
            detector, np.zeros((3, 5, 3), np.uint8), crop_config=CropConfig(8, 8, 0)
        )
        self.assertEqual(
            sorted(item.bbox for item in results), [(0, 0, 4, 2), (4, 2, 5, 3)]
        )

    def test_invalid_inference_parameters_and_batch_length_fail(self):
        image = np.zeros((8, 12, 3), np.uint8)
        for options in [
            {"batch_size": 0},
            {"confidence": -1},
            {"merge_threshold": 2},
        ]:
            with self.assertRaises(ValueError):
                predict_sliced(Mock(), image, **options)
        detector = Mock()
        detector.predict_batch.return_value = [[]]
        with self.assertRaises(ValueError):
            predict_sliced(detector, image, crop_config=CropConfig(8, 4, 0))

    def test_automatic_training_exports_rectangular_images_and_normalized_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            write_image(raw / "T01/detection/photo.png", np.zeros((6, 10, 3), np.uint8))
            metadata = root / "metadata.jsonl"
            metadata.write_text(
                json.dumps(
                    {
                        "file_name": "T01/detection/photo.png",
                        "tower_id": "T01",
                        "width": 10,
                        "height": 6,
                        "status": "reviewed",
                        "objects": {"bbox": [[2, 1, 4, 3]]},
                    }
                )
                + "\n"
            )
            data = prepare_crops(
                metadata,
                raw,
                root / "dataset",
                crop_config=CropConfig(None, None, 0),
                training_config=TrainingCropConfig(min_side=1),
                split_towers={"train": ["T01"], "val": [], "test": []},
            )
            image = next((data.parent / "images/train").glob("*.jpg"))
            self.assertEqual(read_image(image).shape[:2], (6, 10))
            label = next((data.parent / "labels/train").glob("*.txt")).read_text()
            np.testing.assert_allclose(
                list(map(float, label.split()[1:])), [0.4, 2.5 / 6, 0.4, 0.5], atol=1e-8
            )
            config = yaml.safe_load((data.parent / "metadata/crop.yaml").read_text())
            self.assertIsNone(config["crop"]["window"])
            row = next(
                csv.DictReader(
                    (data.parent / "metadata/crops.csv").read_text().splitlines()
                )
            )
            self.assertEqual((row["width"], row["height"]), ("10", "6"))

    def test_prediction_pipeline_exports_global_json_without_changing_original(self):
        detector = Mock()
        detector.predict_batch.return_value = [
            [Detection((5, 1, 7, 6), 0.9, 0)],
            [Detection((1, 1, 3, 6), 0.8, 0)],
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "source/T01/detection/photo.png"
            original = np.zeros((8, 12, 3), np.uint8)
            write_image(image, original)
            config = root / "crop.yaml"
            config.write_text("crop:\n  window: 8\n  stride: 4\n  dilate_px: 0\n")
            with patch("src.pipelines.predict.create_model", return_value=detector):
                output = predict_images(
                    "yolo-det",
                    "fake.pt",
                    root / "source",
                    root / "out",
                    8,
                    0.25,
                    crop_config=config,
                    device="cpu",
                )
            result = output / "T01/detection/photo.png"
            predictions = json.loads(result.with_suffix(".png.json").read_text())
            self.assertEqual(len(predictions), 1)
            self.assertEqual(predictions[0]["bbox"], [5, 1, 7, 6])
            self.assertTrue(read_image(result).any())
            np.testing.assert_array_equal(read_image(image), original)
            detector.predict.assert_not_called()
            self.assertEqual(detector.predict_batch.call_args.kwargs["device"], "cpu")

    def test_detection_cli_forwards_sahi_configuration(self):
        script = (
            Path(__file__).resolve().parents[1]
            / "scripts/pipelines/detection/predict.py"
        )
        argv = [
            str(script),
            "--source",
            "photo.jpg",
            "--weights",
            "best.pth",
            "--model-name",
            "rfdetr-det",
            "--config",
            "crop.yaml",
            "--masks",
            "masks",
            "--device",
            "mps",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch(
                "src.pipelines.predict.predict_images", return_value=Path("out")
            ) as predict,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            runpy.run_path(str(script), run_name="__main__")
        self.assertEqual(predict.call_args.kwargs["crop_config"], Path("crop.yaml"))
        self.assertEqual(predict.call_args.kwargs["masks_dir"], Path("masks"))
        self.assertEqual(predict.call_args.kwargs["model_name"], "rfdetr-det")


if __name__ == "__main__":
    unittest.main()
