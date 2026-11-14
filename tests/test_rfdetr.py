"""Pruebas de adaptación de RF-DETR sin descargar pesos ni usar GPU."""

import contextlib
import io
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from src.models import Detection
from src.models.detection.rfdetr import RFDETRDetector
from src.models.factory import create_model
from src.models.segmentation.rfdetr import RFDETRSegmenter
from src.pipelines.evaluate import evaluate_model
from src.pipelines.predict import predict_images
from src.utils.images import read_image, write_image


def detections(mask=None):
    return SimpleNamespace(
        xyxy=np.array([[2.5, 1.0, 9.0, 8.0]]),
        confidence=np.array([0.85]), class_id=np.array([0]), mask=mask,
    )


class RFDETRTests(unittest.TestCase):
    def setUp(self):
        self.api = Mock()
        for module in ("detection", "segmentation"):
            patcher = patch(f"src.models.{module}.rfdetr.rfdetr", self.api)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.detector = RFDETRDetector()
        self.segmenter = RFDETRSegmenter()
        self.image = np.full((12, 16, 3), (10, 20, 30), dtype=np.uint8)

    def test_variants_and_checkpoints_use_native_constructors(self):
        self.api.RFDETRMedium.assert_called_once_with()
        self.api.RFDETRSegMedium.assert_called_once_with()
        RFDETRDetector(Path("weights/best.pth"), device="cpu")
        self.api.RFDETR.from_checkpoint.assert_called_once_with(
            "weights/best.pth", device="cpu",
        )

    def test_factory_selects_variant_and_initial_device(self):
        create_model("rfdetr-det", "rfdetr-small", device="0")
        self.api.RFDETRSmall.assert_called_once_with(device="cuda:0")
        create_model("rfdetr-segmenter", "rfdetr-seg-large", device="cpu")
        self.api.RFDETRSegLarge.assert_called_once_with(device="cpu")

    def test_training_forwards_native_options_without_modifying_config(self):
        config = {"data": "dataset/data.yaml", "output_dir": "run",
                  "batch_size": 2, "epochs": 1, "resolution": 1024}
        original = config.copy()
        for adapter in (self.detector, self.segmenter):
            best = adapter.train(config, device="0")
            self.assertEqual(best, Path("run/checkpoint_best_total.pth"))
            adapter.model.train.assert_called_once_with(
                dataset_dir="dataset", output_dir="run", batch_size=2,
                epochs=1, resolution=1024, device="cuda:0",
            )
        self.assertEqual(config, original)

    def test_detection_batch_preserves_pixels_and_output_coordinates(self):
        original = self.image.copy()
        self.detector.model.predict.return_value = [detections(), detections()]
        result = self.detector.predict_batch([self.image, self.image], 0.3, imgsz=1024)
        args, kwargs = self.detector.model.predict.call_args
        np.testing.assert_array_equal(args[0][0], self.image[:, :, ::-1])
        np.testing.assert_array_equal(self.image, original)
        self.assertEqual(kwargs, {"threshold": 0.3, "shape": (1024, 1024)})
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0][0].bbox, (2.5, 1.0, 9.0, 8.0))
        self.assertEqual(self.detector.predict_batch([], 0.3), [])

    def test_segmentation_converts_every_disconnected_component(self):
        mask = np.zeros((1, 12, 16), dtype=bool)
        mask[0, 1:4, 2:6] = True
        mask[0, 7:10, 11:15] = True
        self.segmenter.model.predict.return_value = detections(mask)
        results = self.segmenter.predict(self.image, 0.3, shape=(1008, 1008))
        self.assertEqual(len(results), 2)
        reconstructed = np.zeros(mask.shape[1:], dtype=np.uint8)
        for result in results:
            self.assertEqual(result.class_id, 0)
            self.assertEqual(result.confidence, 0.85)
            cv2.fillPoly(
                reconstructed, [np.asarray(result.polygon, dtype=np.int32)], 1,
            )
        np.testing.assert_array_equal(reconstructed, mask[0])
        self.segmenter.model.predict.return_value = detections()
        self.assertEqual(self.segmenter.predict(self.image, 0.3), [])

    def test_evaluation_uses_box_or_mask_metrics_as_appropriate(self):
        metrics = {"val/precision": 0.8, "val/recall": 0.7,
                   "val/mAP_50": 0.9, "val/mAP_50_95": 0.6,
                   "val/segm_mAP_50": 0.75, "val/segm_mAP_50_95": 0.5}
        for adapter, expected in ((self.detector, 0.9), (self.segmenter, 0.75)):
            adapter.model.evaluate.return_value = metrics
            result = adapter.evaluate("dataset/data.yaml", "val", resolution=1008)
            self.assertEqual(result["map50"], expected)
            adapter.model.evaluate.assert_called_once_with(
                dataset_dir="dataset", split="val", resolution=1008,
            )

    def test_evaluation_pipeline_translates_size_and_cuda_device(self):
        metrics = {"test/precision": 0.8, "test/recall": 0.7,
                   "test/mAP_50": 0.9, "test/mAP_50_95": 0.6,
                   "test/segm_mAP_50": 0.75, "test/segm_mAP_50_95": 0.5}
        for adapter, model_name, size in (
            (self.detector, "rfdetr-det", 1024),
            (self.segmenter, "rfdetr-seg", 1008),
        ):
            adapter.model.evaluate.return_value = metrics
            with patch("src.pipelines.evaluate.create_model", return_value=adapter):
                result = evaluate_model(
                    model_name, "best.pth", Path("dataset/data.yaml"), "test", size, "0"
                )
            self.assertEqual(result["precision"], 0.8)
            adapter.model.evaluate.assert_called_once_with(
                dataset_dir="dataset", split="test", resolution=size, device="cuda:0",
            )

    def test_prediction_pipeline_writes_boxes_masks_and_empty_results(self):
        mask = np.zeros((1, 12, 16), dtype=bool)
        mask[0, 1:9, 2:12] = True
        empty = SimpleNamespace(xyxy=[], confidence=[], class_id=[])
        for adapter, model_name, response, has_predictions in (
            (self.detector, "rfdetr-det", [detections()], True),
            (self.segmenter, "rfdetr-seg", detections(mask), True),
            (self.detector, "rfdetr-det", [empty], False),
            (self.segmenter, "rfdetr-seg", detections(), False),
        ):
            adapter.model.predict.reset_mock()
            adapter.model.predict.return_value = response
            with tempfile.TemporaryDirectory() as directory:
                source = Path(directory) / "source"
                image = source / "nested/photo.png"
                write_image(image, np.zeros((12, 16, 3), dtype=np.uint8))
                output = source / "predictions"
                # Un resultado anterior dentro del origen no debe procesarse de nuevo.
                write_image(output / "old.png", self.image)
                with patch("src.pipelines.predict.create_model", return_value=adapter) as factory:
                    result = predict_images(
                        model_name, "best.pth", source, output, 1008, 0.3, device="cpu"
                    )
                factory.assert_called_once_with(model_name, "best.pth", device="cpu")
                adapter.model.predict.assert_called_once()
                self.assertEqual(
                    adapter.model.predict.call_args.kwargs,
                    {"threshold": 0.3, "shape": (1008, 1008)},
                )
                saved = read_image(result / "nested/photo.png")
                self.assertEqual(saved.shape, (12, 16, 3))
                self.assertEqual(bool(saved.any()), has_predictions)
                self.assertFalse(read_image(image).any())

    def test_segmentation_cli_selects_model_weights_resolution_and_device(self):
        script = Path(__file__).resolve().parents[1] / "scripts/pipelines/segmentation/predict.py"
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "photo.png"
            write_image(image, self.image)
            for name, extra, weights, size in (
                ("yolo-seg", [], None, 1024),
                ("rfdetr-seg", [], "rfdetr-seg-medium", 1008),
                ("rfdetr-seg", ["--weights", "best.pth", "--imgsz", "504"], "best.pth", 504),
            ):
                argv = [str(script), "--image", str(image), "--model-name", name,
                        "--device", "mps", *extra]
                with patch.object(sys, "argv", argv), patch(
                    "src.pipelines.predict.predict_images", return_value=Path(directory)
                ) as predict, contextlib.redirect_stdout(io.StringIO()):
                    runpy.run_path(str(script), run_name="__main__")
                kwargs = predict.call_args.kwargs
                self.assertEqual(kwargs["model_name"], name)
                self.assertEqual(kwargs["imgsz"], size)
                self.assertEqual(kwargs["device"], "mps")
                if weights is not None:
                    self.assertEqual(kwargs["weights"], weights)

    def test_yolo_prediction_still_receives_device_and_writes_results(self):
        model = Mock()
        model.predict.return_value = [Detection((2, 2, 9, 8), 0.85, 0)]
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "photo.png"
            write_image(image, np.zeros((12, 16, 3), dtype=np.uint8))
            output = Path(directory) / "output"
            with patch("src.pipelines.predict.create_model", return_value=model):
                predict_images("yolo-det", "best.pt", image, output, 1024, 0.3,
                               crop_config=None)
            self.assertEqual(
                model.predict.call_args.kwargs.keys(),
                {"image", "confidence", "imgsz", "device"},
            )
            self.assertEqual(model.predict.call_args.kwargs["device"], "cpu")
            self.assertTrue(read_image(output / "photo.png").any())

    def test_saved_checkpoint_contains_current_weights_and_architecture(self):
        for adapter in (self.detector, self.segmenter):
            adapter.model.model.model = torch.nn.Linear(2, 1)
            adapter.model.model.args = SimpleNamespace(num_classes=1)
            adapter.model.class_names = ["target"]
            adapter.model.model_config.model_dump.return_value = {"resolution": 1024}
            with tempfile.TemporaryDirectory() as directory:
                adapter.save_weights(directory, "best.pth")
                checkpoint = torch.load(Path(directory) / "best.pth", weights_only=True)
            self.assertEqual(checkpoint["args"]["class_names"], ["target"])
            self.assertEqual(checkpoint["model_config"], {"resolution": 1024})
            torch.testing.assert_close(
                checkpoint["model"]["weight"], adapter.model.model.model.weight,
            )


if __name__ == "__main__":
    unittest.main()
