"""Casos geométricos y del pipeline con imágenes sintéticas, sin pesos ni red."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.cropping import CropConfig, Cropper
from src.cropping.geometry import (
    cut_window, grid_windows, make_window, transform_box,
)
from src.cropping.inference import predict_sliced
from src.cropping.labels import (
    TrainingCropConfig, extra_windows_for_uncovered, load_annotations,
    select_records, window_labels,
)
from src.cropping.structure import filter_small_components, load_structure_mask
from src.models.detection.base import Detection
from src.pipelines.prepare_crops import prepare_crops
from src.pipelines.prepare_detection import prepare_detection
from src.pipelines.run_experiment import run_experiment
from src.utils.images import write_image


class GeometryTests(unittest.TestCase):
    def test_grid_covers_every_pixel_without_duplicates(self):
        for width, height in [(3, 2), (8, 8), (9, 13), (25, 19), (32, 5)]:
            coverage = np.zeros((height, width), dtype=int)
            windows = grid_windows(width, height, window=8, stride=6)
            self.assertEqual(len(windows), len({(w.x0, w.y0) for w in windows}))
            for w in windows:
                coverage[w.y0:w.y0+w.height, w.x0:w.x0+w.width] += 1
            self.assertTrue((coverage > 0).all())
            self.assertEqual(max(w.x0+w.width for w in windows), width)
            self.assertEqual(max(w.y0+w.height for w in windows), height)

    def test_invalid_configuration_cannot_leave_holes(self):
        for values in [dict(stride=1025), dict(window=0), dict(dilate_px=-1), dict(stride=1.5),
                       dict(min_component_area_px=-1), dict(min_component_area_px=True)]:
            with self.assertRaises(ValueError):
                CropConfig(**{**dict(window=1024, stride=768, dilate_px=16), **values})

    def test_crop_preserves_pixels_and_pads_only_right_and_bottom(self):
        image = np.arange(3*5*3, dtype=np.uint8).reshape(3, 5, 3)
        w = make_window(0, 0, 5, 3, 8)
        result = cut_window(image, w)
        np.testing.assert_array_equal(result[:3, :5], image)
        self.assertEqual(result.shape, (8, 8, 3))
        self.assertTrue((result[3:] == 114).all())
        self.assertTrue((result[:, 5:] == 114).all())

    def test_eight_thousand_pixel_image_is_not_rescaled(self):
        image = np.zeros((32, 8192, 3), np.uint8)
        image[:, 7500] = 255
        cropper = Cropper()
        plan = cropper.plan(image.shape[:2])
        last = plan.windows[-1]
        self.assertEqual(last.x0, 8192-1024)
        crop = cropper.extract(image, last)
        self.assertTrue((crop[:32, 7500-last.x0] == 255).all())
        self.assertTrue((crop[32:] == 114).all())


    def test_boxes_are_transformed_to_crop_coordinates(self):
        w = make_window(8, 4, 30, 20, 12)
        box = (10, 6, 17, 12)
        transformed = transform_box(box, w)
        self.assertEqual(transformed[4], "full")
        self.assertEqual(transformed[:4], (2, 2, 9, 8))
        self.assertEqual(transform_box((18, 5, 26, 13), w, 0.5, 1)[4], "reject")
        self.assertEqual(transform_box((16, 5, 24, 13), w, 0.5, 1)[4], "truncated")
        self.assertIsNone(transform_box((20, 5, 26, 13), w))


    def test_missing_and_empty_mask_use_full_grid(self):
        cropper = Cropper(CropConfig(8, 6, 0))
        for mask, status in [(None, "missing"), (np.zeros((13, 19), np.uint8), "empty")]:
            plan = cropper.plan((13, 19), mask)
            self.assertEqual(plan.mask_status, status)
            self.assertEqual(len(plan.windows), plan.total_windows)

    def test_structure_only_filters_windows_without_changing_rgb(self):
        image = np.full((8, 16, 3), 77, dtype=np.uint8)
        mask = np.zeros((8, 16), np.uint8)
        mask[2, 2] = 255
        cropper = Cropper(CropConfig(8, 8, 0, min_component_area_px=0))
        plan = cropper.plan(image.shape[:2], mask)
        self.assertEqual(len(plan.windows), 1)
        self.assertTrue((cropper.extract(image, plan.windows[0]) == 77).all())

    def test_mask_margin_and_lower_resolution(self):
        mask = np.zeros((4, 8), np.uint8)
        mask[1, 3] = 1
        self.assertEqual(len(Cropper(CropConfig(8, 8, 0, min_component_area_px=0)).plan((8, 16), mask).windows), 1)
        self.assertEqual(len(Cropper(CropConfig(8, 8, 1, min_component_area_px=0)).plan((8, 16), mask).windows), 2)
        with self.assertRaises(ValueError):
            Cropper().plan((80, 160), np.ones((20, 20), np.uint8))
        with self.assertRaises(ValueError):
            Cropper().plan((8, 16), np.full((8, 16), np.nan))

    def test_partial_labels_are_explicit(self):
        w = make_window(0, 0, 16, 8, 8)
        boxes = [(6, 1, 16, 7)]
        labels, _, _, rejected = window_labels(boxes, w, min_area_keep=.5, min_side=1)
        self.assertEqual(labels, [])
        self.assertEqual(rejected, 1)
        labels = window_labels(boxes, w, min_side=1, include_partial=True)[0]
        self.assertEqual(len(labels), 1)
        np.testing.assert_allclose([float(x) for x in labels[0].split()[1:]], [.875, .5, .25, .75])

    def test_extra_window_recovers_damage_split_between_tiles(self):
        boxes = [(6, 1, 10, 7)]
        windows = grid_windows(16, 8, 8, 8)
        cfg = TrainingCropConfig(min_area_keep=.75, min_side=1)
        extra = extra_windows_for_uncovered(boxes, windows, 16, 8, 8, cfg)
        self.assertEqual(len(extra), 1)
        self.assertEqual(transform_box(boxes[0], extra[0])[4], "full")




class StructureMaskTests(unittest.TestCase):
    def test_removes_noise_and_preserves_separate_regions_at_threshold(self):
        mask = np.zeros((30, 60), np.uint8)
        mask[2:12, 2:12] = 255  # 100 píxeles: se conserva en el límite.
        mask[2:17, 20:30] = 255  # Otro componente válido, separado.
        mask[20:23, 50:53] = 255  # Outlier de 9 píxeles.
        original = mask.copy()
        result = filter_small_components(mask)
        expected = (mask > 0).astype(np.uint8)
        expected[20:23, 50:53] = 0
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(mask, original)
        self.assertEqual(result.dtype, np.uint8)

    def test_diagonal_pixels_are_connected(self):
        np.testing.assert_array_equal(
            filter_small_components(np.eye(3, dtype=np.uint8), min_area_px=3),
            np.eye(3, dtype=np.uint8),
        )

    def test_empty_all_foreground_and_disabled_filter(self):
        self.assertFalse(filter_small_components(np.zeros((20, 20), np.uint8)).any())
        self.assertTrue(filter_small_components(np.ones((10, 10), np.uint8)).all())
        mask = np.eye(3, dtype=np.uint8) * 255
        np.testing.assert_array_equal(filter_small_components(mask, 0), mask > 0)
        self.assertFalse(filter_small_components(mask, 4).any())

    def test_invalid_masks_and_thresholds_fail(self):
        for value in [-1, 1.5, True]:
            with self.assertRaises(ValueError):
                filter_small_components(np.ones((3, 3)), value)
        for mask in [np.zeros((0, 3)), np.zeros((3, 3, 1)), np.full((3, 3), np.nan)]:
            with self.assertRaises(ValueError):
                filter_small_components(mask)

    def test_cropper_filters_before_dilation(self):
        mask = np.zeros((32, 64), np.uint8)
        mask[10:20, 5:15] = 1
        mask[15, 48] = 1
        cropper = Cropper(CropConfig(32, 32, 8))
        plan = cropper.plan(mask.shape, mask)
        self.assertEqual([w.x0 for w in plan.windows], [0])
        self.assertEqual(plan.mask_status, "ok")

    def test_filtered_empty_mask_uses_full_grid(self):
        mask = np.zeros((32, 64), np.uint8)
        mask[15, 10] = 1
        plan = Cropper(CropConfig(32, 32, 0)).plan(mask.shape, mask)
        self.assertEqual(plan.mask_status, "empty")
        self.assertEqual(len(plan.windows), plan.total_windows)

    def test_threshold_is_measured_after_resizing_to_original_resolution(self):
        mask = np.zeros((16, 32), np.uint8)
        mask[2:7, 2:7] = 1  # 25 píxeles -> 100 a resolución original.
        mask[8, 24] = 1
        plan = Cropper(CropConfig(32, 32, 0)).plan((32, 64), mask)
        self.assertEqual([w.x0 for w in plan.windows], [0])


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw, self.masks = self.root / "raw", self.root / "masks"
        self.raw.mkdir()
        self.metadata, self.review = self.root / "metadata.jsonl", self.root / "review.json"
        self.records, self.reviews = [], []
        self.splits = dict(train=["T01"], val=["T05"], test=["T02"])
        self.config = CropConfig(8, 8, 0)

    def add_photo(self, tower, name="photo.png", boxes=None, status="reviewed", shape=(8, 16)):
        relative = Path(tower) / "detection" / name
        image = np.full((*shape, 3), 90, np.uint8)
        write_image(self.raw / relative, image)
        self.records.append(dict(file_name=str(relative), tower_id=tower, width=shape[1],
                                 height=shape[0], objects=dict(bbox=boxes or [])))
        self.reviews.append(dict(file_name=str(relative), tower_id=tower, status=status))
        self.metadata.write_text("".join(json.dumps(r)+"\n" for r in self.records))
        self.review.write_text(json.dumps(dict(version=1, records=self.reviews)))
        return relative

    def prepare(self, output="out", **kwargs):
        return prepare_crops(
            self.metadata, self.raw, self.root / output, review_path=self.review,
            masks_dir=self.masks, crop_config=self.config,
            training_config=TrainingCropConfig(min_side=1, add_cover_windows=False),
            split_towers=self.splits, **kwargs,
        )

    def test_full_pipeline_splits_labels_and_no_overwrite(self):
        self.add_photo("T01", boxes=[[1, 1, 3, 4]])
        self.add_photo("T05", boxes=[[6, 1, 10, 6]])
        self.add_photo("T02", boxes=[])
        self.add_photo("T01", name="pending.png", status="pending")
        self.add_photo("T06")
        data = self.prepare()
        meta = data.parent / "metadata"
        rows = list(csv.DictReader((meta / "crops.csv").read_text().splitlines()))
        partial = next(r for r in rows if r["split"] == "val" and r["crop_id"].endswith("_x0_y0"))
        self.assertEqual(partial["kept"], "True")
        label = data.parent / "labels/val" / (partial["crop_id"]+".txt")
        self.assertTrue(label.read_text().strip())
        with self.assertRaises(FileExistsError):
            self.prepare()


    def test_partial_training_window_is_never_exported_as_background(self):
        self.add_photo("T01", boxes=[[6, 1, 10, 6]])
        data = self.prepare()
        rows = list(csv.DictReader((data.parent / "metadata/crops.csv").read_text().splitlines()))
        rejected = next(r for r in rows if r["crop_id"].endswith("_x0_y0"))
        self.assertEqual(rejected["drop_reason"], "partial_box_rejected")
        self.assertFalse((data.parent / "images/train" / (rejected["crop_id"]+".jpg")).exists())

    def test_negative_sampling_is_reproducible(self):
        self.config = CropConfig(8, 6, 0)
        self.add_photo("T01", shape=(32, 32))
        first, second = self.prepare("first"), self.prepare("second")
        self.assertEqual((first.parent / "metadata/crops.csv").read_text(),
                         (second.parent / "metadata/crops.csv").read_text())
        self.assertEqual(len(list((first.parent / "images/train").glob("*.jpg"))), 2)

    def test_bad_image_fails_visibly_instead_of_completing_partial_dataset(self):
        relative = self.add_photo("T01")
        (self.raw / relative).unlink()
        with self.assertRaises(OSError):
            self.prepare()
        self.assertFalse((self.root / "out/data.yaml").exists())

    def test_masks_resolve_by_tower_and_corruption_is_not_silent(self):
        relative = self.add_photo("T01")
        write_image(self.masks / "T02" / (relative.name+".png"), np.ones((8, 16), np.uint8))
        self.assertIsNone(load_structure_mask(relative, self.masks, "T01"))
        path = self.masks / "T01" / (relative.name+".png")
        path.parent.mkdir(parents=True)
        path.write_text("not a PNG")
        with self.assertRaises(ValueError):
            load_structure_mask(relative, self.masks, "T01")

    def test_review_context_is_required_and_duplicate_towers_fail(self):
        self.add_photo("T01")
        ann = load_annotations(self.metadata)
        selected, _ = select_records(ann, self.splits)
        self.assertEqual(selected, [])
        with self.assertRaises(ValueError):
            select_records(ann, dict(train=["T01"], val=["T01"], test=[]))

    def test_derived_photo_excluded_only_with_reviewed_parent_in_same_tower(self):
        self.add_photo("T01", "parent.JPG")
        self.add_photo("T01", "camera_crop__parent__bbox0.png")
        self.add_photo("T05", "camera_crop__parent__bbox0.png")
        selected, skipped = select_records(load_annotations(self.metadata, self.review), self.splits)
        self.assertEqual(len(selected), 2)
        self.assertEqual(skipped[0]["reason"], "reviewed_parent")

    def test_invalid_boxes_rejected(self):
        self.add_photo("T01", boxes=[[0, 0, float("nan"), 2]])
        with self.assertRaises(ValueError):
            load_annotations(self.metadata, self.review)

    def test_full_image_reference_uses_same_review_and_tower_selection(self):
        relative = self.add_photo("T01", boxes=[[1, 1, 3, 4]])
        self.add_photo("T05", status="pending")
        excluded = self.add_photo("T06")
        (self.raw / excluded).unlink()
        data = prepare_detection(self.metadata, self.raw, self.root / "reference", review_path=self.review)
        source = self.raw / relative
        exported = data.parent / "images/train" / relative
        self.assertEqual(source.read_bytes(), exported.read_bytes())
        self.assertEqual(len(list((data.parent / "images").rglob("*.png"))), 1)

    def test_run_experiment_trains_on_crops(self):
        self.add_photo("T01", boxes=[[1, 1, 3, 4]])
        self.add_photo("T05", boxes=[[1, 1, 3, 4]])
        data = self.prepare()
        config_path = self.root / "crop.yaml"
        config_path.write_text("crop:\n  window: 8\n  stride: 8\n  dilate_px: 0\n")
        # La resolución del detector puede diferir de la ventana SAHI.
        config = dict(task="detection", cropping=str(config_path), imgsz=16)
        with patch("src.pipelines.run_experiment.prepare_crops_from_config", return_value=data) as prepare, \
             patch("src.pipelines.run_experiment.train", return_value=Path("best.pt")) as train:
            best = run_experiment("yolo-det", "fake.pt", self.raw, data.parent, config, "cpu")
        self.assertEqual(best, Path("best.pt"))
        prepare.assert_called_once()
        self.assertNotIn("cropping", train.call_args.kwargs["config"])
        self.assertEqual(train.call_args.kwargs["config"]["imgsz"], 16)
        self.assertEqual(config["cropping"], str(config_path))

    def test_image_write_failure_is_checked(self):
        with patch("cv2.imwrite", return_value=False), self.assertRaises(OSError):
            write_image(self.root / "image.jpg", np.zeros((3, 3, 3), np.uint8))



class CropPipelineTests(unittest.TestCase):
    def test_default_parameters_are_loaded_from_yaml(self):
        from src.cropping.cropper import DEFAULT_CONFIG
        from src.utils.config import load_config
        self.assertEqual(Cropper().config, CropConfig(**load_config(DEFAULT_CONFIG)["crop"]))

    def test_segmented_crops_return_global_boxes_and_stream_batches(self):
        from src.cropping.structure import mask_from_polygons
        image = np.zeros((8, 24, 3), np.uint8)
        mask = mask_from_polygons([[(1, 1), (22, 1), (22, 6), (1, 6)]], (8, 24))

        class Detector:
            sizes = []
            def predict_batch(self, images, confidence, **options):
                self.sizes.append(len(images))
                self.imgsz = options["imgsz"]
                return [[Detection((1, 1, 4, 5), .9, 0)] for _ in images]

        detector = Detector()
        results = predict_sliced(
            detector, image, mask, crop_config=CropConfig(8, 8, 0), batch_size=2
        )
        self.assertEqual(detector.sizes, [2, 1])
        self.assertEqual(detector.imgsz, 8)
        self.assertEqual(len(results), 3)
        self.assertEqual(
            sorted(item.bbox for item in results),
            [(1, 1, 4, 5), (9, 1, 12, 5), (17, 1, 20, 5)],
        )

    def test_empty_detections_return_empty_list(self):
        class Detector:
            def predict_batch(self, *args, **kwargs):
                return [[]]
        self.assertEqual(predict_sliced(Detector(), np.zeros((8, 8, 3), np.uint8)), [])


if __name__ == "__main__":
    unittest.main()
