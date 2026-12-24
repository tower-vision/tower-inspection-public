"""Casos pequeños e independientes del dataset para evaluación 2D y geometría."""

import unittest
from types import SimpleNamespace

import numpy as np

from src.fusion.geometry import apply_frame, camera_center, scale_xy_to_camera
from src.utils.points import match_points


class MatchingTests(unittest.TestCase):
    def test_duplicate_detections_count_once(self):
        result = match_points([[2, 0], [0, 0]], [[0, 0]], radius=2)
        self.assertEqual(result, {"tp": 1, "fp": 1, "fn": 0, "pairs": [(1, 0, 0)]})

    def test_global_matching_preserves_two_hits_at_radius_boundary(self):
        # La segunda predicción solo alcanza la primera referencia.
        result = match_points([[1, 0], [-2, 0]], [[0, 0], [3, 0]], radius=2)
        self.assertEqual(result["pairs"], [(0, 1, 2), (1, 0, 2)])

    def test_no_predictions(self):
        result = match_points([], [[3, 1]], radius=20)
        self.assertEqual(result, {"tp": 0, "fp": 0, "fn": 1, "pairs": []})

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            match_points([[np.nan, 0]], [], radius=20)
        with self.assertRaises(ValueError):
            match_points([], [], radius=0)


class ProjectionTests(unittest.TestCase):
    def test_photo_pixels_scale_with_camera(self):
        camera = SimpleNamespace(width=2048, height=1536)
        px = scale_xy_to_camera([[200, 90]], (4096, 3072), camera)
        np.testing.assert_allclose(px, [[100, 45]])
        with self.assertRaises(ValueError):
            scale_xy_to_camera([[200, 90]], (4096, 4096), camera)

    def test_camera_center_maps_to_origin(self):
        pose = np.array([[0, -1, 0, 2], [1, 0, 0, 5], [0, 0, 1, -1], [0, 0, 0, 1]])
        center = camera_center(pose[:3, :3], pose[:3, 3])
        np.testing.assert_allclose(apply_frame(pose, center), [[0, 0, 0]])
