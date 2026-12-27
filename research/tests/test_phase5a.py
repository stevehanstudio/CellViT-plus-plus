#!/usr/bin/env python3
"""Unit tests for Phase 5A coordinate, morphology and correspondence helpers."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "scripts"))
sys.path.insert(0, str(ROOT))

from phase5a_common import load_json, prediction_paths, load_config
from phase5a_geometry import (
    axial_delta_deg,
    axial_mean_deg,
    polygon_morphology,
    px_to_um,
    qupath_um_to_px,
    um_to_px,
)


def circle_contour(radius=10.0, n=64, cx=0.0, cy=0.0):
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + radius * np.cos(theta), cy + radius * np.sin(theta)], axis=1)


def ellipse_contour(a=20.0, b=5.0, angle_deg=30.0, n=128):
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xy = np.stack([a * np.cos(theta), b * np.sin(theta)], axis=1)
    rot = np.deg2rad(angle_deg)
    matrix = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    return xy @ matrix.T


class CoordinateTests(unittest.TestCase):
    def test_um_px_roundtrip(self):
        mpp = 0.2498
        self.assertEqual(um_to_px(1000.0, mpp), 4003)
        self.assertAlmostEqual(px_to_um(4003, mpp), 4003 * mpp)
        self.assertAlmostEqual(px_to_um(um_to_px(250.0, mpp), mpp), 250.0, delta=mpp)

    def test_qupath_cursor_conversion(self):
        x_px, y_px = qupath_um_to_px(5260.0, 2605.0, 0.2498, 0.2498)
        self.assertAlmostEqual(x_px, 5260.0 / 0.2498)
        self.assertAlmostEqual(y_px, 2605.0 / 0.2498)
        self.assertTrue(0 <= x_px < 32671)
        self.assertTrue(0 <= y_px < 47076)


class MorphologyTests(unittest.TestCase):
    def test_circle_metrics(self):
        mpp = 0.25
        metrics = polygon_morphology(circle_contour(radius=10.0, n=128), mpp)
        self.assertTrue(metrics["valid"])
        expected_area = math.pi * (10.0 * mpp) ** 2
        self.assertAlmostEqual(metrics["area_um2"], expected_area, delta=0.15)
        self.assertAlmostEqual(metrics["circularity"], 1.0, delta=0.05)
        self.assertLess(metrics["eccentricity"], 0.20)
        self.assertAlmostEqual(metrics["aspect_ratio"], 1.0, delta=0.05)

    def test_ellipse_orientation_and_axes(self):
        metrics = polygon_morphology(ellipse_contour(a=20.0, b=5.0, angle_deg=30.0), 1.0)
        self.assertTrue(metrics["valid"])
        self.assertGreater(metrics["eccentricity"], 0.9)
        self.assertGreater(metrics["major_axis_um"], metrics["minor_axis_um"])
        self.assertLess(axial_delta_deg(metrics["orientation_deg"], 30.0), 5.0)

    def test_axial_periodicity(self):
        self.assertAlmostEqual(axial_delta_deg(10.0, 170.0), 20.0)
        self.assertAlmostEqual(axial_delta_deg(5.0, 185.0), 0.0)
        mean, resultant = axial_mean_deg([0.0, 180.0, 2.0, 178.0])
        self.assertLess(axial_delta_deg(mean, 0.0), 3.0)
        self.assertGreater(resultant, 0.95)

    def test_invalid_bowtie(self):
        bowtie = [(0, 0), (1, 1), (0, 1), (1, 0), (0, 0)]
        metrics = polygon_morphology(bowtie, 0.25)
        self.assertFalse(metrics["valid"])
        self.assertIsNotNone(metrics["invalid_reason"])


class CorrespondenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = load_config()
        paths = prediction_paths(cfg)
        cls.det = load_json(paths["detection_json"])
        cls.seg = load_json(paths["cells_json"])
        from cellvit.data.dataclass.cell_graph import CellGraphDataWSI

        with torch.serialization.safe_globals([CellGraphDataWSI]):
            cls.graph = torch.load(paths["graph"], map_location="cpu")

    def test_counts_and_alignment(self):
        self.assertEqual(len(self.det["cells"]), 37933)
        self.assertEqual(len(self.seg["cells"]), 37933)
        self.assertEqual(tuple(self.graph.x.shape), (37933, 1280))
        det_xy = np.array([cell["centroid"] for cell in self.det["cells"]], dtype=float)
        seg_xy = np.array([cell["centroid"] for cell in self.seg["cells"]], dtype=float)
        self.assertEqual(float(np.max(np.abs(det_xy - seg_xy))), 0.0)
        self.assertTrue(all(a["type"] == b["type"] for a, b in zip(self.det["cells"], self.seg["cells"])))

    def test_object_to_embedding_correspondence(self):
        self.assertTrue(hasattr(self.graph, "positions"))
        positions = self.graph.positions.detach().cpu().numpy()
        seg_xy = np.array([cell["centroid"] for cell in self.seg["cells"]], dtype=float)
        self.assertEqual(positions.shape, (37933, 2))
        self.assertEqual(float(np.max(np.abs(positions - seg_xy))), 0.0)
        self.assertTrue(bool(torch.isfinite(self.graph.x).all()))
        self.assertEqual(int((self.graph.x.abs().sum(dim=1) > 0).sum()), 37933)

    def test_centroids_inside_slide(self):
        xy = np.array([cell["centroid"] for cell in self.seg["cells"]], dtype=float)
        self.assertTrue(np.all(xy[:, 0] >= 0) and np.all(xy[:, 0] < 32671))
        self.assertTrue(np.all(xy[:, 1] >= 0) and np.all(xy[:, 1] < 47076))


if __name__ == "__main__":
    unittest.main()
