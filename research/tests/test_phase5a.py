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
from orientation_measure import (
    ellipse_contour as oriented_ellipse,
    measure_fiber_angle,
    measure_nuclear_angle,
    synthetic_fiber_image,
)
from phase5a_geometry import (
    axial_delta_deg,
    axial_mean_deg,
    polygon_morphology,
    px_to_um,
    qupath_um_to_px,
    um_to_px,
)
from spatial_cluster import dbscan_labels, neighborhood_counts_excluding_self
from accessible_figures import density_grid
from viz_palette import load_palette, parse_color, simulate_vision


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


class OrientationPipelineTests(unittest.TestCase):
    ANGLES = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0, 120.0, 150.0]

    def test_synthetic_fiber_and_nuclear_orientations(self):
        rows = []
        for angle in self.ANGLES:
            fiber = measure_fiber_angle(synthetic_fiber_image(angle), sigma=2.0)
            nuclear = measure_nuclear_angle(oriented_ellipse(angle), mpp=1.0)
            fiber_delta = axial_delta_deg(fiber, angle)
            nuclear_delta = axial_delta_deg(nuclear, angle)
            rows.append((angle, fiber, nuclear, fiber_delta, nuclear_delta))
            self.assertLess(nuclear_delta, 1.0, msg=f"nuclear {angle}: {nuclear}")
            self.assertLess(fiber_delta, 2.0, msg=f"fiber {angle}: {fiber}")
        self.rows = rows

    def test_parallel_perpendicular_and_oblique_pipeline(self):
        for angle in self.ANGLES:
            image = synthetic_fiber_image(angle)
            fiber = measure_fiber_angle(image, sigma=2.0)
            parallel = measure_nuclear_angle(oriented_ellipse(angle))
            perpendicular = measure_nuclear_angle(oriented_ellipse((angle + 90.0) % 180.0))
            oblique = measure_nuclear_angle(oriented_ellipse((angle + 30.0) % 180.0))
            self.assertLess(axial_delta_deg(parallel, fiber), 3.0)
            self.assertGreater(axial_delta_deg(perpendicular, fiber), 85.0)
            self.assertLess(abs(axial_delta_deg(oblique, fiber) - 30.0), 3.0)

    def test_wraparound_near_0_and_180(self):
        fiber = measure_fiber_angle(synthetic_fiber_image(5.0), sigma=2.0)
        nuclear = measure_nuclear_angle(oriented_ellipse(175.0))
        self.assertLess(axial_delta_deg(fiber, 5.0), 2.0)
        self.assertLess(axial_delta_deg(nuclear, 175.0), 1.0)
        self.assertLess(abs(axial_delta_deg(nuclear, fiber) - 10.0), 3.0)
        self.assertAlmostEqual(axial_delta_deg(2.0, 178.0), 4.0)


class SpatialClusterTests(unittest.TestCase):
    def test_dbscan_and_neighbor_counts_exclude_self(self):
        points = np.array(
            [
                [0.0, 0.0],
                [10.0, 0.0],
                [20.0, 0.0],
                [200.0, 200.0],
            ]
        )
        labels = dbscan_labels(points, eps=15.0, min_samples=3)
        self.assertEqual(int(np.sum(labels >= 0)), 3)
        self.assertEqual(int(labels[3]), -1)
        counts = neighborhood_counts_excluding_self(points, radius=15.0)
        self.assertEqual(list(counts), [1, 2, 1, 0])


class AccessibleVisualizationTests(unittest.TestCase):
    def test_palette_defaults_and_draw_order(self):
        palette = load_palette()
        expected = {
            "Connective": ("#0072B2", "circle"),
            "Inflammatory": ("#E69F00", "triangle"),
            "Neoplastic": ("#CC79A7", "diamond"),
            "Epithelial": ("#56B4E9", "square"),
            "Dead": ("#555555", "x"),
        }
        for name, (color, marker) in expected.items():
            self.assertEqual(palette.hex(name), color)
            self.assertEqual(palette.classes[name]["marker"], marker)
        self.assertEqual(palette.draw_order()[-1], "Neoplastic")
        neo = palette.classes["Neoplastic"]
        self.assertGreater(neo["size_px"], palette.classes["Connective"]["size_px"])
        self.assertIsNotNone(neo["edge_color"])

    def test_palette_overrides_and_validation(self):
        base = load_palette()
        scaled = load_palette(overrides={"marker_scale": 2.0, "classes": {"Connective": {"color": "#000000"}}})
        self.assertAlmostEqual(scaled.classes["Neoplastic"]["size_px"], 2 * base.classes["Neoplastic"]["size_px"])
        self.assertEqual(scaled.hex("Connective"), "#000000")
        with self.assertRaises(ValueError):
            load_palette(overrides={"classes": {"Dead": {"marker": "plus"}}})
        with self.assertRaises(ValueError):
            load_palette(overrides={"density": {"colormap": "jet"}})

    def test_config_routes_accessible_output_separately(self):
        cfg = load_config()
        self.assertEqual(cfg["figures_dir"], cfg["output_dir"] / "figures" / "accessible")
        self.assertEqual(cfg["class_colors"]["Connective"], parse_color("#0072B2"))
        self.assertEqual(cfg["legacy_class_colors"]["Connective"], (40, 160, 70))

    def test_qupath_colors_match_palette(self):
        palette = load_palette()
        qupath = json.loads((ROOT / "research" / "qupath" / "accessible_colors.json").read_text())
        self.assertEqual(qupath, {name: palette.hex(name) for name in palette.classes})

    def test_density_grid_correction_and_masking(self):
        mask = np.zeros((10, 30), dtype=bool)
        mask[:, :10] = True
        mask[:, 10:16] = True
        mask[:, 20:22] = True
        xy = np.array([[1, 1]] * 4 + [[11, 1]] * 3 + [[21, 1]] * 5, dtype=float)
        labels = np.array(["Inflammatory"] + ["Connective"] * 3 + ["Inflammatory"] * 3 + ["Connective"] * 5)
        grid = density_grid(mask, xy, labels, mpp_level=100.0, bin_um=1000.0, min_tissue_fraction=0.5, min_detections=4)
        self.assertEqual(grid["valid"].tolist(), [[True, False, False]])
        self.assertAlmostEqual(grid["total_density"][0, 0], 4.0)
        self.assertAlmostEqual(grid["target_density"][0, 0], 1.0)
        self.assertAlmostEqual(grid["target_pct"][0, 0], 25.0)
        grid = density_grid(mask, xy, labels, mpp_level=100.0, bin_um=1000.0, min_tissue_fraction=0.5, min_detections=1)
        self.assertAlmostEqual(grid["total_density"][0, 1], 3 / 0.6)

    def test_vision_simulation_shapes(self):
        image = np.array([[[255, 0, 0], [0, 255, 0]]], dtype=np.uint8)
        for mode in ("protanopia", "deuteranopia", "grayscale"):
            self.assertEqual(simulate_vision(image, mode).shape, image.shape)
        gray = simulate_vision(image, "grayscale")
        self.assertTrue(np.all(gray[..., 0] == gray[..., 1]))


if __name__ == "__main__":
    unittest.main()
