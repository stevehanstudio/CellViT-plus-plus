#!/usr/bin/env python3
"""Orientation measurement helpers with verified image-coordinate conventions.

Image coordinates follow the WSI/QuPath convention:
- x is the column index and increases to the right
- y is the row index and increases downward
- orientation is the axial angle of a line, measured from +x toward +y
- angles are reported modulo 180 degrees

scikit-image ``structure_tensor(..., order='xy')`` returns Axx, Axy, Ayy in
that Cartesian system. The default ``order='rc'`` returns Arr, Arc, Acc and
must not be unpacked as Axx, Axy, Ayy.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.color import rgb2hed
from skimage.draw import polygon as draw_polygon
from skimage.feature import structure_tensor

from phase5a_geometry import axial_delta_deg, axial_mean_deg, polygon_morphology


def cartesian_structure_tensor(image: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Axx, Axy, Ayy using Cartesian image coordinates."""
    a_xx, a_xy, a_yy = structure_tensor(np.asarray(image, dtype=np.float32), sigma=sigma, order="xy")
    return a_xx, a_xy, a_yy


def fiber_orientation_from_tensor(
    a_xx: np.ndarray, a_xy: np.ndarray, a_yy: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Convert structure-tensor components to fiber angle and coherence.

    The dominant eigenvector of the structure tensor follows the intensity
    gradient. The fiber axis is perpendicular to that gradient.
    """
    orientation_grad = 0.5 * np.arctan2(2.0 * a_xy, a_xx - a_yy)
    fiber = (np.degrees(orientation_grad) + 90.0) % 180.0
    coherence = np.zeros_like(a_xx, dtype=np.float32)
    denom = a_xx + a_yy
    valid = denom > 1e-8
    coherence[valid] = np.sqrt((a_xx[valid] - a_yy[valid]) ** 2 + 4.0 * a_xy[valid] ** 2) / denom[valid]
    return fiber.astype(np.float32), coherence.astype(np.float32)


def fiber_orientation_map(image: np.ndarray, sigma: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    a_xx, a_xy, a_yy = cartesian_structure_tensor(image, sigma=sigma)
    return fiber_orientation_from_tensor(a_xx, a_xy, a_yy)


def eosin_od(rgb: np.ndarray) -> np.ndarray:
    """Return the eosin optical-density channel from H&E color deconvolution."""
    hed = rgb2hed(np.asarray(rgb, dtype=np.uint8))
    return hed[:, :, 1].astype(np.float32)


def grayscale_image(rgb: np.ndarray) -> np.ndarray:
    return np.asarray(rgb, dtype=np.float32).mean(axis=2)


def synthetic_fiber_image(angle_deg: float, size: int = 256, period: float = 12.0) -> np.ndarray:
    """Create parallel fibers at a known axial angle in image coordinates."""
    yy, xx = np.mgrid[0:size, 0:size]
    theta = np.deg2rad(angle_deg)
    # Intensity varies perpendicular to the fiber direction (cos, sin).
    phase = xx * np.sin(theta) - yy * np.cos(theta)
    image = 0.5 + 0.5 * np.sin(2.0 * np.pi * phase / period)
    return image.astype(np.float32)


def ellipse_contour(
    angle_deg: float,
    a: float = 30.0,
    b: float = 6.0,
    n: int = 180,
    cx: float = 80.0,
    cy: float = 80.0,
) -> np.ndarray:
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    xy = np.stack([a * np.cos(theta), b * np.sin(theta)], axis=1)
    rot = np.deg2rad(angle_deg)
    matrix = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    return xy @ matrix.T + np.array([cx, cy])


def measure_fiber_angle(image: np.ndarray, sigma: float = 2.0) -> float:
    fiber, coherence = fiber_orientation_map(image, sigma=sigma)
    mask = coherence >= 0.25
    angles = fiber[mask] if np.any(mask) else fiber.ravel()
    mean, _ = axial_mean_deg(angles.tolist())
    return float(mean)


def measure_nuclear_angle(contour, mpp: float = 1.0) -> float:
    metrics = polygon_morphology(contour, mpp)
    if not metrics["valid"]:
        return float("nan")
    return float(metrics["orientation_deg"])


def rasterize_contours(shape: tuple[int, int], contours: Iterable, origin_xy: tuple[float, float]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    ox, oy = origin_xy
    height, width = shape
    for contour in contours:
        coords = np.asarray(contour, dtype=float)
        if coords.size == 0:
            continue
        rr, cc = draw_polygon(coords[:, 1] - oy, coords[:, 0] - ox, shape=shape)
        mask[rr, cc] = True
    return mask


def fill_masked_pixels(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Replace masked pixels with the nearest unmasked value.

    Nearest-neighbor filling avoids the zero-mask step that would create
    artificial high-contrast boundaries around nuclei.
    """
    filled = np.array(image, dtype=np.float32, copy=True)
    if not np.any(mask) or np.all(mask):
        return filled
    _, indices = distance_transform_edt(mask, return_indices=True)
    filled[mask] = filled[indices[0][mask], indices[1][mask]]
    return filled


def tensor_orientation_in_annulus(
    a_xx: np.ndarray,
    a_xy: np.ndarray,
    a_yy: np.ndarray,
    annulus: np.ndarray,
) -> tuple[float, float, int]:
    """Average tensor components in a neighborhood, then recover orientation."""
    n = int(np.count_nonzero(annulus))
    if n == 0:
        return float("nan"), float("nan"), 0
    mean_xx = float(np.mean(a_xx[annulus]))
    mean_xy = float(np.mean(a_xy[annulus]))
    mean_yy = float(np.mean(a_yy[annulus]))
    fiber, coherence = fiber_orientation_from_tensor(
        np.array([[mean_xx]], dtype=np.float32),
        np.array([[mean_xy]], dtype=np.float32),
        np.array([[mean_yy]], dtype=np.float32),
    )
    return float(fiber[0, 0]), float(coherence[0, 0]), n


def alignment_score(deltas_deg: Iterable[float]) -> float:
    """Mean cos(2 * delta). Equals 1 for perfect alignment and 0 for random axial pairs."""
    deltas = np.asarray(list(deltas_deg), dtype=float)
    deltas = deltas[np.isfinite(deltas)]
    if deltas.size == 0:
        return float("nan")
    return float(np.mean(np.cos(2.0 * np.deg2rad(deltas))))


def summarize_deltas(deltas_deg: Iterable[float]) -> dict:
    deltas = np.asarray(list(deltas_deg), dtype=float)
    deltas = deltas[np.isfinite(deltas)]
    if deltas.size == 0:
        return {
            "n": 0,
            "median_axial_delta_deg": None,
            "mean_axial_delta_deg": None,
            "alignment_score": None,
            "fraction_delta_le_20": None,
        }
    return {
        "n": int(deltas.size),
        "median_axial_delta_deg": float(np.median(deltas)),
        "mean_axial_delta_deg": float(np.mean(deltas)),
        "alignment_score": alignment_score(deltas),
        "fraction_delta_le_20": float(np.mean(deltas <= 20.0)),
    }


def paired_deltas(nuclear_angles: Iterable[float], fiber_angles: Iterable[float]) -> list[float]:
    return [
        axial_delta_deg(nuc, fib)
        for nuc, fib in zip(nuclear_angles, fiber_angles)
        if np.isfinite(nuc) and np.isfinite(fib)
    ]
