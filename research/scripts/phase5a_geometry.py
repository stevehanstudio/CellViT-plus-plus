#!/usr/bin/env python3
"""Coordinate, morphology and axial-orientation helpers for Phase 5A."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from shapely.geometry import Polygon
from shapely.validation import explain_validity


def um_to_px(length_um: float, mpp: float) -> int:
    if mpp <= 0:
        raise ValueError("mpp must be positive")
    return max(1, int(round(length_um / mpp)))


def px_to_um(length_px: float, mpp: float) -> float:
    if mpp <= 0:
        raise ValueError("mpp must be positive")
    return float(length_px) * float(mpp)


def qupath_um_to_px(x_um: float, y_um: float, mpp_x: float, mpp_y: float | None = None) -> tuple[float, float]:
    """Convert QuPath micrometer cursor coordinates to full-resolution pixels."""
    if mpp_y is None:
        mpp_y = mpp_x
    return float(x_um) / float(mpp_x), float(y_um) / float(mpp_y)


def axial_delta_deg(angle_a: float, angle_b: float) -> float:
    """Smallest absolute difference between two axial angles in degrees."""
    delta = abs(float(angle_a) - float(angle_b)) % 180.0
    return float(min(delta, 180.0 - delta))


def axial_mean_deg(angles_deg: Iterable[float]) -> tuple[float, float]:
    """Mean axial angle and resultant length using doubled-angle statistics."""
    angles = np.asarray(list(angles_deg), dtype=float)
    angles = angles[np.isfinite(angles)]
    if angles.size == 0:
        return float("nan"), float("nan")
    doubled = np.deg2rad(angles * 2.0)
    mean_sin = float(np.mean(np.sin(doubled)))
    mean_cos = float(np.mean(np.cos(doubled)))
    mean = 0.5 * math.degrees(math.atan2(mean_sin, mean_cos))
    if mean < 0:
        mean += 180.0
    resultant = float(math.hypot(mean_sin, mean_cos))
    return float(mean), resultant


def contour_polygon(contour) -> Polygon:
    return Polygon(contour)


def contour_validity(contour) -> dict:
    poly = contour_polygon(contour)
    valid = bool(poly.is_valid) and (not poly.is_empty) and poly.area > 0
    reason = None if valid else explain_validity(poly)
    return {"valid": valid, "reason": reason, "polygon": poly}


def polygon_morphology(contour, mpp: float) -> dict:
    """Return physical nuclear morphology from a contour in pixel coordinates."""
    info = contour_validity(contour)
    if not info["valid"]:
        return {"valid": False, "invalid_reason": info["reason"]}

    poly = info["polygon"]
    area_px = float(poly.area)
    peri_px = float(poly.length)
    area_um2 = area_px * mpp * mpp
    peri_um = peri_px * mpp
    equiv = float(np.sqrt(4.0 * area_um2 / np.pi))
    circularity = float(4.0 * np.pi * area_px / (peri_px ** 2)) if peri_px > 0 else np.nan
    minx, miny, maxx, maxy = poly.bounds
    width = max(maxx - minx, 1e-6)
    height = max(maxy - miny, 1e-6)
    aspect = float(max(width, height) / min(width, height))
    hull = poly.convex_hull
    solidity = float(area_px / hull.area) if hull.area > 0 else np.nan

    coords = np.asarray(poly.exterior.coords)
    eccentricity = np.nan
    orientation_deg = np.nan
    major_um = np.nan
    minor_um = np.nan
    if len(coords) >= 3:
        mu = coords.mean(axis=0)
        centered = coords - mu
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]
        if eigvals[-1] > 0:
            eccentricity = float(np.sqrt(max(0.0, 1.0 - eigvals[0] / eigvals[-1])))
            vx, vy = eigvecs[:, -1]
            orientation_deg = float(np.degrees(np.arctan2(vy, vx)) % 180.0)
            # Scale second-moment axes to an equivalent ellipse with the same area.
            major_px = 2.0 * np.sqrt(max(eigvals[-1], 0.0)) * 2.0
            minor_px = 2.0 * np.sqrt(max(eigvals[0], 0.0)) * 2.0
            # The factor above is a conventional 2-sigma ellipse; rescale so
            # ellipse area matches polygon area when both axes are positive.
            if major_px > 0 and minor_px > 0:
                ellipse_area = np.pi * (major_px / 2.0) * (minor_px / 2.0)
                scale = np.sqrt(area_px / ellipse_area) if ellipse_area > 0 else 1.0
                major_um = float(major_px * scale * mpp)
                minor_um = float(minor_px * scale * mpp)
            else:
                major_um = float(major_px * mpp)
                minor_um = float(minor_px * mpp)

    return {
        "valid": True,
        "invalid_reason": None,
        "area_um2": area_um2,
        "perimeter_um": peri_um,
        "equiv_diameter_um": equiv,
        "major_axis_um": major_um,
        "minor_axis_um": minor_um,
        "aspect_ratio": aspect,
        "eccentricity": eccentricity,
        "solidity": solidity,
        "circularity": circularity,
        "orientation_deg": orientation_deg,
        "bounds": (minx, miny, maxx, maxy),
        "polygon": poly,
    }


def clamp_origin(x: int, y: int, width: int, height: int, slide_w: int, slide_h: int) -> tuple[int, int]:
    x = min(max(0, x), max(0, slide_w - width))
    y = min(max(0, y), max(0, slide_h - height))
    return int(x), int(y)
