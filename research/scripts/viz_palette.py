#!/usr/bin/env python3
"""Centralized, configurable visualization palette for research figures."""

from __future__ import annotations

import copy
import itertools
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import ImageDraw

DEFAULT_PALETTE_PATH = Path(__file__).resolve().parents[1] / "configs" / "visualization_palette.yaml"

MARKERS = {
    "circle": "o",
    "triangle": "^",
    "diamond": "D",
    "square": "s",
    "x": "x",
}

SEQUENTIAL_COLORMAPS = {"cividis", "inferno", "magma", "viridis", "plasma", "Greys", "gray_r"}

# Machado, Oliveira and Fernandes (2009), severity 1.0, applied in linear RGB.
CVD_MATRICES = {
    "protanopia": np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ]
    ),
    "deuteranopia": np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ]
    ),
}


def parse_color(value) -> tuple[int, int, int] | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in {"", "none"}:
            return None
        text = text.lstrip("#")
        if len(text) != 6:
            raise ValueError(f"Expected #RRGGBB color, got {value!r}")
        return tuple(int(text[i : i + 2], 16) for i in (0, 2, 4))
    rgb = tuple(int(v) for v in value)
    if len(rgb) != 3 or any(v < 0 or v > 255 for v in rgb):
        raise ValueError(f"Expected three RGB values in 0-255, got {value!r}")
    return rgb


def to_hex(rgb) -> str:
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def _merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


class Palette:
    """Class colors, marker shapes, sizes and drawing order."""

    def __init__(self, spec: dict[str, Any]):
        self.spec = spec
        self.name = spec.get("name", "accessible")
        self.marker_scale = float(spec.get("marker_scale", 1.0))
        if self.marker_scale <= 0:
            raise ValueError("marker_scale must be positive")
        self.classes: dict[str, dict[str, Any]] = {}
        for name, raw in spec["classes"].items():
            marker = raw.get("marker", "circle")
            if marker not in MARKERS:
                raise ValueError(f"Unknown marker {marker!r} for {name}; choose from {sorted(MARKERS)}")
            color = parse_color(raw["color"])
            if color is None:
                raise ValueError(f"{name} requires a color")
            size = float(raw.get("size_px", 3.0))
            if size <= 0:
                raise ValueError(f"{name} size_px must be positive")
            self.classes[name] = {
                "color": color,
                "hex": to_hex(color),
                "marker": marker,
                "mpl_marker": MARKERS[marker],
                "size_px": size * self.marker_scale,
                "alpha": float(raw.get("alpha", 1.0)),
                "edge_color": parse_color(raw.get("edge_color")),
                "edge_width_px": float(raw.get("edge_width_px", 0.0)) * self.marker_scale,
                "halo_color": parse_color(raw.get("halo_color")),
                "hatch": raw.get("hatch", "") or "",
                "zorder": float(raw.get("zorder", 1)),
            }
        self.roi_marker_px = float(spec.get("roi_marker_px", 7.0))
        self.roi_rare_marker_px = float(spec.get("roi_rare_marker_px", 12.0))
        self.contour_halo = parse_color(spec.get("contour_halo_color", "#111111"))
        self.series_colors = [to_hex(parse_color(c)) for c in spec.get("series_colors", ["#0072B2"])]
        self.backgrounds = dict(spec.get("backgrounds", {}))
        self.density = dict(spec.get("density", {}))
        cmap = self.density.get("colormap", "cividis")
        if cmap not in SEQUENTIAL_COLORMAPS:
            raise ValueError(f"Density colormap {cmap!r} is not one of {sorted(SEQUENTIAL_COLORMAPS)}")

    @property
    def colors(self) -> "ClassColors":
        return ClassColors({name: style["color"] for name, style in self.classes.items()}, self)

    def draw_order(self, names=None) -> list[str]:
        names = list(self.classes) if names is None else [n for n in names if n in self.classes]
        return sorted(names, key=lambda n: self.classes[n]["zorder"])

    def hex(self, name: str) -> str:
        return self.classes[name]["hex"]

    def is_emphasized(self, name: str) -> bool:
        return self.classes[name]["halo_color"] is not None

    def roi_size(self, name: str) -> float:
        return self.roi_rare_marker_px if self.is_emphasized(name) else self.roi_marker_px


class ClassColors(dict):
    """RGB mapping that also carries the palette used to build it."""

    def __init__(self, mapping, palette: Palette | None = None):
        super().__init__(mapping)
        self.palette = palette


def load_palette(path: Path | None = None, overrides: dict | None = None) -> Palette:
    path = Path(path) if path is not None else DEFAULT_PALETTE_PATH
    with path.open() as handle:
        spec = yaml.safe_load(handle)
    return Palette(_merge(spec, overrides or {}))


def palette_of(colors) -> Palette | None:
    return getattr(colors, "palette", None)


def ordered_cells(cells, colors, name_fn):
    """Return cells sorted so emphasized classes are drawn last."""
    palette = palette_of(colors)
    if palette is None:
        return list(cells)
    rank = {name: i for i, name in enumerate(palette.draw_order())}
    return sorted(cells, key=lambda cell: rank.get(name_fn(cell), 0))


def _polygon(marker: str, x: float, y: float, r: float):
    if marker == "triangle":
        return [(x, y - r * 1.15), (x + r * 1.05, y + r * 0.8), (x - r * 1.05, y + r * 0.8)]
    if marker == "diamond":
        return [(x, y - r * 1.2), (x + r * 1.2, y), (x, y + r * 1.2), (x - r * 1.2, y)]
    if marker == "square":
        s = r * 0.9
        return [(x - s, y - s), (x + s, y - s), (x + s, y + s), (x - s, y + s)]
    raise ValueError(marker)


def draw_marker(draw: ImageDraw.ImageDraw, x: float, y: float, marker: str, size: float, fill, outline=None, width: int = 1):
    """Draw one class marker centered at (x, y). ``size`` is the diameter in pixels."""
    r = max(1.0, size / 2.0)
    if marker == "circle":
        draw.ellipse([x - r, y - r, x + r, y + r], fill=fill, outline=outline, width=width if outline else 0)
    elif marker == "x":
        stroke = max(1, int(round(size / 5)))
        for color, w in ((outline, stroke + 2), (fill, stroke)):
            if color is None:
                continue
            draw.line([(x - r, y - r), (x + r, y + r)], fill=color, width=w)
            draw.line([(x - r, y + r), (x + r, y - r)], fill=color, width=w)
    else:
        pts = _polygon(marker, x, y, r)
        draw.polygon(pts, fill=fill)
        if outline is not None:
            draw.line(pts + [pts[0]], fill=outline, width=width, joint="curve")


def draw_class_marker(draw: ImageDraw.ImageDraw, x: float, y: float, name: str, colors, size: float | None = None, alpha: int = 255):
    palette = palette_of(colors)
    color = tuple(colors[name])
    if palette is None:
        r = (size or 4.0) / 2.0
        draw.ellipse([x - r, y - r, x + r, y + r], fill=color + (alpha,))
        return
    style = palette.classes[name]
    size = palette.roi_size(name) if size is None else size
    if style["halo_color"] is not None:
        draw_marker(draw, x, y, style["marker"], size + 4, style["halo_color"] + (255,))
    outline = (0, 0, 0, 255) if style["halo_color"] is not None else (30, 30, 30, 200)
    draw_marker(draw, x, y, style["marker"], size, color + (alpha,), outline=outline, width=2 if style["halo_color"] else 1)


def draw_class_contour(draw: ImageDraw.ImageDraw, points, color, width: int = 1, palette: Palette | None = None, alpha: int = 255):
    """Draw a closed contour. The accessible palette adds a dark halo for contrast on H&E."""
    if len(points) < 3:
        return
    closed = list(points) + [points[0]]
    color = tuple(color[:3])
    if palette is not None and palette.contour_halo is not None:
        draw.line(closed, fill=palette.contour_halo + (alpha,), width=width + 2)
    draw.line(closed, fill=color + (alpha,), width=width)


def style_violin_and_box(violin, box, names, palette: Palette | None):
    if palette is None:
        return
    for body, name in zip(violin["bodies"], names):
        body.set_facecolor(palette.hex(name))
        body.set_edgecolor("#222222")
        body.set_alpha(0.75)
    if "cmedians" in violin:
        violin["cmedians"].set_color("#111111")
    for patch, name in zip(box["boxes"], names):
        patch.set_facecolor(palette.hex(name))
        patch.set_edgecolor("#222222")
        patch.set_hatch(palette.classes[name]["hatch"])
    for median in box["medians"]:
        median.set_color("#111111")
        median.set_linewidth(1.8)


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb / 255.0
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def simulate_vision(image: np.ndarray, mode: str) -> np.ndarray:
    """Simulate protanopia, deuteranopia or grayscale on a uint8 RGB array."""
    arr = np.asarray(image, dtype=np.float32)[..., :3]
    if mode == "original":
        return arr.astype(np.uint8)
    lin = _srgb_to_linear(arr)
    if mode == "grayscale":
        lum = lin @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        return _linear_to_srgb(np.repeat(lum[..., None], 3, axis=-1))
    if mode not in CVD_MATRICES:
        raise ValueError(f"Unknown vision mode {mode!r}")
    return _linear_to_srgb(lin @ CVD_MATRICES[mode].T.astype(np.float32))


def pairwise_color_differences(colors: dict, mode: str) -> dict[str, float]:
    """CIEDE2000 differences between class colors under a vision mode."""
    from skimage.color import deltaE_ciede2000, rgb2lab

    names = list(colors)
    arr = np.array([[colors[n] for n in names]], dtype=np.uint8)
    lab = rgb2lab(simulate_vision(arr, mode))[0]
    out = {}
    for i, j in itertools.combinations(range(len(names)), 2):
        out[f"{names[i]} vs {names[j]}"] = float(deltaE_ciede2000(lab[i], lab[j]))
    return out
