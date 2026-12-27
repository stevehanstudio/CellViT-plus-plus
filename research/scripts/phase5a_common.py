#!/usr/bin/env python3
"""Shared helpers for Phase 5A H&E visualization and morphology QC."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from viz_palette import DEFAULT_PALETTE_PATH, ClassColors, draw_class_marker, load_palette, palette_of, parse_color

TYPE_MAP = {
    1: "Neoplastic",
    2: "Inflammatory",
    3: "Connective",
    4: "Dead",
    5: "Epithelial",
}
CLASS_ORDER = ["Neoplastic", "Inflammatory", "Connective", "Epithelial", "Dead"]

# Original CellViT++ GeoJSON classification colors from COLOR_DICT_CELLS.
CELLVIT_GEOJSON_COLORS = {
    "Neoplastic": [255, 0, 0],
    "Inflammatory": [34, 221, 77],
    "Connective": [35, 92, 236],
    "Dead": [254, 255, 0],
    "Epithelial": [255, 159, 68],
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    root = repo_root()
    if config_path is None:
        config_path = root / "research" / "configs" / "phase5a_jp2k33003.yaml"
    with config_path.open() as handle:
        cfg = yaml.safe_load(handle)
    cfg["_root"] = root
    cfg["slide_path"] = (root / cfg["slide_path"]).resolve()
    cfg["prediction_dir"] = (root / cfg["prediction_dir"]).resolve()
    cfg["output_dir"] = (root / cfg["output_dir"]).resolve()
    legacy = ClassColors({name: parse_color(rgb) for name, rgb in cfg["class_colors"].items()})
    cfg["legacy_class_colors"] = legacy
    vis = cfg.get("visualization") or {}
    mode = vis.get("palette", "accessible")
    if mode == "legacy":
        cfg["palette"] = None
        cfg["class_colors"] = legacy
        cfg["figures_dir"] = cfg["output_dir"] / "figures"
    elif mode == "accessible":
        palette_path = root / vis.get("palette_path", DEFAULT_PALETTE_PATH)
        palette = load_palette(palette_path, vis.get("overrides"))
        missing = [name for name in CLASS_ORDER if name not in palette.classes]
        if missing:
            raise ValueError(f"Palette is missing classes: {missing}")
        cfg["palette"] = palette
        cfg["class_colors"] = palette.colors
        # Accessible output is kept apart so previously generated figures remain.
        cfg["figures_dir"] = cfg["output_dir"] / "figures" / vis.get("accessible_subdir", "accessible")
    else:
        raise ValueError(f"Unknown visualization.palette {mode!r}; use 'accessible' or 'legacy'")
    return cfg


def figure_dir(cfg: dict[str, Any], name: str) -> Path:
    return ensure_dir(cfg["figures_dir"] / name)


def prediction_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    stem = cfg["slide_stem"]
    pred = cfg["prediction_dir"]
    return {
        "detection_json": pred / f"{stem}_cell_detection.json",
        "cells_json": pred / f"{stem}_cells.json",
        "detection_geojson": pred / f"{stem}_cell_detection.geojson",
        "cells_geojson": pred / f"{stem}_cells.geojson",
        "graph": pred / f"{stem}_cells.pt",
    }


def load_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def class_name(type_id: int) -> str:
    return TYPE_MAP[int(type_id)]


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def um_to_px(length_um: float, mpp: float) -> int:
    return max(1, int(round(length_um / mpp)))


def load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def draw_scale_bar(
    image: Image.Image,
    mpp: float,
    bar_um: float,
    margin: int = 16,
    fill: tuple[int, int, int] = (20, 20, 20),
) -> None:
    draw = ImageDraw.Draw(image)
    bar_px = um_to_px(bar_um, mpp)
    x1 = image.width - margin - bar_px
    y1 = image.height - margin - 8
    draw.rectangle([x1, y1, x1 + bar_px, y1 + 6], fill=fill)
    label = f"{int(bar_um) if bar_um >= 10 else bar_um:g} µm"
    font = load_font(16)
    bbox = draw.textbbox((0, 0), label, font=font)
    text_w = bbox[2] - bbox[0]
    draw.text((x1 + (bar_px - text_w) / 2, y1 - 20), label, fill=fill, font=font)


def add_title(image: Image.Image, title: str, subtitle: str | None = None) -> Image.Image:
    font = load_font(22)
    sub_font = load_font(16)
    pad = 12
    extra = 58 if subtitle else 38
    canvas = Image.new("RGB", (image.width, image.height + extra), (255, 255, 255))
    canvas.paste(image, (0, extra))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), title, fill=(20, 20, 20), font=font)
    if subtitle:
        draw.text((pad, 34), subtitle, fill=(60, 60, 60), font=sub_font)
    return canvas


def overlay_legend(
    image: Image.Image,
    counts: dict[str, int],
    colors: dict[str, tuple[int, int, int]],
    origin: tuple[int, int] = (12, 12),
) -> None:
    draw = ImageDraw.Draw(image, "RGBA")
    font = load_font(15)
    x, y = origin
    total = sum(counts.values()) or 1
    rows = [name for name in CLASS_ORDER if counts.get(name, 0) > 0]
    palette = palette_of(colors)
    step = 18 if palette is None else 22
    box_h = step * len(rows) + 12
    box_w = 250 if palette is None else 260
    draw.rectangle([x, y, x + box_w, y + box_h], fill=(255, 255, 255, 210 if palette is None else 235))
    for i, name in enumerate(rows):
        yy = y + 8 + i * step
        color = colors[name]
        if palette is None:
            draw.rectangle([x + 8, yy, x + 22, yy + 12], fill=color + (255,))
        else:
            draw_class_marker(draw, x + 15, yy + 7, name, colors, size=12)
        n = counts.get(name, 0)
        draw.text(
            (x + 28, yy - 2),
            f"{name}: {n} ({100.0 * n / total:.2f}%)",
            fill=(20, 20, 20, 255),
            font=font,
        )


def tissue_mask_from_rgb(rgb: np.ndarray) -> np.ndarray:
    """Return a boolean tissue mask using grayscale Otsu thresholding."""
    gray = rgb.astype(np.float32).mean(axis=2)
    # Background in this slide is near-white. Otsu separates tissue from glass.
    hist, bin_edges = np.histogram(gray.ravel(), bins=256, range=(0, 255))
    hist = hist.astype(np.float64)
    total = gray.size
    sum_total = np.dot(np.arange(256), hist)
    sum_b = 0.0
    w_b = 0.0
    max_var = -1.0
    threshold = 200
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > max_var:
            max_var = var_between
            threshold = t
    mask = gray < threshold
    # Drop tiny background holes and speckle with a simple neighborhood vote.
    from scipy.ndimage import binary_closing, binary_opening

    mask = binary_opening(mask, iterations=1)
    mask = binary_closing(mask, iterations=2)
    return mask


def pil_from_region(slide, x: int, y: int, width: int, height: int, level: int = 0) -> Image.Image:
    downsample = float(slide.level_downsamples[level])
    level_w = max(1, int(round(width / downsample)))
    level_h = max(1, int(round(height / downsample)))
    region = slide.read_region((int(x), int(y)), level, (level_w, level_h)).convert("RGB")
    if level != 0 and (region.size != (width, height)):
        region = region.resize((width, height), Image.Resampling.BILINEAR)
    return region
