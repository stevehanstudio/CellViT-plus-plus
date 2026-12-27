#!/usr/bin/env python3
"""Accessible whole-slide spatial maps and density maps."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openslide
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image
from scipy import ndimage as ndi
from skimage import measure

from phase5a_common import (
    CLASS_ORDER,
    class_name,
    ensure_dir,
    load_config,
    load_json,
    prediction_paths,
    tissue_mask_from_rgb,
)
from viz_palette import (
    DEFAULT_PALETTE_PATH,
    Palette,
    load_palette,
    pairwise_color_differences,
    parse_color,
    simulate_vision,
    to_hex,
)

DPI = 120
MAP_WIDTH_PX = 1500


def _rgb01(rgb):
    return tuple(v / 255.0 for v in rgb)


def faded_grayscale(rgb: np.ndarray, strength: float) -> np.ndarray:
    gray = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    faded = 255.0 - (255.0 - gray) * float(strength)
    return np.repeat(np.clip(faded, 0, 255).astype(np.uint8)[..., None], 3, axis=-1)


def tissue_outlines(mask: np.ndarray, mpp_level: float, smoothing_um: float, min_area_mm2: float, threshold: float = 0.5) -> list[np.ndarray]:
    """Return smoothed outer tissue contours in (x, y) overview pixels for display only."""
    sigma = max(1.0, smoothing_um / mpp_level)
    smooth = ndi.gaussian_filter(mask.astype(np.float32), sigma) > threshold
    smooth = ndi.binary_fill_holes(smooth)
    labels, n = ndi.label(smooth)
    if n == 0:
        return []
    areas = ndi.sum(smooth, labels, index=np.arange(1, n + 1)) * (mpp_level ** 2) / 1e6
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = areas >= min_area_mm2
    smooth = keep[labels]
    padded = np.pad(smooth.astype(np.float32), 1)
    contours = []
    for contour in measure.find_contours(padded, 0.5):
        contour = measure.approximate_polygon(contour, tolerance=1.0) - 1.0
        contours.append(contour[:, ::-1])
    return contours


def density_grid(
    mask: np.ndarray,
    xy: np.ndarray,
    labels: np.ndarray,
    mpp_level: float,
    bin_um: float,
    min_tissue_fraction: float,
    min_detections: int,
    target: str = "Inflammatory",
) -> dict:
    """Bin nuclei and compute tissue-corrected density and relative abundance."""
    h, w = mask.shape
    bin_px = max(1, int(round(bin_um / mpp_level)))
    n_y = int(np.ceil(h / bin_px))
    n_x = int(np.ceil(w / bin_px))
    padded = np.zeros((n_y * bin_px, n_x * bin_px), dtype=np.float64)
    padded[:h, :w] = mask
    tissue_px = padded.reshape(n_y, bin_px, n_x, bin_px).sum(axis=(1, 3))
    tissue_mm2 = tissue_px * (mpp_level ** 2) / 1e6

    ix = xy[:, 0].astype(int)
    iy = xy[:, 1].astype(int)
    inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    on_tissue = np.zeros(len(xy), dtype=bool)
    on_tissue[inside] = mask[iy[inside], ix[inside]]
    by = iy[on_tissue] // bin_px
    bx = ix[on_tissue] // bin_px
    is_target = labels[on_tissue] == target

    total = np.zeros((n_y, n_x), dtype=np.int64)
    target_counts = np.zeros((n_y, n_x), dtype=np.int64)
    np.add.at(total, (by, bx), 1)
    np.add.at(target_counts, (by[is_target], bx[is_target]), 1)

    enough_tissue = tissue_px >= min_tissue_fraction * bin_px * bin_px
    enough_detections = total >= min_detections
    valid = enough_tissue & enough_detections

    total_density = np.full((n_y, n_x), np.nan)
    target_density = np.full((n_y, n_x), np.nan)
    target_pct = np.full((n_y, n_x), np.nan)
    total_density[valid] = total[valid] / tissue_mm2[valid]
    target_density[valid] = target_counts[valid] / tissue_mm2[valid]
    target_pct[valid] = 100.0 * target_counts[valid] / total[valid]
    return {
        "bin_px": bin_px,
        "bin_um_actual": bin_px * mpp_level,
        "tissue_mm2": tissue_mm2,
        "total": total,
        "target": target_counts,
        "enough_tissue": enough_tissue,
        "enough_detections": enough_detections,
        "valid": valid,
        "total_density": total_density,
        "target_density": target_density,
        "target_pct": target_pct,
    }


class SlideView:
    def __init__(self, rgb, mask, mpp, downsample, cells, palette: Palette):
        self.rgb = rgb
        self.mask = mask
        self.h, self.w = mask.shape
        self.mpp_level = mpp * downsample
        self.mm_per_px = self.mpp_level / 1000.0
        self.extent = (0.0, self.w * self.mm_per_px, self.h * self.mm_per_px, 0.0)
        self.xy = np.array([cell["centroid"] for cell in cells], dtype=float) / downsample
        self.labels = np.array([class_name(cell["type"]) for cell in cells])
        self.counts = Counter(self.labels.tolist())
        self.palette = palette
        bg = palette.backgrounds
        self.faded = faded_grayscale(rgb, bg.get("faded_grayscale_strength", 0.35))
        self.outlines = tissue_outlines(
            mask,
            self.mpp_level,
            float(bg.get("tissue_outline_smoothing_um", 40.0)),
            float(bg.get("tissue_outline_min_area_mm2", 0.05)),
            float(bg.get("tissue_outline_threshold", 0.5)),
        )

    def populated(self) -> list[str]:
        return [name for name in self.palette.draw_order(CLASS_ORDER) if self.counts.get(name, 0) > 0]

    def background(self, ax, kind: str, scale: float):
        if kind == "he":
            ax.imshow(self.rgb, extent=self.extent, interpolation="antialiased", zorder=0)
        elif kind == "faded":
            ax.imshow(self.faded, extent=self.extent, interpolation="antialiased", zorder=0)
        elif kind in {"outline", "white"}:
            ax.set_facecolor("white")
            if kind == "outline":
                self.draw_outlines(ax, scale)
        else:
            raise ValueError(kind)
        self.frame(ax)

    def draw_outlines(self, ax, scale: float, color=None):
        bg = self.palette.backgrounds
        color = color or bg.get("tissue_outline_color", "#B0B0B0")
        width = float(bg.get("tissue_outline_width_px", 2.0)) * scale * 72.0 / DPI
        for contour in self.outlines:
            pts = contour * self.mm_per_px
            ax.plot(pts[:, 0], pts[:, 1], color=color, linewidth=max(width, 0.6), zorder=0.5, solid_joinstyle="round")

    def frame(self, ax):
        ax.set_xlim(self.extent[0], self.extent[1])
        ax.set_ylim(self.extent[2], self.extent[3])
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)", fontsize=11)
        ax.set_ylabel("y (mm)", fontsize=11)
        ax.tick_params(labelsize=10)
        for spine in ax.spines.values():
            spine.set_color("#888888")
            spine.set_linewidth(0.6)

    def scale_bar(self, ax, length_mm: float = 1.0):
        x1 = self.extent[1] * 0.96
        y = self.extent[2] * 0.975
        ax.plot([x1 - length_mm, x1], [y, y], color="black", linewidth=3, solid_capstyle="butt", zorder=20)
        ax.text(x1 - length_mm / 2, y - self.extent[2] * 0.008, f"{length_mm:g} mm", ha="center", va="bottom", fontsize=10, zorder=20)

    def markers(self, ax, names, scale: float, monochrome: bool = False, size_boost: float = 1.0, fixed_px: dict | None = None):
        mono = parse_color(self.palette.backgrounds.get("monochrome_marker_color", "#000000"))
        for name in self.palette.draw_order(names):
            style = self.palette.classes[name]
            pts = self.xy[self.labels == name] * self.mm_per_px
            if len(pts) == 0:
                continue
            size = style["size_px"] * scale * size_boost if fixed_px is None else fixed_px[name]
            diameter = size * 72.0 / DPI
            area = diameter ** 2
            fill = mono if monochrome else style["color"]
            z = 1.0 + style["zorder"]
            marker = style["mpl_marker"]
            if marker == "x":
                ax.scatter(pts[:, 0], pts[:, 1], s=area, marker="x", c=[_rgb01(fill)], linewidths=max(0.6, diameter / 6), alpha=style["alpha"], zorder=z)
                continue
            if style["halo_color"] is not None:
                halo = (255, 255, 255) if monochrome else style["halo_color"]
                ax.scatter(pts[:, 0], pts[:, 1], s=(diameter + max(4.0, 0.4 * diameter)) ** 2, marker=marker, c=[_rgb01(halo)], linewidths=0, zorder=z - 0.1)
            edge = style["edge_color"]
            edge_w = style["edge_width_px"] * scale * 72.0 / DPI if fixed_px is None else max(0.4, diameter / 12)
            if monochrome:
                edge = (255, 255, 255) if style["halo_color"] is not None else None
                edge_w = edge_w * 0.6
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                s=area,
                marker=marker,
                c=[_rgb01(fill)],
                edgecolors=[_rgb01(edge)] if edge is not None else "none",
                linewidths=edge_w if edge is not None else 0,
                alpha=style["alpha"],
                zorder=z,
            )

    def legend_handles(self, names, monochrome: bool = False):
        handles = []
        total = len(self.labels) or 1
        mono = self.palette.backgrounds.get("monochrome_marker_color", "#000000")
        for name in reversed(self.palette.draw_order(names)):
            style = self.palette.classes[name]
            n = self.counts.get(name, 0)
            face = mono if monochrome else style["hex"]
            edge = "black" if not monochrome else mono
            handles.append(
                Line2D(
                    [], [], linestyle="none", marker=style["mpl_marker"], markersize=11,
                    markerfacecolor=face, markeredgecolor=edge if style["mpl_marker"] != "x" else face,
                    markeredgewidth=1.0 if style["mpl_marker"] != "x" else 2.0,
                    label=f"{name}: {n:,} ({100.0 * n / total:.2f}%)",
                )
            )
        return handles


def single_map(view: SlideView, kind: str, names, title: str, subtitle: str, path: Path, monochrome=False, width_px=MAP_WIDTH_PX):
    scale = width_px / view.w
    height_px = view.h * scale
    left, right, top, bottom = 90, 30, 110, 70
    fig_w = left + width_px + right
    fig_h = top + height_px + bottom
    fig = plt.figure(figsize=(fig_w / DPI, fig_h / DPI), dpi=DPI, facecolor="white")
    ax = fig.add_axes([left / fig_w, bottom / fig_h, width_px / fig_w, height_px / fig_h])
    view.background(ax, kind, scale)
    view.markers(ax, names, scale, monochrome=monochrome)
    view.scale_bar(ax)
    ax.legend(handles=view.legend_handles(names, monochrome), loc="upper left", fontsize=12, framealpha=0.95, title="Predicted class", title_fontsize=12)
    fig.text(left / fig_w, 1 - 40 / fig_h, title, fontsize=17, weight="bold", va="center")
    fig.text(left / fig_w, 1 - 80 / fig_h, subtitle, fontsize=11.5, color="#333333", va="center")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def side_by_side(view: SlideView, names, path: Path, monochrome=False):
    panel_w = 900
    scale = panel_w / view.w
    panel_h = view.h * scale
    left, gap, right, top, bottom = 90, 40, 30, 160, 70
    fig_w = left + len(names) * panel_w + (len(names) - 1) * gap + right
    fig_h = top + panel_h + bottom
    fig = plt.figure(figsize=(fig_w / DPI, fig_h / DPI), dpi=DPI, facecolor="white")
    total = len(view.labels) or 1
    for i, name in enumerate(names):
        x0 = left + i * (panel_w + gap)
        ax = fig.add_axes([x0 / fig_w, bottom / fig_h, panel_w / fig_w, panel_h / fig_h])
        view.background(ax, "outline", scale)
        view.markers(ax, [name], scale, monochrome=monochrome, size_boost=1.4)
        view.scale_bar(ax)
        if i:
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
        style = view.palette.classes[name]
        n = view.counts[name]
        ax.set_title(f"{name}  (n = {n:,}; {100.0 * n / total:.2f}%)", fontsize=15, pad=10)
        handle = Line2D([], [], linestyle="none", marker=style["mpl_marker"], markersize=12,
                        markerfacecolor="black" if monochrome else style["hex"], markeredgecolor="black", label=style["marker"])
        ax.legend(handles=[handle], loc="upper left", fontsize=11, framealpha=0.95)
    fig.text(left / fig_w, 1 - 40 / fig_h, "Predicted classes on aligned whole-slide panels", fontsize=19, weight="bold", va="center")
    fig.text(left / fig_w, 1 - 80 / fig_h, "Identical coordinates, scale and tissue outlines. Predictions are model labels, not a diagnosis.", fontsize=12, color="#333333", va="center")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def detail_map(view: SlideView, slide, downsample: float, center_xy, window_mm: float, path: Path):
    """Zoomed view where marker shapes of common classes are readable."""
    cx, cy = np.asarray(center_xy) * view.mm_per_px
    half = window_mm / 2
    level = min(1, slide.level_count - 1)
    ds = float(slide.level_downsamples[level])
    mpp0 = view.mpp_level / downsample
    side0 = int(round(window_mm * 1000.0 / mpp0))
    x0 = int(round(center_xy[0] * downsample - side0 / 2))
    y0 = int(round(center_xy[1] * downsample - side0 / 2))
    crop = np.array(slide.read_region((x0, y0), level, (int(side0 / ds), int(side0 / ds))).convert("RGB"))
    faded = faded_grayscale(crop, view.palette.backgrounds.get("faded_grayscale_strength", 0.35))
    extent = (x0 * mpp0 / 1000, (x0 + side0) * mpp0 / 1000, (y0 + side0) * mpp0 / 1000, y0 * mpp0 / 1000)
    names = view.populated()
    fixed = {name: view.palette.roi_size(name) * (1.3 if name == names[0] else 1.6) for name in names}
    fig, axes = plt.subplots(1, 2, figsize=(16, 8.8), dpi=DPI, constrained_layout=True)
    axes[0].imshow(faded, extent=extent, interpolation="antialiased", zorder=0)
    for ax, label in ((axes[0], "Faded grayscale H&E"), (axes[1], "White background")):
        view.markers(ax, names, scale=1.0, fixed_px=fixed)
        view.frame(ax)
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy + half, cy - half)
        ax.set_title(label, fontsize=14)
    handles = view.legend_handles(names)
    for handle in handles:
        handle.set_label(handle.get_label().split(":")[0])
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), fontsize=12)
    fig.suptitle(f"Marker-shape detail, {window_mm:g} mm window centered on the neoplastic-prediction cluster", fontsize=16, weight="bold")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def _density_rgba(grid_values, valid, mask, bin_px, norm, cmap, masked_rgb, hatch_rgb):
    h, w = mask.shape
    rgba = cmap(norm(np.nan_to_num(grid_values, nan=0.0)))
    rgba[~valid] = (*_rgb01(masked_rgb), 1.0)
    full = np.repeat(np.repeat(rgba, bin_px, axis=0), bin_px, axis=1)[:h, :w].copy()
    masked = np.repeat(np.repeat(~valid, bin_px, axis=0), bin_px, axis=1)[:h, :w]
    yy, xx = np.ogrid[:h, :w]
    stripes = ((yy + xx) % 16) < 4
    full[masked & stripes] = (*_rgb01(hatch_rgb), 1.0)
    full[~mask] = (1.0, 1.0, 1.0, 0.0)
    return full


def density_panel(fig, ax, view: SlideView, grid: dict, key: str, title: str, cbar_label: str, settings: dict):
    values = grid[key]
    finite = values[np.isfinite(values)]
    vmax = float(np.percentile(finite, settings["vmax_percentile"])) if finite.size else 1.0
    vmax = max(vmax, 1e-6)
    norm = Normalize(vmin=0.0, vmax=vmax, clip=True)
    cmap = plt.get_cmap(settings["colormap"])
    masked_rgb = parse_color(settings["masked_color"])
    hatch_rgb = parse_color(settings["masked_hatch_color"])
    rgba = _density_rgba(values, grid["valid"], view.mask, grid["bin_px"], norm, cmap, masked_rgb, hatch_rgb)
    ax.imshow(rgba, extent=view.extent, interpolation="nearest", zorder=0)
    view.draw_outlines(ax, 1.0, color="#777777")
    view.frame(ax)
    view.scale_bar(ax)
    ax.set_title(title, fontsize=14, pad=10)
    mappable = plt.cm.ScalarMappable(norm=Normalize(vmin=0.0, vmax=vmax), cmap=cmap)
    extend = "max" if finite.size and finite.max() > vmax else "neither"
    cbar = fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.02, extend=extend)
    cbar.set_label(cbar_label, fontsize=12)
    cbar.ax.tick_params(labelsize=10)
    ax.legend(
        handles=[Patch(facecolor=_rgb01(masked_rgb), edgecolor=_rgb01(hatch_rgb), hatch="///", label="Masked: insufficient tissue\nor too few detections")],
        loc="upper left", fontsize=10, framealpha=0.95,
    )
    return {
        "vmax": vmax,
        "median": float(np.median(finite)) if finite.size else None,
        "max": float(finite.max()) if finite.size else None,
        "n_valid_bins": int(finite.size),
    }


def density_figures(view: SlideView, grid: dict, out: Path, settings: dict) -> dict:
    note = (
        f"{grid['bin_um_actual']:.0f} µm bins. Density uses tissue area within each bin. "
        f"Masked if tissue < {100 * settings['min_tissue_fraction']:.0f}% of the bin or fewer than {settings['min_detections']} detected nuclei."
    )
    specs = [
        ("total_density", "density_total.png", "Total nuclear density", "Detected nuclei per mm² of tissue"),
        ("target_density", "density_inflammatory_absolute.png", "Absolute inflammatory density", "Predicted inflammatory nuclei per mm² of tissue"),
        ("target_pct", "abundance_inflammatory_relative.png", "Relative inflammatory abundance", "Predicted inflammatory nuclei (% of all detected nuclei)"),
    ]
    stats = {}
    for key, fname, title, label in specs:
        fig, ax = plt.subplots(figsize=(9.5, 12.5), dpi=DPI, constrained_layout=True)
        stats[key] = density_panel(fig, ax, view, grid, key, title, label, settings)
        fig.supxlabel(note.replace(" Masked", "\nMasked"), fontsize=10, color="#333333")
        fig.savefig(out / fname, dpi=DPI)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(17, 12), dpi=DPI, constrained_layout=True)
    density_panel(fig, axes[0], view, grid, "target_density", "A. Absolute inflammatory density (nuclei/mm²)", specs[1][3], settings)
    density_panel(fig, axes[1], view, grid, "target_pct", "B. Relative inflammatory abundance (% of detected nuclei)", specs[2][3], settings)
    fig.suptitle("Inflammatory predictions: absolute density versus relative abundance", fontsize=17, weight="bold")
    fig.supxlabel(note, fontsize=11, color="#333333")
    fig.savefig(out / "inflammatory_absolute_vs_relative.png", dpi=DPI)
    plt.close(fig)
    return stats


def palette_key(palette: Palette, path: Path):
    names = palette.draw_order()
    fig, ax = plt.subplots(figsize=(8, 0.8 * len(names) + 1), dpi=DPI)
    ax.set_xlim(0, 10)
    ax.set_ylim(len(names), 0)
    ax.axis("off")
    for i, name in enumerate(names):
        style = palette.classes[name]
        y = i + 0.5
        if style["mpl_marker"] == "x":
            ax.scatter([0.5], [y], s=260, marker="x", c=[style["hex"]], linewidths=2.5)
        else:
            ax.scatter([0.5], [y], s=260, marker=style["mpl_marker"], c=[style["hex"]], edgecolors="black", linewidths=1.2)
        ax.add_patch(plt.Rectangle((1.3, y - 0.3), 1.4, 0.6, facecolor=style["hex"], edgecolor="#222222", hatch=style["hatch"]))
        ax.text(3.1, y, f"{name}   {style['hex']}   {style['marker']}", va="center", fontsize=13)
    ax.set_title("Research visualization palette", fontsize=15, weight="bold", loc="left")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def vision_sheet(source: Path, path: Path, title: str, max_width: int = 700):
    image = Image.open(source).convert("RGB")
    if image.width > max_width:
        image = image.resize((max_width, int(image.height * max_width / image.width)), Image.Resampling.LANCZOS)
    arr = np.array(image)
    modes = ["original", "protanopia", "deuteranopia", "grayscale"]
    aspect = arr.shape[0] / arr.shape[1]
    fig, axes = plt.subplots(1, 4, figsize=(20, 5 * aspect + 1.2), dpi=DPI, constrained_layout=True)
    for ax, mode in zip(axes, modes):
        ax.imshow(simulate_vision(arr, mode))
        ax.set_title(mode.capitalize(), fontsize=14)
        ax.axis("off")
    fig.suptitle(title, fontsize=16, weight="bold")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--palette", type=Path, default=None, help="Optional palette YAML overriding the configured palette")
    parser.add_argument("--marker-scale", type=float, default=None, help="Multiply all overview marker sizes")
    parser.add_argument("--colormap", default=None, help="Sequential density colormap, e.g. cividis, inferno, magma")
    args = parser.parse_args()
    cfg = load_config(args.config)
    vis = cfg.get("visualization") or {}
    palette_path = args.palette or (cfg["_root"] / vis.get("palette_path", DEFAULT_PALETTE_PATH))
    overrides = dict(vis.get("overrides") or {})
    if args.marker_scale is not None:
        overrides["marker_scale"] = args.marker_scale
    if args.colormap is not None:
        overrides["density"] = {**(overrides.get("density") or {}), "colormap": args.colormap}
    palette = load_palette(palette_path, overrides)

    root = ensure_dir(cfg["output_dir"] / "figures" / vis.get("accessible_subdir", "accessible"))
    out = ensure_dir(root / "spatial_maps")
    review = ensure_dir(root / "accessibility_review")

    cells = load_json(prediction_paths(cfg)["cells_json"])["cells"]
    slide = openslide.OpenSlide(str(cfg["slide_path"]))
    mpp = float(slide.properties["openslide.mpp-x"])
    level = int(cfg["tissue_mask_level"])
    downsample = float(slide.level_downsamples[level])
    level_w, level_h = slide.level_dimensions[level]
    rgb = np.array(slide.read_region((0, 0), level, (level_w, level_h)).convert("RGB"))
    mask = tissue_mask_from_rgb(rgb)
    view = SlideView(rgb, mask, mpp, downsample, cells, palette)
    names = view.populated()

    palette_key(palette, root / "palette_key.png")
    with (root / "qupath_colors.json").open("w") as handle:
        json.dump({name: palette.hex(name) for name in palette.draw_order()}, handle, indent=2)
    subtitle = f"{cfg['slide_stem']}  |  n = {len(cells):,} nuclei  |  rarer classes are drawn on top  |  model predictions, not a diagnosis"
    backgrounds = [
        ("he", "all_classes_he.png", "All predicted nuclei on original H&E"),
        ("faded", "all_classes_faded_grayscale.png", "All predicted nuclei on faded grayscale H&E"),
        ("outline", "all_classes_tissue_outline.png", "All predicted nuclei with tissue outlines"),
        ("white", "all_classes_coordinates_only.png", "All predicted nuclei, coordinates only"),
    ]
    for kind, fname, title in backgrounds:
        single_map(view, kind, names, title, subtitle, out / fname)

    total = len(cells)
    for name in names:
        n = view.counts[name]
        sub = f"n = {n:,} ({100.0 * n / total:.2f}% of detected nuclei)"
        single_map(view, "faded", [name], f"Predicted {name.lower()} nuclei", sub, out / f"class_{name.lower()}.png")
        single_map(view, "outline", [name], f"Predicted {name.lower()} nuclei", sub, out / f"class_{name.lower()}_monochrome.png", monochrome=True)

    side_by_side(view, names, out / "classes_side_by_side.png")
    side_by_side(view, names, out / "classes_side_by_side_monochrome.png", monochrome=True)

    if view.counts.get("Neoplastic", 0):
        center = np.median(view.xy[view.labels == "Neoplastic"], axis=0)
        detail_map(view, slide, downsample, center, 0.6, out / "marker_shape_detail.png")
    slide.close()

    settings = {
        "colormap": palette.density.get("colormap", "cividis"),
        "min_tissue_fraction": float(palette.density.get("min_tissue_fraction", 0.5)),
        "min_detections": int(palette.density.get("min_detections", 10)),
        "vmax_percentile": float(palette.density.get("vmax_percentile", 99.0)),
        "masked_color": palette.density.get("masked_color", "#F2F2F2"),
        "masked_hatch_color": palette.density.get("masked_hatch_color", "#9A9A9A"),
    }
    grid = density_grid(mask, view.xy, view.labels, view.mpp_level, float(cfg["density_bin_um"]),
                        settings["min_tissue_fraction"], settings["min_detections"])
    density_stats = density_figures(view, grid, out, settings)

    with (out / "density_bins.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["bin_row", "bin_col", "x0_um", "y0_um", "tissue_mm2", "n_total", "n_inflammatory",
                         "valid", "total_density_per_mm2", "inflammatory_density_per_mm2", "inflammatory_pct"])
        bin_um = grid["bin_um_actual"]
        for r, c in zip(*np.nonzero(grid["tissue_mm2"] > 0)):
            valid = bool(grid["valid"][r, c])
            writer.writerow([r, c, c * bin_um, r * bin_um, grid["tissue_mm2"][r, c], grid["total"][r, c], grid["target"][r, c], valid,
                             *(grid[k][r, c] if valid else "" for k in ("total_density", "target_density", "target_pct"))])

    for src, title in [
        (root / "palette_key.png", "Palette under simulated color vision"),
        (out / "all_classes_he.png", "Original H&E background under simulated color vision"),
        (out / "all_classes_faded_grayscale.png", "Faded grayscale background under simulated color vision"),
        (out / "all_classes_tissue_outline.png", "Tissue-outline map under simulated color vision"),
        (out / "marker_shape_detail.png", "Marker-shape detail under simulated color vision"),
        (out / "inflammatory_absolute_vs_relative.png", "Density maps under simulated color vision"),
    ]:
        if src.exists():
            vision_sheet(src, review / f"sim_{src.name}", title)

    legacy_map = cfg["output_dir"] / "figures" / "whole_slide" / "B_all_nuclei.png"
    if legacy_map.exists():
        vision_sheet(legacy_map, review / "sim_legacy_B_all_nuclei.png", "Legacy Phase 5A map under simulated color vision")

    populated_colors = {name: palette.classes[name]["color"] for name in names}
    legacy_colors = {name: cfg["legacy_class_colors"][name] for name in names}
    tissue_bg = tuple(int(v) for v in np.median(rgb[mask], axis=0))
    differences = {}
    for mode in ["original", "protanopia", "deuteranopia", "grayscale"]:
        differences[mode] = {
            "accessible": pairwise_color_differences(populated_colors, mode),
            "legacy": pairwise_color_differences(legacy_colors, mode),
            "accessible_vs_he_tissue": {
                name: pairwise_color_differences({name: color, "H&E": tissue_bg}, mode)[f"{name} vs H&E"]
                for name, color in populated_colors.items()
            },
        }

    tissue_bins = grid["tissue_mm2"] > 0
    summary = {
        "palette": palette.name,
        "classes": {
            name: {k: (to_hex(v) if isinstance(v, tuple) else v) for k, v in style.items()}
            for name, style in palette.classes.items()
        },
        "draw_order": names,
        "counts": dict(view.counts),
        "level": level,
        "density": {
            **settings,
            "bin_um_actual": grid["bin_um_actual"],
            "n_bins_with_tissue": int(tissue_bins.sum()),
            "n_valid_bins": int(grid["valid"].sum()),
            "n_masked_insufficient_tissue": int((tissue_bins & ~grid["enough_tissue"]).sum()),
            "n_masked_insufficient_detections": int((grid["enough_tissue"] & ~grid["enough_detections"]).sum()),
            "n_on_tissue_nuclei": int(grid["total"].sum()),
            "n_on_tissue_inflammatory": int(grid["target"].sum()),
            "maps": density_stats,
        },
        "median_he_tissue_color": to_hex(tissue_bg),
        "ciede2000": differences,
    }
    with (root / "accessible_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps({k: summary[k] for k in ("draw_order", "density", "median_he_tissue_color", "ciede2000")}, indent=2))
    print("wrote", root)


if __name__ == "__main__":
    main()
