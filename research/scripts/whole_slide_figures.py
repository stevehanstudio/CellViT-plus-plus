#!/usr/bin/env python3
"""Generate whole-slide overview figures from existing CellViT++ predictions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import openslide
from PIL import Image, ImageDraw

from phase5a_common import (
    figure_dir,
    CLASS_ORDER,
    add_title,
    class_name,
    draw_scale_bar,
    load_config,
    load_json,
    overlay_legend,
    prediction_paths,
    tissue_mask_from_rgb,
    um_to_px,
)
from viz_palette import draw_class_marker, draw_marker, ordered_cells, palette_of


def scatter_nuclei(base: Image.Image, cells: list[dict], downsample: float, colors, radius: int) -> Image.Image:
    canvas = base.copy()
    draw = ImageDraw.Draw(canvas, "RGBA")
    palette = palette_of(colors)
    if palette is not None:
        for cell in ordered_cells(cells, colors, lambda c: class_name(c["type"])):
            name = class_name(cell["type"])
            style = palette.classes[name]
            x = cell["centroid"][0] / downsample
            y = cell["centroid"][1] / downsample
            if style["halo_color"] is not None:
                draw_class_marker(draw, x, y, name, colors, size=style["size_px"])
            else:
                draw_marker(draw, x, y, style["marker"], style["size_px"], colors[name] + (int(255 * style["alpha"]),))
        return canvas
    for cell in cells:
        x = cell["centroid"][0] / downsample
        y = cell["centroid"][1] / downsample
        color = colors[class_name(cell["type"])]
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=color + (180,))
    return canvas


def density_image(
    mask: np.ndarray,
    cells: list[dict],
    downsample: float,
    mpp_level: float,
    bin_um: float,
    class_filter: str | None,
    title: str,
    subtitle: str,
    out_path: Path,
    colormap: str | None = None,
) -> dict:
    bin_px = max(1, int(round(bin_um / mpp_level)))
    h, w = mask.shape
    n_y = int(np.ceil(h / bin_px))
    n_x = int(np.ceil(w / bin_px))
    counts = np.zeros((n_y, n_x), dtype=np.float64)
    tissue = np.zeros((n_y, n_x), dtype=np.float64)
    for iy in range(n_y):
        for ix in range(n_x):
            y0, y1 = iy * bin_px, min(h, (iy + 1) * bin_px)
            x0, x1 = ix * bin_px, min(w, (ix + 1) * bin_px)
            tissue[iy, ix] = mask[y0:y1, x0:x1].sum()
    for cell in cells:
        name = class_name(cell["type"])
        if class_filter is not None and name != class_filter:
            continue
        x = int(cell["centroid"][0] / downsample)
        y = int(cell["centroid"][1] / downsample)
        if 0 <= x < w and 0 <= y < h and mask[y, x]:
            counts[min(n_y - 1, y // bin_px), min(n_x - 1, x // bin_px)] += 1
    pixel_area_um2 = mpp_level * mpp_level
    density = np.full_like(counts, np.nan)
    # Require a majority-tissue bin so edge slivers do not inflate density.
    valid = tissue >= 0.50 * (bin_px * bin_px)
    tissue_area_mm2 = tissue * pixel_area_um2 / 1e6
    density[valid] = counts[valid] / np.maximum(tissue_area_mm2[valid], 1e-12)

    finite = density[np.isfinite(density)]
    vmax = float(np.percentile(finite, 99)) if finite.size else 1.0
    vmax = max(vmax, 1.0)
    if colormap is not None:
        from matplotlib import colormaps

        cmap_rgb = (colormaps[colormap](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    heat = np.zeros((h, w, 3), dtype=np.uint8)
    heat[:] = 245
    for iy in range(n_y):
        for ix in range(n_x):
            y0, y1 = iy * bin_px, min(h, (iy + 1) * bin_px)
            x0, x1 = ix * bin_px, min(w, (ix + 1) * bin_px)
            if not valid[iy, ix]:
                heat[y0:y1, x0:x1] = (235, 235, 235)
                continue
            t = min(1.0, density[iy, ix] / vmax)
            if colormap is None:
                heat[y0:y1, x0:x1] = (
                    int(255 * t),
                    int(80 + 80 * (1 - t)),
                    int(255 * (1 - t)),
                )
            else:
                heat[y0:y1, x0:x1] = cmap_rgb[int(round(255 * t))]
            heat[y0:y1, x0:x1][~mask[y0:y1, x0:x1]] = (245, 245, 245)
    image = Image.fromarray(heat, mode="RGB")
    draw_scale_bar(image, mpp_level, 1000.0)
    image = add_title(image, title, subtitle + f" Color scale saturates at {vmax:.1f} nuclei/mm² tissue.")
    image.save(out_path)
    tissue_area = float(mask.sum() * pixel_area_um2 / 1e6)
    n = int(counts.sum())
    return {
        "n_nuclei": n,
        "tissue_area_mm2": tissue_area,
        "mean_density_per_mm2": (n / tissue_area) if tissue_area else None,
        "bin_um": bin_um,
        "vmax_p99": vmax,
        "path": str(out_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = figure_dir(cfg, "whole_slide")
    paths = prediction_paths(cfg)
    cells = load_json(paths["cells_json"])["cells"]
    counts = Counter(class_name(cell["type"]) for cell in cells)
    colors = cfg["class_colors"]

    slide = openslide.OpenSlide(str(cfg["slide_path"]))
    mpp = float(slide.properties["openslide.mpp-x"])
    level = int(cfg["tissue_mask_level"])
    downsample = float(slide.level_downsamples[level])
    level_w, level_h = slide.level_dimensions[level]
    rgb = np.array(slide.read_region((0, 0), level, (level_w, level_h)).convert("RGB"))
    mask = tissue_mask_from_rgb(rgb)
    he = Image.fromarray(rgb, mode="RGB")
    mpp_level = mpp * downsample

    thumb = he.copy()
    draw_scale_bar(thumb, mpp_level, 1000.0)
    thumb = add_title(
        thumb,
        "A. Original H&E overview",
        f"{cfg['slide_stem']}  |  {mpp:.4f} µm/px  |  level {level}",
    )
    thumb.save(out / "A_he_thumbnail.png")

    overlay = scatter_nuclei(he, cells, downsample, colors, radius=1)
    overlay_legend(overlay, dict(counts), colors)
    draw_scale_bar(overlay, mpp_level, 1000.0)
    overlay = add_title(
        overlay,
        "B. All detected nuclei by predicted class",
        f"n = {len(cells)}  |  connective {counts['Connective']}  inflammatory {counts['Inflammatory']}  neoplastic {counts['Neoplastic']}",
    )
    overlay.save(out / "B_all_nuclei.png")

    for name in CLASS_ORDER:
        subset = [cell for cell in cells if class_name(cell["type"]) == name]
        if not subset:
            continue
        panel = scatter_nuclei(he, subset, downsample, colors, radius=2 if name == "Neoplastic" else 1)
        overlay_legend(panel, {name: len(subset)}, colors)
        draw_scale_bar(panel, mpp_level, 1000.0)
        panel = add_title(
            panel,
            f"C. Predicted {name.lower()} nuclei",
            f"n = {len(subset)} ({100.0 * len(subset) / len(cells):.2f}%)",
        )
        panel.save(out / f"C_{name.lower()}_map.png")

    colormap = cfg["palette"].density.get("colormap", "cividis") if cfg["palette"] is not None else None
    density_stats = {
        "all": density_image(
            mask,
            cells,
            downsample,
            mpp_level,
            float(cfg["density_bin_um"]),
            None,
            "D. Total nuclear density",
            f"Bin size {cfg['density_bin_um']:.0f} µm. Density is nuclei per mm² of tissue inside each bin.",
            out / "D_total_density.png",
            colormap,
        ),
        "inflammatory": density_image(
            mask,
            cells,
            downsample,
            mpp_level,
            float(cfg["density_bin_um"]),
            "Inflammatory",
            "E. Inflammatory-cell density",
            f"Bin size {cfg['density_bin_um']:.0f} µm. Bins with <50% tissue are excluded.",
            out / "E_inflammatory_density.png",
            colormap,
        ),
    }

    neoplastic = [cell for cell in cells if class_name(cell["type"]) == "Neoplastic"]
    neo = scatter_nuclei(he, neoplastic, downsample, colors, radius=4)
    overlay_legend(neo, {"Neoplastic": len(neoplastic)}, colors)
    draw_scale_bar(neo, mpp_level, 1000.0)
    neo = add_title(
        neo,
        "F. Predicted neoplastic cells",
        f"n = {len(neoplastic)} ({100.0 * len(neoplastic) / len(cells):.2f}%). These are model predictions, not a diagnosis.",
    )
    neo.save(out / "F_neoplastic_map.png")

    mask_img = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    mask_img.save(out / "tissue_mask_level2.png")
    summary = {
        "mpp": mpp,
        "level": level,
        "downsample": downsample,
        "counts": dict(counts),
        "n_nuclei": len(cells),
        "density": density_stats,
        "tissue_fraction_level2": float(mask.mean()),
    }
    with (out / "whole_slide_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    slide.close()
    print("wrote whole-slide figures to", out)


if __name__ == "__main__":
    main()
