#!/usr/bin/env python3
"""Flag candidate segmentation issues without changing CellViT++ outputs."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import openslide
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

from phase5a_common import (
    figure_dir,
    add_title,
    class_name,
    draw_scale_bar,
    load_config,
    load_json,
    prediction_paths,
    um_to_px,
)
from viz_palette import draw_class_contour


def contour_metrics(cell, mpp):
    poly = Polygon(cell["contour"])
    valid = bool(poly.is_valid) and (not poly.is_empty) and poly.area > 0
    area_um2 = float(poly.area) * mpp * mpp if valid else np.nan
    peri = float(poly.length) * mpp if valid else np.nan
    minx, miny, maxx, maxy = poly.bounds if valid else (0, 0, 0, 0)
    width = max(maxx - minx, 1e-6)
    height = max(maxy - miny, 1e-6)
    aspect = float(max(width, height) / min(width, height)) if valid else np.nan
    circularity = (
        float(4.0 * np.pi * poly.area / (poly.length ** 2)) if valid and poly.length > 0 else np.nan
    )
    return {
        "valid": valid,
        "area_um2": area_um2,
        "aspect_ratio": aspect,
        "circularity": circularity,
        "reason_invalid": None if valid else (poly.is_empty and "empty" or "invalid"),
    }


def render_example(slide, cell, mpp, color, crop_um=64.0, palette=None):
    crop_px = um_to_px(crop_um, mpp)
    cx, cy = cell["centroid"]
    x = min(max(0, int(cx - crop_px / 2)), slide.dimensions[0] - crop_px)
    y = min(max(0, int(cy - crop_px / 2)), slide.dimensions[1] - crop_px)
    image = slide.read_region((x, y), 0, (crop_px, crop_px)).convert("RGB")
    outlined = image.copy()
    draw = ImageDraw.Draw(outlined, "RGBA")
    contour = [(pt[0] - x, pt[1] - y) for pt in cell["contour"]]
    draw_class_contour(draw, contour, color, width=2, palette=palette)
    canvas = Image.new("RGB", (crop_px * 2 + 8, crop_px), (255, 255, 255))
    canvas.paste(image, (0, 0))
    canvas.paste(outlined, (crop_px + 8, 0))
    draw_scale_bar(canvas, mpp, 20.0)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = figure_dir(cfg, "qc")
    cells = load_json(prediction_paths(cfg)["cells_json"])["cells"]
    colors = cfg["class_colors"]
    slide = openslide.OpenSlide(str(cfg["slide_path"]))
    mpp = float(slide.properties["openslide.mpp-x"])

    records = []
    for i, cell in enumerate(cells, start=1):
        metrics = contour_metrics(cell, mpp)
        records.append({"index": i, "cell": cell, **metrics, "class": class_name(cell["type"])})

    valid = [r for r in records if r["valid"]]
    areas = np.array([r["area_um2"] for r in valid])
    q1, q3 = np.percentile(areas, [25, 75])
    iqr = q3 - q1
    large_cut = q3 + 3 * iqr
    small_cut = max(0.0, q1 - 3 * iqr)
    aspect_cut = np.percentile([r["aspect_ratio"] for r in valid], 99)

    flags = {
        "invalid_self_intersecting_or_empty": [r for r in records if not r["valid"]],
        "unusually_large": [r for r in valid if r["area_um2"] > large_cut],
        "unusually_small": [r for r in valid if r["area_um2"] < small_cut],
        "highly_elongated": [r for r in valid if r["aspect_ratio"] >= aspect_cut],
        "low_circularity_candidate_merged": [
            r for r in valid if r["circularity"] < 0.55 and r["area_um2"] > np.median(areas)
        ],
        "small_fragment_candidate_split": [
            r for r in valid if r["area_um2"] < np.percentile(areas, 2)
        ],
        "patch_margin_or_border": [r for r in records if int(r["cell"].get("cell_status", 0)) != 0],
    }

    summary = {
        "n_nuclei": len(records),
        "n_invalid": len(flags["invalid_self_intersecting_or_empty"]),
        "area_q1": float(q1),
        "area_q3": float(q3),
        "large_cut_um2": float(large_cut),
        "small_cut_um2": float(small_cut),
        "aspect_p99": float(aspect_cut),
        "flags": {},
        "note": (
            "These flags are automatic candidate screens. They are not confirmed "
            "segmentation errors unless visually reviewed."
        ),
    }
    for name, items in flags.items():
        by_class = Counter(item["class"] for item in items)
        summary["flags"][name] = {"n": len(items), "by_class": dict(by_class)}
        if not items:
            continue
        example = items[0]["cell"]
        panel = render_example(slide, example, mpp, colors[class_name(example["type"])], palette=cfg["palette"])
        panel = add_title(
            panel,
            name.replace("_", " "),
            f"Candidate example at centroid {example['centroid']}. Not a confirmed error.",
        )
        panel.save(out / f"{name}.png")

    # Extra invalid examples, up to 6, for visual review.
    invalid_sheet = []
    for item in flags["invalid_self_intersecting_or_empty"][:6]:
        invalid_sheet.append(
            render_example(slide, item["cell"], mpp, colors[item["class"]], palette=cfg["palette"])
        )
    if invalid_sheet:
        w, h = invalid_sheet[0].size
        sheet = Image.new("RGB", (w, h * len(invalid_sheet) + 8 * (len(invalid_sheet) - 1)), (255, 255, 255))
        for i, panel in enumerate(invalid_sheet):
            sheet.paste(panel, (0, i * (h + 8)))
        sheet = add_title(sheet, "Invalid contour examples", "Automatic Shapely validity failures.")
        sheet.save(out / "invalid_examples.png")

    with (cfg["output_dir"] / "segmentation_qc_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    slide.close()
    print(json.dumps(summary["flags"], indent=2))


if __name__ == "__main__":
    main()
