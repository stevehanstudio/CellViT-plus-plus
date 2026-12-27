#!/usr/bin/env python3
"""Extended segmentation QC with valid/invalid galleries and quantified flags."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import openslide
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from phase5a_common import (
    figure_dir,
    add_title,
    class_name,
    draw_scale_bar,
    ensure_dir,
    load_config,
    load_json,
    prediction_paths,
    tissue_mask_from_rgb,
)
from viz_palette import draw_class_contour
from phase5a_geometry import clamp_origin, contour_validity, polygon_morphology, um_to_px


def render_example(slide, cell, mpp, color, crop_um=64.0, palette=None):
    crop_px = um_to_px(crop_um, mpp)
    cx, cy = cell["centroid"]
    x, y = clamp_origin(
        int(cx - crop_px / 2),
        int(cy - crop_px / 2),
        crop_px,
        crop_px,
        slide.dimensions[0],
        slide.dimensions[1],
    )
    image = slide.read_region((x, y), 0, (crop_px, crop_px)).convert("RGB")
    outlined = image.copy()
    draw = ImageDraw.Draw(outlined, "RGBA")
    contour = [(pt[0] - x, pt[1] - y) for pt in cell["contour"]]
    draw_class_contour(draw, contour, color, width=1 if palette is None else 2, palette=palette)
    canvas = Image.new("RGB", (crop_px * 2 + 8, crop_px), (255, 255, 255))
    canvas.paste(image, (0, 0))
    canvas.paste(outlined, (crop_px + 8, 0))
    draw_scale_bar(canvas, mpp, 20.0)
    return canvas


def sheet(images, title, subtitle, out_path):
    if not images:
        return
    w, h = images[0].size
    canvas = Image.new("RGB", (w, h * len(images) + 8 * (len(images) - 1)), (255, 255, 255))
    for i, panel in enumerate(images):
        canvas.paste(panel, (0, i * (h + 8)))
    canvas = add_title(canvas, title, subtitle)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = figure_dir(cfg, "qc_extended")
    table_dir = ensure_dir(cfg["output_dir"] / "qc_extended")
    cells = load_json(prediction_paths(cfg)["cells_json"])["cells"]
    colors = cfg["class_colors"]
    slide = openslide.OpenSlide(str(cfg["slide_path"]))
    mpp = float(slide.properties["openslide.mpp-x"])

    level = int(cfg["tissue_mask_level"])
    downsample = float(slide.level_downsamples[level])
    level_w, level_h = slide.level_dimensions[level]
    rgb = np.array(slide.read_region((0, 0), level, (level_w, level_h)).convert("RGB"))
    mask = tissue_mask_from_rgb(rgb)
    dist_to_bg = distance_transform_edt(mask) * downsample * mpp
    gray = rgb.astype(np.float32).mean(axis=2)

    records = []
    reason_counts = Counter()
    for i, cell in enumerate(cells, start=1):
        validity = contour_validity(cell["contour"])
        metrics = polygon_morphology(cell["contour"], mpp) if validity["valid"] else {"valid": False}
        lx = min(max(int(cell["centroid"][0] / downsample), 0), level_w - 1)
        ly = min(max(int(cell["centroid"][1] / downsample), 0), level_h - 1)
        rec = {
            "cell_index": i,
            "class": class_name(cell["type"]),
            "valid": validity["valid"],
            "invalid_reason": validity["reason"],
            "area_um2": metrics.get("area_um2", np.nan),
            "aspect_ratio": metrics.get("aspect_ratio", np.nan),
            "circularity": metrics.get("circularity", np.nan),
            "eccentricity": metrics.get("eccentricity", np.nan),
            "cell_status": int(cell.get("cell_status", 0)),
            "distance_to_background_um": float(dist_to_bg[ly, lx]),
            "local_dark": bool(gray[ly, lx] < 70),
            "cell": cell,
        }
        if not validity["valid"]:
            reason = validity["reason"] or "invalid"
            if "Self-intersection" in reason or "self-intersection" in reason.lower():
                reason_counts["self_intersection"] += 1
            else:
                reason_counts[reason] += 1
        records.append(rec)

    valid = [r for r in records if r["valid"]]
    areas = np.array([r["area_um2"] for r in valid])
    q1, q3 = np.percentile(areas, [25, 75])
    iqr = q3 - q1
    flags = {
        "invalid": [r for r in records if not r["valid"]],
        "extremely_small": [r for r in valid if r["area_um2"] < np.percentile(areas, 1)],
        "extremely_large": [r for r in valid if r["area_um2"] > q3 + 3 * iqr],
        "unusual_aspect_ratio": [r for r in valid if r["aspect_ratio"] >= np.percentile([r["aspect_ratio"] for r in valid], 99)],
        "candidate_merged": [r for r in valid if r["circularity"] < 0.45 and r["area_um2"] > np.median(areas)],
        "candidate_fragmented": [r for r in valid if r["area_um2"] < np.percentile(areas, 2)],
        "artifact_prone_edge_or_dark": [
            r for r in records if r["distance_to_background_um"] < 25.0 or r["local_dark"]
        ],
        "patch_margin_or_border": [r for r in records if r["cell_status"] != 0],
    }

    rng = np.random.default_rng(int(cfg["random_seed"]))
    invalid_examples = flags["invalid"][:8]
    valid_pool = [r for r in valid if r["class"] == "Connective"]
    valid_idx = rng.choice(len(valid_pool), size=min(4, len(valid_pool)), replace=False)
    valid_examples = [valid_pool[i] for i in valid_idx]

    sheet(
        [render_example(slide, item["cell"], mpp, colors[item["class"]], palette=cfg["palette"]) for item in valid_examples],
        "Valid contour examples",
        "Computationally valid Shapely polygons. Left: H&E. Right: thin contour.",
        out / "valid_contour_gallery.png",
    )
    sheet(
        [render_example(slide, item["cell"], mpp, colors[item["class"]], palette=cfg["palette"]) for item in invalid_examples],
        "Invalid contour examples",
        "Automatic validity failures. These are QC flags, not confirmed segmentation errors.",
        out / "invalid_contour_gallery.png",
    )
    for name in ["extremely_large", "extremely_small", "unusual_aspect_ratio", "candidate_merged", "candidate_fragmented", "artifact_prone_edge_or_dark"]:
        items = flags[name][:6]
        sheet(
            [render_example(slide, item["cell"], mpp, colors[item["class"]], palette=cfg["palette"]) for item in items],
            name.replace("_", " "),
            "Candidate QC screen. Not a confirmed segmentation error unless visually reviewed.",
            out / f"{name}.png",
        )

    summary = {
        "n_nuclei": len(records),
        "n_invalid": len(flags["invalid"]),
        "invalid_reasons": dict(reason_counts),
        "flags": {},
        "note": "Flags are automatic candidate screens. Original contours were preserved.",
    }
    for name, items in flags.items():
        summary["flags"][name] = {
            "n": len(items),
            "by_class": dict(Counter(item["class"] for item in items)),
        }
    with (table_dir / "qc_extended_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)

    csv_path = table_dir / "qc_flags.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "cell_index",
                "class",
                "valid",
                "invalid_reason",
                "area_um2",
                "aspect_ratio",
                "circularity",
                "eccentricity",
                "cell_status",
                "distance_to_background_um",
                "local_dark",
            ],
        )
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec[k] for k in writer.fieldnames})
    slide.close()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
