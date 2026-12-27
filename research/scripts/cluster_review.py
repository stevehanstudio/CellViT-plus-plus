#!/usr/bin/env python3
"""Cluster review panels and per-HROI classification tables."""

from __future__ import annotations

import argparse
import csv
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
    ensure_dir,
    load_config,
    load_font,
    load_json,
    overlay_legend,
    prediction_paths,
)
from phase5a_geometry import clamp_origin, px_to_um, um_to_px
from spatial_cluster import dbscan_labels
from viz_palette import draw_class_contour, ordered_cells, palette_of


def nuclei_in_box(cells, x0, y0, x1, y1):
    selected = []
    for idx, cell in enumerate(cells):
        x, y = cell["centroid"]
        if x0 <= x < x1 and y0 <= y < y1:
            selected.append((idx, cell))
    return selected


def class_counts(indexed_cells):
    counts = Counter(class_name(cell["type"]) for _, cell in indexed_cells)
    total = len(indexed_cells)
    table = {"n_nuclei": total}
    for name in CLASS_ORDER:
        n = int(counts.get(name, 0))
        table[f"n_{name.lower()}"] = n
        table[f"pct_{name.lower()}"] = (100.0 * n / total) if total else 0.0
    return table


def draw_contours(image, indexed_cells, origin, colors, class_filter=None, numbered=None):
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    font = load_font(14)
    ox, oy = origin
    palette = palette_of(colors)
    items = ordered_cells(indexed_cells, colors, lambda item: class_name(item[1]["type"]))
    for idx, cell in items:
        name = class_name(cell["type"])
        if class_filter is not None and name not in class_filter:
            continue
        contour = [(pt[0] - ox, pt[1] - oy) for pt in cell["contour"]]
        x = cell["centroid"][0] - ox
        y = cell["centroid"][1] - oy
        if palette is not None:
            draw_class_contour(draw, contour, colors[name], width=2, palette=palette)
            if numbered is not None and idx in numbered:
                draw.text((x + 4, y - 8), str(numbered[idx]), fill=(0, 0, 0), font=font, stroke_width=2, stroke_fill=(255, 255, 255))
            continue
        if len(contour) >= 3:
            draw.line(contour + [contour[0]], fill=colors[name], width=1)
        if numbered is not None and idx in numbered:
            draw.text((x + 4, y - 8), str(numbered[idx]), fill=colors["Neoplastic"], font=font)
    return canvas


def panel_grid(panels, titles, footer):
    cols = 3
    rows = int(np.ceil(len(panels) / cols))
    title_h = 28
    cell_w = max(panel.size[0] for panel in panels)
    cell_h = max(panel.size[1] for panel in panels)
    canvas = Image.new("RGB", (cols * cell_w, rows * (cell_h + title_h)), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = load_font(16)
    for i, (panel, title) in enumerate(zip(panels, titles)):
        r, c = divmod(i, cols)
        x = c * cell_w
        y = r * (cell_h + title_h)
        canvas.paste(panel, (x, y + title_h))
        draw.text((x + 8, y + 6), title, fill=(20, 20, 20), font=font)
    return add_title(canvas, "Primary neoplastic-prediction cluster", footer)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = figure_dir(cfg, "neoplastic")
    table_dir = ensure_dir(cfg["output_dir"] / "neoplastic")
    roi_dir = ensure_dir(cfg["output_dir"] / "roi_panels_4")
    cells = load_json(prediction_paths(cfg)["cells_json"])["cells"]
    colors = cfg["class_colors"]
    rois = json.loads((cfg["output_dir"] / "roi_panels_4" / "histology_roi_summary.json").read_text())
    neoplastic_table = cfg["output_dir"] / "neoplastic" / "neoplastic_predictions.csv"
    if not neoplastic_table.exists():
        raise FileNotFoundError("Run neoplastic_review.py before cluster_review.py")

    slide = openslide.OpenSlide(str(cfg["slide_path"]))
    mpp = float(slide.properties["openslide.mpp-x"])
    slide_w, slide_h = slide.dimensions

    hroi_rows = []
    for roi in rois:
        local = nuclei_in_box(
            cells,
            roi["x_px"],
            roi["y_px"],
            roi["x_px"] + roi["width_px"],
            roi["y_px"] + roi["height_px"],
        )
        counts = class_counts(local)
        hroi_rows.append(
            {
                "roi_id": roi["roi_id"],
                "reason": roi["reason"],
                "x_px": roi["x_px"],
                "y_px": roi["y_px"],
                "width_um": roi["width_um"],
                "height_um": roi["height_um"],
                **counts,
            }
        )
    hroi_csv = roi_dir / "hroi_class_counts.csv"
    with hroi_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(hroi_rows[0].keys()))
        writer.writeheader()
        writer.writerows(hroi_rows)
    with (roi_dir / "hroi_class_counts.json").open("w") as handle:
        json.dump(hroi_rows, handle, indent=2)

    with neoplastic_table.open() as handle:
        neoplastic_rows = list(csv.DictReader(handle))
    cluster_members = [row for row in neoplastic_rows if row.get("cluster_label") not in (None, "", "-1")]
    if not cluster_members:
        raise RuntimeError("No spatial cluster members were found")
    xs = np.array([float(row["centroid_x_px"]) for row in cluster_members])
    ys = np.array([float(row["centroid_y_px"]) for row in cluster_members])
    cx = int(round((xs.min() + xs.max()) / 2.0))
    cy = int(round((ys.min() + ys.max()) / 2.0))
    pad_px = um_to_px(40.0, mpp)
    tight_w = int(np.ceil(xs.max() - xs.min())) + 2 * pad_px
    tight_h = int(np.ceil(ys.max() - ys.min())) + 2 * pad_px
    side = max(tight_w, tight_h, um_to_px(120.0, mpp))
    zx, zy = clamp_origin(cx - side // 2, cy - side // 2, side, side, slide_w, slide_h)
    crop = slide.read_region((zx, zy), 0, (side, side)).convert("RGB")
    local = nuclei_in_box(cells, zx, zy, zx + side, zy + side)

    neoplastic_cells = [(idx, cell) for idx, cell in enumerate(cells) if class_name(cell["type"]) == "Neoplastic"]
    numbered = {}
    for row in neoplastic_rows:
        numbered[int(row["cell_index"]) - 1] = int(row["id"])

    panel_a = crop.copy()
    panel_b = draw_contours(crop, local, (zx, zy), {name: (30, 30, 30) for name in CLASS_ORDER})
    panel_c = draw_contours(crop, local, (zx, zy), colors)
    overlay_legend(panel_c, Counter(class_name(cell["type"]) for _, cell in local), colors)
    panel_d = draw_contours(crop, local, (zx, zy), colors, class_filter={"Neoplastic"})
    panel_e = draw_contours(crop, neoplastic_cells, (zx, zy), colors, class_filter={"Neoplastic"}, numbered=numbered)
    for panel in (panel_a, panel_b, panel_c, panel_d, panel_e):
        draw_scale_bar(panel, mpp, 25.0)

    context_side = um_to_px(400.0, mpp)
    ctx_x, ctx_y = clamp_origin(cx - context_side // 2, cy - context_side // 2, context_side, context_side, slide_w, slide_h)
    context = slide.read_region((ctx_x, ctx_y), 0, (context_side, context_side)).convert("RGB")
    context_local = nuclei_in_box(cells, ctx_x, ctx_y, ctx_x + context_side, ctx_y + context_side)
    panel_f = draw_contours(context, context_local, (ctx_x, ctx_y), colors, class_filter={"Neoplastic"}, numbered=numbered)
    draw_scale_bar(panel_f, mpp, 50.0)
    panel_f.save(out / "neoplastic_cluster_context.png")

    close_fig = panel_grid(
        [panel_a, panel_b, panel_c, panel_d, panel_e],
        [
            "A. Original H&E",
            "B. All segmentation contours",
            "C. Predicted classifications",
            "D. Neoplastic predictions only",
            "E. Numbered neoplastic predictions",
        ],
        (
            f"A-E origin x={zx} y={zy} px, window {px_to_um(side, mpp):.0f} µm. "
            "Spatial concentration is not a diagnosis."
        ),
    )
    # Place the wider context panel below the aligned close-up panels.
    context_display = panel_f.resize((close_fig.width, close_fig.width), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (close_fig.width, close_fig.height + context_display.height + 28), (255, 255, 255))
    canvas.paste(close_fig, (0, 0))
    canvas.paste(context_display, (0, close_fig.height + 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, close_fig.height + 6), "F. Surrounding tissue context, 400 µm field", fill=(20, 20, 20), font=load_font(16))
    canvas.save(out / "neoplastic_cluster_panels.png")

    hroi13 = next(row for row in hroi_rows if row["roi_id"] == "HROI-13")
    summary = {
        "hroi13_independent_counts": hroi13,
        "cluster_window_px": {"x": zx, "y": zy, "side": side},
        "context_window_px": {"x": ctx_x, "y": ctx_y, "side": context_side},
        "n_cluster_members": len(cluster_members),
        "cluster_member_ids": [int(row["id"]) for row in cluster_members],
        "window_class_counts": class_counts(local),
        "context_class_counts": class_counts(context_local),
    }
    with (table_dir / "cluster_review_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    slide.close()
    print(json.dumps(summary, indent=2))
    print("wrote", hroi_csv)


if __name__ == "__main__":
    main()
