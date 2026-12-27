#!/usr/bin/env python3
"""Select spatially distinct ROIs and render aligned H&E / overlay panels."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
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
    ensure_dir,
    load_config,
    load_json,
    prediction_paths,
    tissue_mask_from_rgb,
    um_to_px,
)
from viz_palette import draw_class_contour, draw_class_marker, ordered_cells, palette_of


def nuclei_in_box(cells, x0, y0, x1, y1):
    selected = []
    for cell in cells:
        x, y = cell["centroid"]
        if x0 <= x < x1 and y0 <= y < y1:
            selected.append(cell)
    return selected


def composition(cells):
    counts = Counter(class_name(cell["type"]) for cell in cells)
    n = len(cells)
    return counts, n


def far_enough(candidate, chosen, min_dist):
    cx, cy = candidate["cx"], candidate["cy"]
    for other in chosen:
        if (cx - other["cx"]) ** 2 + (cy - other["cy"]) ** 2 < min_dist ** 2:
            return False
    return True


def render_roi_panel(slide, cells, roi, mpp, colors, detail=False):
    width = roi["width_px"]
    height = roi["height_px"]
    he = slide.read_region((roi["x"], roi["y"]), 0, (width, height)).convert("RGB")
    centroids = he.copy()
    contours = he.copy()
    draw_c = ImageDraw.Draw(centroids, "RGBA")
    draw_p = ImageDraw.Draw(contours, "RGBA")
    local = nuclei_in_box(cells, roi["x"], roi["y"], roi["x"] + width, roi["y"] + height)
    radius = 3 if detail else 2
    palette = palette_of(colors)
    for cell in ordered_cells(local, colors, lambda c: class_name(c["type"])):
        name = class_name(cell["type"])
        color = colors[name]
        cx = cell["centroid"][0] - roi["x"]
        cy = cell["centroid"][1] - roi["y"]
        contour = [(pt[0] - roi["x"], pt[1] - roi["y"]) for pt in cell["contour"]]
        if palette is None:
            draw_c.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=color + (220,))
            if len(contour) >= 3:
                draw_p.line(contour + [contour[0]], fill=color + (230,), width=2 if detail else 1)
            continue
        size = palette.roi_size(name) * (1.0 if detail else 1.6)
        draw_class_marker(draw_c, cx, cy, name, colors, size=size)
        draw_class_contour(draw_p, contour, color, width=2 if detail else 1, palette=palette if detail else None)
    bar_um = 100.0 if detail else 250.0
    for panel in (he, centroids, contours):
        draw_scale_bar(panel, mpp, bar_um)
    gap = 12
    canvas = Image.new("RGB", (width * 3 + gap * 2, height), (255, 255, 255))
    canvas.paste(he, (0, 0))
    canvas.paste(centroids, (width + gap, 0))
    canvas.paste(contours, (2 * (width + gap), 0))
    counts, n = composition(local)
    subtitle = (
        f"{roi['roi_id']}  x={roi['x']} y={roi['y']}  "
        f"{roi['width_um']:.0f}×{roi['height_um']:.0f} µm  n={n}  "
        f"C {counts.get('Connective', 0)} / I {counts.get('Inflammatory', 0)} / N {counts.get('Neoplastic', 0)}  "
        f"{roi['reason']}"
    )
    title = "Tissue context" if not detail else "Cellular detail"
    return add_title(canvas, title, subtitle), local, counts


def write_roi_geojson(path: Path, rois: list[dict]) -> None:
    features = []
    for roi in rois:
        x, y, w, h = roi["x"], roi["y"], roi["width_px"], roi["height_px"]
        ring = [[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]]
        features.append(
            {
                "type": "Feature",
                "id": roi["roi_id"],
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {
                    "objectType": "annotation",
                    "classification": {"name": roi["reason"], "color": [255, 215, 0]},
                    "name": roi["roi_id"],
                },
            }
        )
    with path.open("w") as handle:
        json.dump({"type": "FeatureCollection", "features": features}, handle)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    rng = np.random.default_rng(int(cfg["random_seed"]))
    out = figure_dir(cfg, "rois")
    qupath_dir = ensure_dir(cfg["output_dir"] / "qupath")
    cells = load_json(prediction_paths(cfg)["cells_json"])["cells"]
    colors = cfg["class_colors"]

    slide = openslide.OpenSlide(str(cfg["slide_path"]))
    mpp = float(slide.properties["openslide.mpp-x"])
    context_px = um_to_px(float(cfg["roi_context_um"]), mpp)
    detail_px = um_to_px(float(cfg["roi_detail_um"]), mpp)
    slide_w, slide_h = slide.dimensions

    level = int(cfg["tissue_mask_level"])
    downsample = float(slide.level_downsamples[level])
    level_w, level_h = slide.level_dimensions[level]
    rgb = np.array(slide.read_region((0, 0), level, (level_w, level_h)).convert("RGB"))
    mask = tissue_mask_from_rgb(rgb)

    invalid_centroids = []
    for cell in cells:
        poly = Polygon(cell["contour"])
        if (not poly.is_valid) or poly.is_empty:
            invalid_centroids.append(cell["centroid"])

    stride = context_px // 2
    candidates = []
    for y in range(0, max(1, slide_h - context_px), stride):
        for x in range(0, max(1, slide_w - context_px), stride):
            mx0 = int(x / downsample)
            my0 = int(y / downsample)
            mx1 = int((x + context_px) / downsample)
            my1 = int((y + context_px) / downsample)
            tissue_frac = float(mask[my0:my1, mx0:mx1].mean()) if my1 > my0 and mx1 > mx0 else 0.0
            if tissue_frac < 0.15:
                continue
            local = nuclei_in_box(cells, x, y, x + context_px, y + context_px)
            counts, n = composition(local)
            if n < 20 and tissue_frac < 0.4:
                continue
            candidates.append(
                {
                    "x": x,
                    "y": y,
                    "cx": x + context_px / 2,
                    "cy": y + context_px / 2,
                    "tissue_frac": tissue_frac,
                    "n": n,
                    "counts": counts,
                    "connective_frac": counts.get("Connective", 0) / max(n, 1),
                    "inflammatory_frac": counts.get("Inflammatory", 0) / max(n, 1),
                    "neoplastic": counts.get("Neoplastic", 0),
                    "invalid": sum(
                        1
                        for cx, cy in invalid_centroids
                        if x <= cx < x + context_px and y <= cy < y + context_px
                    ),
                }
            )

    chosen = []
    min_dist = context_px * 0.75

    def take(reason, ranked, limit):
        added = 0
        for cand in ranked:
            if added >= limit:
                break
            if not far_enough(cand, chosen, min_dist):
                continue
            item = dict(cand)
            item["reason"] = reason
            chosen.append(item)
            added += 1

    take(
        "predicted neoplastic cells",
        sorted([c for c in candidates if c["neoplastic"] > 0], key=lambda c: (-c["neoplastic"], -c["n"])),
        3,
    )
    take(
        "inflammatory-rich tissue",
        sorted(candidates, key=lambda c: (-c["inflammatory_frac"], -c["n"])),
        2,
    )
    take(
        "predominantly connective tissue",
        sorted(
            [c for c in candidates if c["n"] >= 80],
            key=lambda c: (-c["connective_frac"], -c["n"]),
        ),
        2,
    )
    take(
        "mixed connective/inflammatory tissue",
        sorted(
            [
                c
                for c in candidates
                if 0.15 <= c["inflammatory_frac"] <= 0.55 and c["connective_frac"] >= 0.35
            ],
            key=lambda c: -c["n"],
        ),
        1,
    )
    take("high nuclear density", sorted(candidates, key=lambda c: -c["n"]), 1)
    take(
        "low nuclear density tissue",
        sorted([c for c in candidates if c["tissue_frac"] >= 0.45], key=lambda c: (c["n"], -c["tissue_frac"])),
        1,
    )
    take(
        "tissue boundary",
        sorted(
            [c for c in candidates if 0.25 <= c["tissue_frac"] <= 0.65],
            key=lambda c: abs(c["tissue_frac"] - 0.45),
        ),
        1,
    )
    take(
        "potential segmentation artifact",
        sorted(candidates, key=lambda c: (-c["invalid"], -c["n"])),
        1,
    )
    remaining = [c for c in candidates if far_enough(c, chosen, min_dist)]
    rng.shuffle(remaining)
    take("representative random tissue", remaining, 2)

    rois = []
    rows = []
    for i, cand in enumerate(chosen, start=1):
        roi_id = f"ROI-{i:02d}"
        context = {
            "roi_id": roi_id,
            "x": int(cand["x"]),
            "y": int(cand["y"]),
            "width_px": context_px,
            "height_px": context_px,
            "width_um": context_px * mpp,
            "height_um": context_px * mpp,
            "reason": cand["reason"],
        }
        context_img, local, counts = render_roi_panel(slide, cells, context, mpp, colors, detail=False)
        context_img.save(out / f"{roi_id}_context.png")

        # Cellular detail is centered on the same ROI, or on a neoplastic cell if present.
        focus = local
        neo = [cell for cell in local if class_name(cell["type"]) == "Neoplastic"]
        if neo:
            cx, cy = neo[0]["centroid"]
        elif local:
            cx = float(np.median([cell["centroid"][0] for cell in local]))
            cy = float(np.median([cell["centroid"][1] for cell in local]))
        else:
            cx, cy = cand["cx"], cand["cy"]
        dx = int(round(cx - detail_px / 2))
        dy = int(round(cy - detail_px / 2))
        dx = min(max(0, dx), slide_w - detail_px)
        dy = min(max(0, dy), slide_h - detail_px)
        detail = {
            "roi_id": roi_id,
            "x": dx,
            "y": dy,
            "width_px": detail_px,
            "height_px": detail_px,
            "width_um": detail_px * mpp,
            "height_um": detail_px * mpp,
            "reason": cand["reason"],
        }
        detail_img, detail_local, detail_counts = render_roi_panel(
            slide, cells, detail, mpp, colors, detail=True
        )
        detail_img.save(out / f"{roi_id}_detail.png")
        rois.append(context)
        rows.append(
            {
                "roi_id": roi_id,
                "reason": cand["reason"],
                "x": context["x"],
                "y": context["y"],
                "width_px": context_px,
                "height_px": context_px,
                "width_um": round(context["width_um"], 2),
                "height_um": round(context["height_um"], 2),
                "tissue_fraction": round(cand["tissue_frac"], 4),
                "n_nuclei": len(local),
                "n_connective": counts.get("Connective", 0),
                "n_inflammatory": counts.get("Inflammatory", 0),
                "n_neoplastic": counts.get("Neoplastic", 0),
                "n_invalid_contours": cand["invalid"],
                "detail_x": dx,
                "detail_y": dy,
                "detail_n_nuclei": len(detail_local),
            }
        )

    csv_path = cfg["output_dir"] / "roi_summary.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    write_roi_geojson(qupath_dir / "rois.geojson", rois)
    with (cfg["output_dir"] / "roi_summary.json").open("w") as handle:
        json.dump(rows, handle, indent=2)
    slide.close()
    print("selected", len(rows), "ROIs")
    print("wrote", csv_path)


if __name__ == "__main__":
    main()
