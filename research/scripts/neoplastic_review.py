#!/usr/bin/env python3
"""Numbered review of all predicted neoplastic nuclei."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import openslide
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from phase5a_common import (
    add_title,
    class_name,
    draw_scale_bar,
    ensure_dir,
    load_config,
    load_font,
    load_json,
    prediction_paths,
    tissue_mask_from_rgb,
)
from phase5a_geometry import clamp_origin, polygon_morphology, px_to_um, um_to_px


def crop_pair(slide, cell, crop_px, slide_w, slide_h, color):
    cx, cy = cell["centroid"]
    x, y = clamp_origin(int(round(cx - crop_px / 2)), int(round(cy - crop_px / 2)), crop_px, crop_px, slide_w, slide_h)
    image = slide.read_region((x, y), 0, (crop_px, crop_px)).convert("RGB")
    outlined = image.copy()
    draw = ImageDraw.Draw(outlined)
    contour = [(pt[0] - x, pt[1] - y) for pt in cell["contour"]]
    if len(contour) >= 3:
        draw.line(contour + [contour[0]], fill=color, width=1)
    return image, outlined, x, y


def make_sheet(records, key_plain, key_outlined, title, crop_px, mpp, out_path):
    cols = 8
    rows = int(np.ceil(len(records) / cols))
    label_h = 36
    sheet = Image.new("RGB", (cols * crop_px, rows * (crop_px * 2 + label_h)), (255, 255, 255))
    font = load_font(11)
    draw = ImageDraw.Draw(sheet)
    for i, rec in enumerate(records):
        r, c = divmod(i, cols)
        x = c * crop_px
        y = r * (crop_px * 2 + label_h)
        sheet.paste(rec[key_plain], (x, y))
        sheet.paste(rec[key_outlined], (x, y + crop_px))
        caption = f"N{rec['id']:02d} p={rec['type_prob']:.2f} A={rec['area_um2']:.1f}"
        draw.text((x + 3, y + crop_px * 2 + 2), caption, fill=(20, 20, 20), font=font)
        draw.text((x + 3, y + crop_px * 2 + 16), f"{rec['x_um']:.0f},{rec['y_um']:.0f} µm", fill=(60, 60, 60), font=font)
    sheet = add_title(
        sheet,
        title,
        "Top: H&E. Bottom: thin contour. type_prob is a vote fraction, not diagnostic certainty.",
    )
    draw_scale_bar(sheet, mpp, 10.0 if crop_px * mpp < 80 else 25.0, margin=10)
    sheet.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = ensure_dir(cfg["output_dir"] / "figures" / "neoplastic")
    table_dir = ensure_dir(cfg["output_dir"] / "neoplastic")
    cells = load_json(prediction_paths(cfg)["cells_json"])["cells"]
    colors = cfg["class_colors"]
    slide = openslide.OpenSlide(str(cfg["slide_path"]))
    mpp = float(slide.properties["openslide.mpp-x"])
    slide_w, slide_h = slide.dimensions
    close_px = um_to_px(float(cfg.get("neoplastic_close_um", 48.0)), mpp)
    wide_px = um_to_px(float(cfg.get("neoplastic_wide_um", 120.0)), mpp)

    level = int(cfg["tissue_mask_level"])
    downsample = float(slide.level_downsamples[level])
    level_w, level_h = slide.level_dimensions[level]
    rgb = np.array(slide.read_region((0, 0), level, (level_w, level_h)).convert("RGB"))
    mask = tissue_mask_from_rgb(rgb)
    dist_to_bg = distance_transform_edt(mask) * downsample * mpp
    gray = rgb.astype(np.float32).mean(axis=2)
    dark = gray < 70

    neoplastic = [(i, cell) for i, cell in enumerate(cells, start=1) if class_name(cell["type"]) == "Neoplastic"]
    records = []
    for nid, (cell_index, cell) in enumerate(neoplastic, start=1):
        metrics = polygon_morphology(cell["contour"], mpp)
        close_plain, close_out, _, _ = crop_pair(slide, cell, close_px, slide_w, slide_h, colors["Neoplastic"])
        wide_plain, wide_out, _, _ = crop_pair(slide, cell, wide_px, slide_w, slide_h, colors["Neoplastic"])
        lx = int(cell["centroid"][0] / downsample)
        ly = int(cell["centroid"][1] / downsample)
        lx = min(max(lx, 0), level_w - 1)
        ly = min(max(ly, 0), level_h - 1)
        rec = {
            "id": nid,
            "cell_index": cell_index,
            "centroid_x_px": float(cell["centroid"][0]),
            "centroid_y_px": float(cell["centroid"][1]),
            "x_um": px_to_um(cell["centroid"][0], mpp),
            "y_um": px_to_um(cell["centroid"][1], mpp),
            "type_prob": float(cell["type_prob"]),
            "area_um2": metrics.get("area_um2", np.nan),
            "equiv_diameter_um": metrics.get("equiv_diameter_um", np.nan),
            "eccentricity": metrics.get("eccentricity", np.nan),
            "solidity": metrics.get("solidity", np.nan),
            "valid_contour": bool(metrics.get("valid")),
            "distance_to_background_um": float(dist_to_bg[ly, lx]),
            "on_tissue_mask": bool(mask[ly, lx]),
            "local_dark_fraction": float(dark[max(0, ly - 4) : ly + 5, max(0, lx - 4) : lx + 5].mean()),
            "close_plain": close_plain,
            "close_out": close_out,
            "wide_plain": wide_plain,
            "wide_out": wide_out,
        }
        records.append(rec)

    make_sheet(records, "close_plain", "close_out", "All 37 predicted neoplastic nuclei: close-up", close_px, mpp, out / "neoplastic_closeup_contact_sheet.png")
    make_sheet(records, "wide_plain", "wide_out", "All 37 predicted neoplastic nuclei: wider context", wide_px, mpp, out / "neoplastic_context_contact_sheet.png")

    thumb = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(thumb)
    font = load_font(14)
    for rec in records:
        x = rec["centroid_x_px"] / downsample
        y = rec["centroid_y_px"] / downsample
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], outline=colors["Neoplastic"], width=2)
        draw.text((x + 6, y - 8), str(rec["id"]), fill=colors["Neoplastic"], font=font)
    draw_scale_bar(thumb, mpp * downsample, 1000.0)
    thumb = add_title(
        thumb,
        "Spatial distribution of 37 predicted neoplastic nuclei",
        "Numbers match the contact sheets. These are model predictions, not a diagnosis.",
    )
    thumb.save(out / "neoplastic_numbered_map.png")

    # Zoom the main cluster so individual numbered nuclei remain readable.
    cluster = [r for r in records if r["id"] >= 4]
    if cluster:
        cx = int(np.median([r["centroid_x_px"] for r in cluster]))
        cy = int(np.median([r["centroid_y_px"] for r in cluster]))
        zoom_px = um_to_px(400.0, mpp)
        zx, zy = clamp_origin(cx - zoom_px // 2, cy - zoom_px // 2, zoom_px, zoom_px, slide_w, slide_h)
        zoom = slide.read_region((zx, zy), 0, (zoom_px, zoom_px)).convert("RGB")
        zdraw = ImageDraw.Draw(zoom)
        zfont = load_font(16)
        for rec in records:
            x = rec["centroid_x_px"] - zx
            y = rec["centroid_y_px"] - zy
            if 0 <= x < zoom_px and 0 <= y < zoom_px:
                zdraw.ellipse([x - 6, y - 6, x + 6, y + 6], outline=colors["Neoplastic"], width=2)
                zdraw.text((x + 7, y - 10), str(rec["id"]), fill=colors["Neoplastic"], font=zfont)
        draw_scale_bar(zoom, mpp, 50.0)
        zoom = add_title(
            zoom,
            "Neoplastic-prediction cluster, 400 µm field",
            f"Origin x={zx} y={zy} px. Numbers match the contact sheets.",
        )
        zoom.save(out / "neoplastic_cluster_zoom.png")

    table_rows = [{k: v for k, v in rec.items() if not isinstance(v, Image.Image)} for rec in records]
    csv_path = table_dir / "neoplastic_predictions.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table_rows)

    xs = np.array([r["centroid_x_px"] for r in records])
    ys = np.array([r["centroid_y_px"] for r in records])
    summary = {
        "n": len(records),
        "n_valid": int(sum(r["valid_contour"] for r in records)),
        "type_prob_median": float(np.median([r["type_prob"] for r in records])),
        "type_prob_min": float(np.min([r["type_prob"] for r in records])),
        "x_px_range": [float(xs.min()), float(xs.max())],
        "y_px_range": [float(ys.min()), float(ys.max())],
        "median_distance_to_background_um": float(np.median([r["distance_to_background_um"] for r in records])),
        "n_within_50um_of_background": int(sum(r["distance_to_background_um"] < 50 for r in records)),
        "n_local_dark_fraction_gt_0_2": int(sum(r["local_dark_fraction"] > 0.2 for r in records)),
        "n_off_tissue_mask": int(sum(not r["on_tissue_mask"] for r in records)),
        "pairwise_note": "Spatial clustering is assessed from coordinates and the numbered map.",
    }
    # Largest cluster by 100 um neighborhood.
    pts = np.stack([xs, ys], axis=1)
    radius_px = 100.0 / mpp
    neigh = []
    for i in range(len(pts)):
        d = np.sqrt(((pts - pts[i]) ** 2).sum(axis=1))
        neigh.append(int((d <= radius_px).sum()))
    summary["max_neighbors_within_100um"] = int(max(neigh) if neigh else 0)
    summary["n_with_at_least_5_neighbors_within_100um"] = int(sum(n >= 5 for n in neigh))
    with (table_dir / "neoplastic_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    slide.close()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
