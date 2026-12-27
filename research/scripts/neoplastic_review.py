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
    figure_dir,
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
from viz_palette import draw_class_contour, draw_class_marker
from phase5a_geometry import clamp_origin, polygon_morphology, px_to_um, um_to_px
from spatial_cluster import (
    dbscan_labels,
    nearest_neighbor_distances,
    neighborhood_counts_excluding_self,
    pairwise_distances,
)


def crop_pair(slide, cell, crop_px, slide_w, slide_h, color, palette=None):
    cx, cy = cell["centroid"]
    x, y = clamp_origin(int(round(cx - crop_px / 2)), int(round(cy - crop_px / 2)), crop_px, crop_px, slide_w, slide_h)
    image = slide.read_region((x, y), 0, (crop_px, crop_px)).convert("RGB")
    outlined = image.copy()
    draw = ImageDraw.Draw(outlined, "RGBA")
    contour = [(pt[0] - x, pt[1] - y) for pt in cell["contour"]]
    draw_class_contour(draw, contour, color, width=1 if palette is None else 2, palette=palette)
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
    out = figure_dir(cfg, "neoplastic")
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
        close_plain, close_out, _, _ = crop_pair(slide, cell, close_px, slide_w, slide_h, colors["Neoplastic"], cfg["palette"])
        wide_plain, wide_out, _, _ = crop_pair(slide, cell, wide_px, slide_w, slide_h, colors["Neoplastic"], cfg["palette"])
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
        if cfg["palette"] is None:
            draw.ellipse([x - 5, y - 5, x + 5, y + 5], outline=colors["Neoplastic"], width=2)
            draw.text((x + 6, y - 8), str(rec["id"]), fill=colors["Neoplastic"], font=font)
        else:
            draw_class_marker(draw, x, y, "Neoplastic", colors, size=14)
            draw.text((x + 10, y - 8), str(rec["id"]), fill=(0, 0, 0), font=font, stroke_width=2, stroke_fill=(255, 255, 255))
    draw_scale_bar(thumb, mpp * downsample, 1000.0)
    thumb = add_title(
        thumb,
        "Spatial distribution of 37 predicted neoplastic nuclei",
        "Numbers match the contact sheets. These are model predictions, not a diagnosis.",
    )
    thumb.save(out / "neoplastic_numbered_map.png")

    points_um = np.array([[r["x_um"], r["y_um"]] for r in records], dtype=float)
    primary_eps = float(cfg.get("neoplastic_dbscan_eps_um", 50.0))
    primary_min_samples = int(cfg.get("neoplastic_dbscan_min_samples", 3))
    labels = dbscan_labels(points_um, eps=primary_eps, min_samples=primary_min_samples)
    nn_um = nearest_neighbor_distances(points_um)
    neigh_100 = neighborhood_counts_excluding_self(points_um, 100.0)
    all_xy_um = np.array(
        [[px_to_um(cell["centroid"][0], mpp), px_to_um(cell["centroid"][1], mpp)] for cell in cells],
        dtype=float,
    )
    all_is_neoplastic = np.array([class_name(cell["type"]) == "Neoplastic" for cell in cells], dtype=bool)
    local_radius_um = 50.0
    for rec, label, nn, n100 in zip(records, labels, nn_um, neigh_100):
        rec["cluster_label"] = int(label)
        rec["nearest_neighbor_um"] = float(nn)
        rec["n_other_neoplastic_within_100um"] = int(n100)
        d_all = np.sqrt(((all_xy_um - np.array([rec["x_um"], rec["y_um"]])) ** 2).sum(axis=1))
        local = d_all <= local_radius_um
        # Exclude the neoplastic nucleus itself from local counts.
        self_hit = np.argmin(d_all)
        local[self_hit] = False
        n_local = int(local.sum())
        n_local_neo = int(np.sum(all_is_neoplastic[local]))
        rec["local_n_other_nuclei_50um"] = n_local
        rec["local_n_neoplastic_50um"] = n_local_neo
        rec["local_neoplastic_fraction_50um"] = (n_local_neo / n_local) if n_local else 0.0
        rec["local_density_per_mm2_50um"] = n_local / (np.pi * (local_radius_um / 1000.0) ** 2)

    cluster_ids = sorted({int(label) for label in labels if label >= 0})
    clusters = []
    for cluster_id in cluster_ids:
        members = [rec for rec in records if rec["cluster_label"] == cluster_id]
        xs_c = np.array([rec["x_um"] for rec in members])
        ys_c = np.array([rec["y_um"] for rec in members])
        pts_c = np.stack([xs_c, ys_c], axis=1)
        clusters.append(
            {
                "cluster_label": cluster_id,
                "n": len(members),
                "ids": [rec["id"] for rec in members],
                "width_um": float(xs_c.max() - xs_c.min()) if len(members) else 0.0,
                "height_um": float(ys_c.max() - ys_c.min()) if len(members) else 0.0,
                "max_pairwise_um": float(pairwise_distances(pts_c).max()) if len(members) > 1 else 0.0,
                "median_type_prob": float(np.median([rec["type_prob"] for rec in members])),
                "median_local_n_other_nuclei_50um": float(np.median([rec["local_n_other_nuclei_50um"] for rec in members])),
                "median_local_neoplastic_fraction_50um": float(
                    np.median([rec["local_neoplastic_fraction_50um"] for rec in members])
                ),
            }
        )
    primary_cluster = max(clusters, key=lambda item: item["n"]) if clusters else None
    isolated = [rec for rec in records if rec["cluster_label"] < 0]

    sensitivity = []
    for eps in cfg.get("neoplastic_dbscan_eps_sensitivity_um", [25.0, 40.0, 50.0, 75.0, 100.0]):
        for min_samples in cfg.get("neoplastic_dbscan_min_samples_sensitivity", [3, 4, 5]):
            trial = dbscan_labels(points_um, eps=float(eps), min_samples=int(min_samples))
            trial_clusters = {}
            for rec, label in zip(records, trial):
                if label >= 0:
                    trial_clusters.setdefault(int(label), []).append(rec["id"])
            sizes = sorted((len(ids) for ids in trial_clusters.values()), reverse=True)
            sensitivity.append(
                {
                    "eps_um": float(eps),
                    "min_samples": int(min_samples),
                    "n_clusters": len(trial_clusters),
                    "cluster_sizes": sizes,
                    "n_isolated": int(np.sum(trial < 0)),
                    "largest_cluster_ids": max(trial_clusters.values(), key=len) if trial_clusters else [],
                }
            )

    # Zoom the primary spatial cluster so individual numbered nuclei remain readable.
    cluster = [rec for rec in records if primary_cluster and rec["cluster_label"] == primary_cluster["cluster_label"]]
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
                if cfg["palette"] is None:
                    zdraw.ellipse([x - 6, y - 6, x + 6, y + 6], outline=colors["Neoplastic"], width=2)
                    zdraw.text((x + 7, y - 10), str(rec["id"]), fill=colors["Neoplastic"], font=zfont)
                else:
                    draw_class_marker(zdraw, x, y, "Neoplastic", colors, size=10)
                    zdraw.text((x + 7, y - 10), str(rec["id"]), fill=(0, 0, 0), font=zfont, stroke_width=2, stroke_fill=(255, 255, 255))
        draw_scale_bar(zoom, mpp, 50.0)
        zoom = add_title(
            zoom,
            "Primary neoplastic-prediction cluster, 400 µm field",
            f"Origin x={zx} y={zy} px. Membership from DBSCAN in µm, not detection IDs.",
        )
        zoom.save(out / "neoplastic_cluster_zoom.png")

    table_rows = [{k: v for k, v in rec.items() if not isinstance(v, Image.Image)} for rec in records]
    csv_path = table_dir / "neoplastic_predictions.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table_rows)

    # Enrichment against nuclei with comparable local density.
    other_rows = []
    for cell in cells:
        if class_name(cell["type"]) == "Neoplastic":
            continue
        x_um = px_to_um(cell["centroid"][0], mpp)
        y_um = px_to_um(cell["centroid"][1], mpp)
        d_all = np.sqrt(((all_xy_um - np.array([x_um, y_um])) ** 2).sum(axis=1))
        local = d_all <= local_radius_um
        self_hit = int(np.argmin(d_all))
        local[self_hit] = False
        n_local = int(local.sum())
        n_local_neo = int(np.sum(all_is_neoplastic[local]))
        other_rows.append(
            {
                "local_n_other_nuclei_50um": n_local,
                "local_neoplastic_fraction_50um": (n_local_neo / n_local) if n_local else 0.0,
            }
        )
    enrichment = None
    if primary_cluster:
        cluster_recs = [rec for rec in records if rec["cluster_label"] == primary_cluster["cluster_label"]]
        dens = np.array([rec["local_n_other_nuclei_50um"] for rec in cluster_recs], dtype=float)
        lo, hi = np.percentile(dens, [25, 75])
        comparable = [
            row
            for row in other_rows
            if lo <= row["local_n_other_nuclei_50um"] <= hi
        ]
        enrichment = {
            "cluster_median_local_neoplastic_fraction": float(
                np.median([rec["local_neoplastic_fraction_50um"] for rec in cluster_recs])
            ),
            "comparable_non_neoplastic_n": len(comparable),
            "comparable_density_range": [float(lo), float(hi)],
            "comparable_median_local_neoplastic_fraction": (
                float(np.median([row["local_neoplastic_fraction_50um"] for row in comparable])) if comparable else None
            ),
            "note": (
                "Enrichment compares local neoplastic fraction around cluster members "
                "with non-neoplastic nuclei of similar local density. This is a spatial "
                "description, not a diagnosis."
            ),
        }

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
        "previous_id_based_cluster_rule": "id >= 4, which incorrectly included isolated N36 and N37",
        "previous_neighbor_count_included_self": True,
        "clustering": {
            "method": "DBSCAN",
            "coordinates": "micrometers",
            "eps_um": primary_eps,
            "min_samples": primary_min_samples,
            "clusters": clusters,
            "isolated_ids": [rec["id"] for rec in isolated],
            "n_isolated": len(isolated),
            "sensitivity": sensitivity,
        },
        "max_other_neoplastic_neighbors_within_100um": int(max(neigh_100) if len(neigh_100) else 0),
        "n_with_at_least_5_other_neoplastic_neighbors_within_100um": int(sum(n >= 5 for n in neigh_100)),
        "median_nearest_neighbor_um": float(np.median(nn_um)) if len(nn_um) else None,
        "enrichment": enrichment,
        "note": "Spatial concentration is reported separately from biological diagnosis.",
    }
    with (table_dir / "neoplastic_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    slide.close()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
