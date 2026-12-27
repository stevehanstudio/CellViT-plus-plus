#!/usr/bin/env python3
"""Select computational histology-candidate ROIs and render 4-panel figures."""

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
    add_title,
    class_name,
    draw_scale_bar,
    ensure_dir,
    load_config,
    load_json,
    overlay_legend,
    prediction_paths,
    tissue_mask_from_rgb,
)
from phase5a_geometry import clamp_origin, polygon_morphology, px_to_um, qupath_um_to_px, um_to_px
from viz_palette import draw_class_contour, draw_class_marker, ordered_cells, palette_of


def nuclei_in_box(cells, x0, y0, x1, y1):
    selected = []
    for cell in cells:
        x, y = cell["centroid"]
        if x0 <= x < x1 and y0 <= y < y1:
            selected.append(cell)
    return selected


def far_enough(candidate, chosen, min_dist):
    for other in chosen:
        if (candidate["cx"] - other["cx"]) ** 2 + (candidate["cy"] - other["cy"]) ** 2 < min_dist ** 2:
            return False
    return True


def render_four_panel(slide, cells, roi, mpp, colors):
    width = roi["width_px"]
    height = roi["height_px"]
    he = slide.read_region((roi["x"], roi["y"]), 0, (width, height)).convert("RGB")
    centroids = he.copy()
    outlines = he.copy()
    classified = he.copy()
    draw_c = ImageDraw.Draw(centroids, "RGBA")
    draw_o = ImageDraw.Draw(outlines, "RGBA")
    draw_k = ImageDraw.Draw(classified, "RGBA")
    local = nuclei_in_box(cells, roi["x"], roi["y"], roi["x"] + width, roi["y"] + height)
    palette = palette_of(colors)
    for cell in ordered_cells(local, colors, lambda c: class_name(c["type"])):
        name = class_name(cell["type"])
        color = colors[name]
        cx = cell["centroid"][0] - roi["x"]
        cy = cell["centroid"][1] - roi["y"]
        contour = [(pt[0] - roi["x"], pt[1] - roi["y"]) for pt in cell["contour"]]
        if palette is not None:
            draw_class_marker(draw_c, cx, cy, name, colors)
            if len(contour) >= 3:
                draw_o.line(contour + [contour[0]], fill=(20, 20, 20, 220), width=1)
                draw_class_contour(draw_k, contour, color, width=2, palette=palette)
            continue
        draw_c.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=color + (230,))
        if len(contour) >= 3:
            closed = contour + [contour[0]]
            draw_o.line(closed, fill=(20, 20, 20, 220), width=1)
            draw_k.line(closed, fill=color + (230,), width=1)
    for panel in (he, centroids, outlines, classified):
        draw_scale_bar(panel, mpp, 50.0)
    overlay_legend(classified, dict(Counter(class_name(c["type"]) for c in local)), colors)
    if palette is not None:
        overlay_legend(centroids, dict(Counter(class_name(c["type"]) for c in local)), colors)
    gap = 10
    labels = ["A. H&E", "B. Centroids", "C. Outlines", "D. Classified outlines"]
    canvas = Image.new("RGB", (width * 4 + gap * 3, height + 22), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, panel in enumerate((he, centroids, outlines, classified)):
        x = i * (width + gap)
        canvas.paste(panel, (x, 22))
        draw.text((x + 6, 4), labels[i], fill=(20, 20, 20))
    counts = Counter(class_name(c["type"]) for c in local)
    subtitle = (
        f"{roi['roi_id']}  x={roi['x']} y={roi['y']} px  "
        f"({px_to_um(roi['x'], mpp):.1f}, {px_to_um(roi['y'], mpp):.1f}) µm  "
        f"{roi['width_um']:.0f}×{roi['height_um']:.0f} µm  n={len(local)}  "
        f"C {counts.get('Connective', 0)} / I {counts.get('Inflammatory', 0)} / N {counts.get('Neoplastic', 0)}  "
        f"{roi['reason']}"
    )
    return add_title(canvas, "Four-panel ROI comparison", subtitle), local, counts


def window_features(rgb, mask_crop, local, mpp):
    gray = rgb.astype(np.float32).mean(axis=2)
    tissue_fraction = float(mask_crop.mean()) if mask_crop.size else 0.0
    r, g, b = rgb[:, :, 0].astype(np.float32), rgb[:, :, 1].astype(np.float32), rgb[:, :, 2].astype(np.float32)
    # Orange-red RBC-like pixels, distinct from eosinophilic muscle.
    rbc = ((r > 150) & (g > 40) & (g < 150) & (b < 130) & (r > g + 30) & (gray < 200)).mean()
    glass = mask_crop == 0
    tissue = mask_crop == 1
    pale_glass = ((gray > 210) & glass).mean()
    # Pale spaces inside tissue, used as vessel-lumen or adipose-vacuole cues.
    pale_tissue = ((gray > 195) & tissue).mean()
    dark = ((gray < 80) & tissue).mean()
    sat = rgb.astype(np.float32).std(axis=2).mean()
    tissue_gray = gray[tissue] if tissue.any() else gray.ravel()
    texture = float(tissue_gray.std()) if tissue_gray.size else 0.0
    eccentricities = []
    orientations = []
    for cell in local:
        metrics = polygon_morphology(cell["contour"], mpp)
        if metrics["valid"]:
            eccentricities.append(metrics["eccentricity"])
            orientations.append(metrics["orientation_deg"])
    median_ecc = float(np.median(eccentricities)) if eccentricities else 0.0
    rounded_frac = float(np.mean(np.array(eccentricities) < 0.55)) if eccentricities else 0.0
    elongated_frac = float(np.mean(np.array(eccentricities) > 0.85)) if eccentricities else 0.0
    if orientations:
        doubled = np.deg2rad(np.array(orientations) * 2.0)
        coherence = float(np.hypot(np.mean(np.sin(doubled)), np.mean(np.cos(doubled))))
        mean_ori = float(0.5 * np.degrees(np.arctan2(np.mean(np.sin(doubled)), np.mean(np.cos(doubled)))) % 180.0)
    else:
        coherence = 0.0
        mean_ori = float("nan")
    return {
        "tissue_fraction": tissue_fraction,
        "n": len(local),
        "rbc_fraction": float(rbc),
        "pale_fraction": float(pale_glass + pale_tissue),
        "pale_tissue_fraction": float(pale_tissue),
        "dark_fraction": float(dark),
        "texture": texture,
        "saturation": float(sat),
        "median_ecc": median_ecc,
        "rounded_frac": rounded_frac,
        "elongated_frac": elongated_frac,
        "orientation_coherence": coherence,
        "mean_orientation_deg": mean_ori,
        "inflammatory_frac": (
            sum(class_name(c["type"]) == "Inflammatory" for c in local) / max(len(local), 1)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    rng = np.random.default_rng(int(cfg["random_seed"]))
    out = figure_dir(cfg, "roi_panels_4")
    table_dir = ensure_dir(cfg["output_dir"] / "roi_panels_4")
    cells = load_json(prediction_paths(cfg)["cells_json"])["cells"]
    colors = cfg["class_colors"]

    slide = openslide.OpenSlide(str(cfg["slide_path"]))
    mpp = float(slide.properties["openslide.mpp-x"])
    panel_um = float(cfg.get("roi_panel_um", 250.0))
    panel_px = um_to_px(panel_um, mpp)
    slide_w, slide_h = slide.dimensions

    level = int(cfg["tissue_mask_level"])
    downsample = float(slide.level_downsamples[level])
    level_w, level_h = slide.level_dimensions[level]
    rgb_level = np.array(slide.read_region((0, 0), level, (level_w, level_h)).convert("RGB"))
    mask = tissue_mask_from_rgb(rgb_level)

    stride = panel_px
    candidates = []
    for y in range(0, max(1, slide_h - panel_px), stride):
        for x in range(0, max(1, slide_w - panel_px), stride):
            mx0, my0 = int(x / downsample), int(y / downsample)
            mx1 = int((x + panel_px) / downsample)
            my1 = int((y + panel_px) / downsample)
            mask_crop = mask[my0:my1, mx0:mx1]
            if mask_crop.size == 0 or mask_crop.mean() < 0.20:
                continue
            local = nuclei_in_box(cells, x, y, x + panel_px, y + panel_px)
            if len(local) < 8:
                continue
            rgb = rgb_level[my0:my1, mx0:mx1]
            feats = window_features(rgb, mask_crop.astype(np.uint8), local, mpp)
            candidates.append(
                {
                    "x": x,
                    "y": y,
                    "cx": x + panel_px / 2,
                    "cy": y + panel_px / 2,
                    **feats,
                }
            )

    chosen = []
    min_dist = panel_px * 0.9

    def take(reason, ranked):
        for cand in ranked:
            if far_enough(cand, chosen, min_dist):
                item = dict(cand)
                item["reason"] = reason
                item["selection"] = "computational candidate"
                chosen.append(item)
                return

    tissue_ok = [c for c in candidates if c["tissue_fraction"] >= 0.70]
    take(
        "longitudinal fiber candidate",
        sorted(
            [c for c in tissue_ok if c["n"] >= 25],
            key=lambda c: (-c["orientation_coherence"] * c["elongated_frac"], -c["n"]),
        ),
    )
    if chosen:
        ref = chosen[0]["mean_orientation_deg"]
        take(
            "differently oriented fiber candidate",
            sorted(
                [
                    c
                    for c in tissue_ok
                    if c["n"] >= 25 and np.isfinite(c["mean_orientation_deg"]) and np.isfinite(ref)
                    and min(abs(c["mean_orientation_deg"] - ref) % 180, 180 - abs(c["mean_orientation_deg"] - ref) % 180) >= 35
                ],
                key=lambda c: (-c["orientation_coherence"] * c["elongated_frac"], -c["n"]),
            ),
        )
    take("elongated-nuclei candidate", sorted(tissue_ok, key=lambda c: (-c["elongated_frac"], -c["median_ecc"])))
    take(
        "rounded-nuclei candidate",
        sorted(
            [c for c in tissue_ok if c["tissue_fraction"] >= 0.80],
            key=lambda c: (-c["rounded_frac"], -c["inflammatory_frac"], c["median_ecc"]),
        ),
    )
    take(
        "vessel/capillary candidate",
        sorted(
            [c for c in candidates if c["tissue_fraction"] >= 0.55],
            key=lambda c: (-(c["rbc_fraction"] + 1.5 * c["pale_tissue_fraction"]), -c["n"]),
        ),
    )
    take(
        "adipose-like pale-region candidate",
        sorted(
            [c for c in candidates if 0.35 <= c["tissue_fraction"] <= 0.90],
            key=lambda c: (-c["pale_tissue_fraction"], -c["pale_fraction"], c["n"]),
        ),
    )
    take("high nuclear density", sorted(tissue_ok, key=lambda c: -c["n"]))
    take(
        "low nuclear density tissue",
        sorted(
            [c for c in candidates if c["tissue_fraction"] >= 0.80 and c["n"] >= 12],
            key=lambda c: (c["n"], -c["tissue_fraction"]),
        ),
    )
    take(
        "tissue edge",
        sorted([c for c in candidates if 0.25 <= c["tissue_fraction"] <= 0.60], key=lambda c: abs(c["tissue_fraction"] - 0.45)),
    )
    take(
        "fold or staining-artifact candidate",
        sorted(
            [c for c in candidates if c["tissue_fraction"] >= 0.50],
            key=lambda c: (-c["dark_fraction"] - 0.01 * c["texture"], -c["n"]),
        ),
    )

    cursor = cfg.get("qupath_cursor_um", [5260.0, 2605.0])
    qx, qy = qupath_um_to_px(float(cursor[0]), float(cursor[1]), mpp, float(slide.properties["openslide.mpp-y"]))
    cx, cy = clamp_origin(int(round(qx - panel_px / 2)), int(round(qy - panel_px / 2)), panel_px, panel_px, slide_w, slide_h)
    cursor_local = nuclei_in_box(cells, cx, cy, cx + panel_px, cy + panel_px)
    chosen.append(
        {
            "x": cx,
            "y": cy,
            "cx": cx + panel_px / 2,
            "cy": cy + panel_px / 2,
            "n": len(cursor_local),
            "reason": "QuPath cursor neighborhood",
            "selection": "user-provided approximate QuPath coordinates",
            "tissue_fraction": float("nan"),
            "cursor_x_um": float(cursor[0]),
            "cursor_y_um": float(cursor[1]),
            "cursor_x_px": float(qx),
            "cursor_y_px": float(qy),
        }
    )

    remaining = [c for c in candidates if far_enough(c, chosen, min_dist)]
    rng.shuffle(remaining)
    if remaining:
        item = dict(remaining[0])
        item["reason"] = "representative random tissue"
        item["selection"] = "computational candidate"
        chosen.append(item)

    # Add the main neoplastic-prediction cluster, which visual review showed
    # contains vessel-like spaces and red blood cells.
    neo = [cell for cell in cells if class_name(cell["type"]) == "Neoplastic"]
    if neo:
        nx = float(np.median([cell["centroid"][0] for cell in neo]))
        ny = float(np.median([cell["centroid"][1] for cell in neo]))
        vx, vy = clamp_origin(int(round(nx - panel_px / 2)), int(round(ny - panel_px / 2)), panel_px, panel_px, slide_w, slide_h)
        chosen.append(
            {
                "x": vx,
                "y": vy,
                "cx": vx + panel_px / 2,
                "cy": vy + panel_px / 2,
                "n": len(nuclei_in_box(cells, vx, vy, vx + panel_px, vy + panel_px)),
                "reason": "neoplastic-prediction cluster / vessel-like candidate",
                "selection": "prediction-guided candidate",
                "tissue_fraction": float("nan"),
            }
        )

    rows = []
    for i, cand in enumerate(chosen, start=1):
        roi = {
            "roi_id": f"HROI-{i:02d}",
            "x": int(cand["x"]),
            "y": int(cand["y"]),
            "width_px": panel_px,
            "height_px": panel_px,
            "width_um": panel_px * mpp,
            "height_um": panel_px * mpp,
            "reason": cand["reason"],
        }
        image, local, counts = render_four_panel(slide, cells, roi, mpp, colors)
        image.save(out / f"{roi['roi_id']}_four_panel.png")
        rows.append(
            {
                "roi_id": roi["roi_id"],
                "reason": cand["reason"],
                "selection": cand.get("selection", "computational candidate"),
                "x_px": roi["x"],
                "y_px": roi["y"],
                "x_um": round(px_to_um(roi["x"], mpp), 2),
                "y_um": round(px_to_um(roi["y"], mpp), 2),
                "width_px": panel_px,
                "height_px": panel_px,
                "width_um": round(roi["width_um"], 2),
                "height_um": round(roi["height_um"], 2),
                "n_nuclei": len(local),
                "n_connective": counts.get("Connective", 0),
                "n_inflammatory": counts.get("Inflammatory", 0),
                "n_neoplastic": counts.get("Neoplastic", 0),
                "tissue_fraction": cand.get("tissue_fraction"),
                "median_ecc": cand.get("median_ecc"),
                "orientation_coherence": cand.get("orientation_coherence"),
                "mean_orientation_deg": cand.get("mean_orientation_deg"),
                "rbc_fraction": cand.get("rbc_fraction"),
                "pale_fraction": cand.get("pale_fraction"),
                "pale_tissue_fraction": cand.get("pale_tissue_fraction"),
                "dark_fraction": cand.get("dark_fraction"),
            }
        )

    csv_path = table_dir / "histology_roi_summary.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (table_dir / "histology_roi_summary.json").open("w") as handle:
        json.dump(rows, handle, indent=2)
    slide.close()
    print("selected", len(rows), "histology-candidate ROIs")
    print("wrote", csv_path)


if __name__ == "__main__":
    main()
