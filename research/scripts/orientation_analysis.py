#!/usr/bin/env python3
"""Compare nuclear orientation with local structure-tensor fiber orientation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openslide
from PIL import Image, ImageDraw
from skimage.feature import structure_tensor, structure_tensor_eigenvalues

from phase5a_common import add_title, class_name, draw_scale_bar, ensure_dir, load_config, load_json, prediction_paths
from phase5a_geometry import axial_delta_deg, axial_mean_deg, polygon_morphology, px_to_um


def fiber_orientation_map(gray: np.ndarray, sigma: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    a_xx, a_xy, a_yy = structure_tensor(gray.astype(np.float32), sigma=sigma)
    # Eigenvalues are computed for API completeness; orientation uses the tensor components.
    _ = structure_tensor_eigenvalues([a_xx, a_xy, a_yy])
    # Dominant gradient direction; fiber axis is perpendicular to the gradient.
    orientation_grad = 0.5 * np.arctan2(2.0 * a_xy, a_xx - a_yy)
    fiber = (np.degrees(orientation_grad) + 90.0) % 180.0
    coherence = np.zeros_like(gray, dtype=np.float32)
    denom = a_xx + a_yy
    valid = denom > 1e-8
    coherence[valid] = ((a_xx - a_yy)[valid] ** 2 + 4.0 * a_xy[valid] ** 2) ** 0.5 / denom[valid]
    return fiber.astype(np.float32), coherence.astype(np.float32)


def draw_orientation_panel(rgb, cells, roi, mpp, fiber, coherence):
    image = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(image)
    # Sparse fiber ticks.
    step = 28
    h, w = fiber.shape
    for y in range(step // 2, h, step):
        for x in range(step // 2, w, step):
            if coherence[y, x] < 0.25:
                continue
            ang = np.deg2rad(fiber[y, x])
            dx = 10 * np.cos(ang)
            dy = 10 * np.sin(ang)
            draw.line([(x - dx, y - dy), (x + dx, y + dy)], fill=(255, 220, 40), width=1)
    deltas = []
    for cell in cells:
        metrics = polygon_morphology(cell["contour"], mpp)
        if not metrics["valid"] or not np.isfinite(metrics["orientation_deg"]):
            continue
        cx = cell["centroid"][0] - roi["x"]
        cy = cell["centroid"][1] - roi["y"]
        if not (0 <= cx < w and 0 <= cy < h):
            continue
        ang = np.deg2rad(metrics["orientation_deg"])
        length = max(6.0, metrics["major_axis_um"] / mpp / 2.0)
        dx = length * np.cos(ang)
        dy = length * np.sin(ang)
        draw.line([(cx - dx, cy - dy), (cx + dx, cy + dy)], fill=(20, 90, 200), width=1)
        local_fiber = float(fiber[int(cy), int(cx)])
        deltas.append(axial_delta_deg(metrics["orientation_deg"], local_fiber))
    draw_scale_bar(image, mpp, 50.0)
    image = add_title(
        image,
        f"{roi['roi_id']} orientation overlay",
        "Blue: nuclear major axes. Yellow: structure-tensor fiber axis. Axial data, 180° period.",
    )
    return image, deltas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = ensure_dir(cfg["output_dir"] / "figures" / "orientation")
    table_dir = ensure_dir(cfg["output_dir"] / "orientation")
    cells = load_json(prediction_paths(cfg)["cells_json"])["cells"]
    roi_table = cfg["output_dir"] / "roi_panels_4" / "histology_roi_summary.json"
    if not roi_table.exists():
        raise FileNotFoundError("Run histology_roi_gallery.py before orientation_analysis.py")
    rois = json.loads(roi_table.read_text())
    selected = [
        roi
        for roi in rois
        if roi["reason"]
        in {
            "longitudinal fiber candidate",
            "differently oriented fiber candidate",
            "QuPath cursor neighborhood",
            "elongated-nuclei candidate",
        }
    ]

    slide = openslide.OpenSlide(str(cfg["slide_path"]))
    mpp = float(slide.properties["openslide.mpp-x"])
    rows = []
    all_deltas = []
    for roi in selected:
        rgb = np.array(
            slide.read_region((roi["x_px"], roi["y_px"]), 0, (roi["width_px"], roi["height_px"])).convert("RGB")
        )
        gray = rgb.astype(np.float32).mean(axis=2)
        fiber, coherence = fiber_orientation_map(gray)
        local = [
            cell
            for cell in cells
            if roi["x_px"] <= cell["centroid"][0] < roi["x_px"] + roi["width_px"]
            and roi["y_px"] <= cell["centroid"][1] < roi["y_px"] + roi["height_px"]
        ]
        image, deltas = draw_orientation_panel(
            rgb,
            local,
            {"roi_id": roi["roi_id"], "x": roi["x_px"], "y": roi["y_px"]},
            mpp,
            fiber,
            coherence,
        )
        image.save(out / f"{roi['roi_id']}_orientation.png")
        nuclear_angles = []
        for cell in local:
            metrics = polygon_morphology(cell["contour"], mpp)
            if metrics["valid"] and np.isfinite(metrics["orientation_deg"]):
                nuclear_angles.append(metrics["orientation_deg"])
        mean_nuc, r_nuc = axial_mean_deg(nuclear_angles)
        tissue_fiber = fiber[coherence >= 0.25]
        mean_fib, r_fib = axial_mean_deg(tissue_fiber.ravel()[::20] if tissue_fiber.size else [])
        rows.append(
            {
                "roi_id": roi["roi_id"],
                "reason": roi["reason"],
                "n_oriented_nuclei": len(nuclear_angles),
                "nuclear_mean_orientation_deg": mean_nuc,
                "nuclear_resultant_length": r_nuc,
                "fiber_mean_orientation_deg": mean_fib,
                "fiber_resultant_length": r_fib,
                "median_axial_delta_deg": float(np.median(deltas)) if deltas else None,
                "mean_axial_delta_deg": float(np.mean(deltas)) if deltas else None,
                "n_delta": len(deltas),
            }
        )
        all_deltas.extend(deltas)

    csv_path = table_dir / "orientation_summary.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    ax.hist(all_deltas, bins=18, range=(0, 90), color="#2c6fbb", edgecolor="white")
    ax.set_xlabel("Axial difference between nuclear axis and local fiber axis (degrees)")
    ax.set_ylabel("Nuclei")
    ax.set_title("Nuclear vs structure-tensor orientation")
    fig.savefig(out / "orientation_delta_histogram.png", dpi=160)
    plt.close(fig)

    summary = {
        "n_rois": len(rows),
        "n_nuclei": len(all_deltas),
        "median_axial_delta_deg": float(np.median(all_deltas)) if all_deltas else None,
        "mean_axial_delta_deg": float(np.mean(all_deltas)) if all_deltas else None,
        "fraction_delta_le_20": float(np.mean(np.array(all_deltas) <= 20.0)) if all_deltas else None,
        "note": (
            "Orientation is axial with 180-degree periodicity. Alignment does not "
            "identify cell type. Structure-tensor orientation estimates local image "
            "fiber direction, not a confirmed muscle-fiber identity."
        ),
        "rois": rows,
    }
    with (table_dir / "orientation_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    slide.close()
    print(json.dumps({k: summary[k] for k in summary if k != "rois"}, indent=2))


if __name__ == "__main__":
    main()
