#!/usr/bin/env python3
"""Exploratory nuclear morphology measurements from existing contours."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openslide
from shapely.geometry import Polygon
from skimage.color import rgb2hed
from skimage.draw import polygon as draw_polygon

from phase5a_common import figure_dir, class_name, ensure_dir, load_config, load_json, prediction_paths
from viz_palette import style_violin_and_box


METRICS = [
    "area_um2",
    "perimeter_um",
    "equiv_diameter_um",
    "circularity",
    "eccentricity",
    "solidity",
    "aspect_ratio",
    "hematoxylin_mean",
    "hematoxylin_std",
]


def polygon_metrics(contour, mpp):
    poly = Polygon(contour)
    valid = bool(poly.is_valid) and (not poly.is_empty) and poly.area > 0
    if not valid:
        return {"valid": False}
    area_px = float(poly.area)
    peri_px = float(poly.length)
    area_um2 = area_px * mpp * mpp
    peri_um = peri_px * mpp
    equiv = float(np.sqrt(4.0 * area_um2 / np.pi))
    circularity = float(4.0 * np.pi * area_px / (peri_px ** 2)) if peri_px > 0 else np.nan
    minx, miny, maxx, maxy = poly.bounds
    width = max(maxx - minx, 1e-6)
    height = max(maxy - miny, 1e-6)
    aspect = float(max(width, height) / min(width, height))
    hull = poly.convex_hull
    solidity = float(area_px / hull.area) if hull.area > 0 else np.nan
    # Eccentricity from second moments of the polygon exterior.
    coords = np.asarray(poly.exterior.coords)
    if len(coords) >= 3:
        mu = coords.mean(axis=0)
        centered = coords - mu
        cov = np.cov(centered.T)
        eig = np.sort(np.linalg.eigvalsh(cov))
        if eig[-1] > 0:
            eccentricity = float(np.sqrt(max(0.0, 1.0 - eig[0] / eig[-1])))
        else:
            eccentricity = np.nan
    else:
        eccentricity = np.nan
    return {
        "valid": True,
        "area_um2": area_um2,
        "perimeter_um": peri_um,
        "equiv_diameter_um": equiv,
        "circularity": circularity,
        "eccentricity": eccentricity,
        "solidity": solidity,
        "aspect_ratio": aspect,
        "bounds": (minx, miny, maxx, maxy),
        "poly": poly,
    }


def hematoxylin_stats(slide, contour, bounds):
    minx, miny, maxx, maxy = bounds
    x0 = max(0, int(np.floor(minx)) - 1)
    y0 = max(0, int(np.floor(miny)) - 1)
    x1 = min(slide.dimensions[0], int(np.ceil(maxx)) + 2)
    y1 = min(slide.dimensions[1], int(np.ceil(maxy)) + 2)
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    rgb = np.array(slide.read_region((x0, y0), 0, (w, h)).convert("RGB"))
    hed = rgb2hed(rgb)
    hematoxylin = hed[:, :, 0]
    xs = np.array([pt[0] - x0 for pt in contour])
    ys = np.array([pt[1] - y0 for pt in contour])
    rr, cc = draw_polygon(ys, xs, shape=hematoxylin.shape)
    if rr.size == 0:
        return np.nan, np.nan
    values = hematoxylin[rr, cc]
    return float(values.mean()), float(values.std())


def summarize(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0}
    q1, median, q3 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "median": float(median),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def plot_metric(rows, metric, out_path, ylabel, palette=None):
    classes = ["Connective", "Inflammatory", "Neoplastic"]
    names = []
    data = []
    labels = []
    for name in classes:
        vals = [row[metric] for row in rows if row["class"] == name and np.isfinite(row[metric])]
        if vals:
            data.append(vals)
            names.append(name)
            labels.append(f"{name}\n(n={len(vals)})")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
    violin = axes[0].violinplot(data, showmedians=True, showextrema=False)
    axes[0].set_xticks(range(1, len(labels) + 1), labels)
    axes[0].set_ylabel(ylabel)
    axes[0].set_title(f"{ylabel}: violin plot")
    box = axes[1].boxplot(data, tick_labels=labels, showfliers=False, patch_artist=palette is not None)
    style_violin_and_box(violin, box, names, palette)
    axes[1].set_ylabel(ylabel)
    axes[1].set_title(f"{ylabel}: boxplot, outliers hidden")
    fig.suptitle("Exploratory measurements from one slide; nuclei are not independent replicates")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = ensure_dir(cfg["output_dir"] / "morphology")
    fig_dir = figure_dir(cfg, "morphology")
    cells = load_json(prediction_paths(cfg)["cells_json"])["cells"]
    slide = openslide.OpenSlide(str(cfg["slide_path"]))
    mpp = float(slide.properties["openslide.mpp-x"])

    rows = []
    invalid = 0
    for i, cell in enumerate(cells, start=1):
        metrics = polygon_metrics(cell["contour"], mpp)
        row = {
            "cell_index": i,
            "class": class_name(cell["type"]),
            "type_prob": float(cell["type_prob"]),
            "centroid_x": float(cell["centroid"][0]),
            "centroid_y": float(cell["centroid"][1]),
            "valid": metrics["valid"],
        }
        if not metrics["valid"]:
            invalid += 1
            for metric in METRICS:
                row[metric] = np.nan
        else:
            h_mean, h_std = hematoxylin_stats(slide, cell["contour"], metrics["bounds"])
            for metric in METRICS:
                if metric == "hematoxylin_mean":
                    row[metric] = h_mean
                elif metric == "hematoxylin_std":
                    row[metric] = h_std
                else:
                    row[metric] = metrics[metric]
        rows.append(row)
        if i % 5000 == 0:
            print(f"measured {i}/{len(cells)}")

    csv_path = out / "nuclear_morphology.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    valid_rows = [row for row in rows if row["valid"]]
    summary = {"invalid_excluded": invalid, "classes": {}}
    for name in ["Connective", "Inflammatory", "Neoplastic"]:
        class_rows = [row for row in valid_rows if row["class"] == name]
        summary["classes"][name] = {metric: summarize([row[metric] for row in class_rows]) for metric in METRICS}
        summary["classes"][name]["n_valid"] = len(class_rows)
        summary["classes"][name]["n_invalid"] = sum(
            1 for row in rows if row["class"] == name and not row["valid"]
        )

    labels = {
        "area_um2": "Nuclear area (µm²)",
        "perimeter_um": "Nuclear perimeter (µm)",
        "equiv_diameter_um": "Equivalent diameter (µm)",
        "circularity": "Circularity (4πA/P²)",
        "eccentricity": "Eccentricity",
        "solidity": "Solidity",
        "aspect_ratio": "Bounding-box aspect ratio",
        "hematoxylin_mean": "Mean hematoxylin OD",
        "hematoxylin_std": "Hematoxylin OD variation",
    }
    for metric, ylabel in labels.items():
        plot_metric(valid_rows, metric, fig_dir / f"{metric}.png", ylabel, cfg["palette"])

    summary["color_deconvolution"] = (
        "Hematoxylin optical density was estimated with skimage.color.rgb2hed, "
        "which implements the Ruifrok-Johnston H&E stain matrix. Values are "
        "relative optical-density units, not calibrated stain concentrations."
    )
    with (out / "morphology_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    slide.close()
    print("wrote", csv_path)
    print("invalid excluded", invalid)


if __name__ == "__main__":
    main()
