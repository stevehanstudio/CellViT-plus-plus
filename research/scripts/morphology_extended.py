#!/usr/bin/env python3
"""Extended nuclear morphology, including axes and orientation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase5a_common import figure_dir, class_name, ensure_dir, load_config, load_json, prediction_paths
from viz_palette import style_violin_and_box
from phase5a_geometry import polygon_morphology


METRICS = [
    "area_um2",
    "perimeter_um",
    "equiv_diameter_um",
    "major_axis_um",
    "minor_axis_um",
    "aspect_ratio",
    "eccentricity",
    "solidity",
    "circularity",
    "orientation_deg",
]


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
    data, labels = [], []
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
    fig_dir = figure_dir(cfg, "morphology_extended")
    cells = load_json(prediction_paths(cfg)["cells_json"])["cells"]
    import openslide

    slide = openslide.OpenSlide(str(cfg["slide_path"]))
    mpp = float(slide.properties["openslide.mpp-x"])
    slide.close()

    rows = []
    invalid = 0
    repaired = []
    for i, cell in enumerate(cells, start=1):
        metrics = polygon_morphology(cell["contour"], mpp)
        row = {
            "cell_index": i,
            "class": class_name(cell["type"]),
            "type_prob": float(cell["type_prob"]),
            "centroid_x": float(cell["centroid"][0]),
            "centroid_y": float(cell["centroid"][1]),
            "valid": metrics["valid"],
            "invalid_reason": metrics.get("invalid_reason"),
            "shape_group": None,
        }
        if not metrics["valid"]:
            invalid += 1
            for metric in METRICS:
                row[metric] = np.nan
            # Store a separately documented repair attempt; do not replace original contour.
            from shapely.geometry import Polygon

            repaired_poly = Polygon(cell["contour"]).buffer(0)
            repaired.append(
                {
                    "cell_index": i,
                    "repair_method": "shapely buffer(0)",
                    "repaired_valid": bool(repaired_poly.is_valid) and (not repaired_poly.is_empty) and repaired_poly.area > 0,
                    "repaired_area_px": float(repaired_poly.area) if not repaired_poly.is_empty else 0.0,
                }
            )
        else:
            for metric in METRICS:
                row[metric] = metrics[metric]
            if metrics["eccentricity"] >= 0.85:
                row["shape_group"] = "elongated"
            elif metrics["eccentricity"] <= 0.55:
                row["shape_group"] = "rounded"
            else:
                row["shape_group"] = "intermediate"
        rows.append(row)
        if i % 5000 == 0:
            print(f"measured {i}/{len(cells)}")

    csv_path = out / "nuclear_morphology_extended.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    valid_rows = [row for row in rows if row["valid"]]
    summary = {"invalid_excluded": invalid, "classes": {}, "shape_groups": {}}
    for name in ["Connective", "Inflammatory", "Neoplastic"]:
        class_rows = [row for row in valid_rows if row["class"] == name]
        summary["classes"][name] = {metric: summarize([row[metric] for row in class_rows]) for metric in METRICS}
        summary["classes"][name]["n_valid"] = len(class_rows)
        summary["classes"][name]["n_invalid"] = sum(1 for row in rows if row["class"] == name and not row["valid"])
        summary["classes"][name]["n_elongated"] = sum(1 for row in class_rows if row["shape_group"] == "elongated")
        summary["classes"][name]["n_rounded"] = sum(1 for row in class_rows if row["shape_group"] == "rounded")
        summary["classes"][name]["n_intermediate"] = sum(1 for row in class_rows if row["shape_group"] == "intermediate")

    for group in ["elongated", "rounded", "intermediate"]:
        group_rows = [row for row in valid_rows if row["shape_group"] == group]
        counts = {}
        for name in ["Connective", "Inflammatory", "Neoplastic"]:
            counts[name] = sum(1 for row in group_rows if row["class"] == name)
        summary["shape_groups"][group] = {"n": len(group_rows), "by_class": counts}

    labels = {
        "area_um2": "Nuclear area (µm²)",
        "perimeter_um": "Nuclear perimeter (µm)",
        "equiv_diameter_um": "Equivalent diameter (µm)",
        "major_axis_um": "Major axis (µm)",
        "minor_axis_um": "Minor axis (µm)",
        "aspect_ratio": "Bounding-box aspect ratio",
        "eccentricity": "Eccentricity",
        "solidity": "Solidity",
        "circularity": "Circularity (4πA/P²)",
        "orientation_deg": "Axial orientation (degrees)",
    }
    for metric, ylabel in labels.items():
        plot_metric(valid_rows, metric, fig_dir / f"{metric}.png", ylabel, cfg["palette"])

    # Classification pattern among elongated vs rounded nuclei.
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    groups = ["rounded", "intermediate", "elongated"]
    classes = ["Connective", "Inflammatory", "Neoplastic"]
    x = np.arange(len(groups))
    width = 0.25
    for i, name in enumerate(classes):
        vals = []
        for group in groups:
            n_group = summary["shape_groups"][group]["n"] or 1
            vals.append(100.0 * summary["shape_groups"][group]["by_class"][name] / n_group)
        palette = cfg["palette"]
        if palette is None:
            ax.bar(x + (i - 1) * width, vals, width, label=name)
        else:
            ax.bar(x + (i - 1) * width, vals, width, label=name, color=palette.hex(name),
                   edgecolor="#222222", hatch=palette.classes[name]["hatch"])
    ax.set_xticks(x, groups)
    ax.set_ylabel("Percent of shape group")
    ax.set_title("Predicted class composition by nuclear shape group")
    ax.legend()
    fig.savefig(fig_dir / "shape_group_class_composition.png", dpi=160)
    plt.close(fig)

    summary["axis_definition"] = (
        "Major and minor axes are ellipse axes derived from contour second moments "
        "and scaled so the ellipse area matches the polygon area."
    )
    summary["shape_group_definition"] = {
        "elongated": "eccentricity >= 0.85",
        "rounded": "eccentricity <= 0.55",
        "intermediate": "0.55 < eccentricity < 0.85",
    }
    summary["repair"] = {
        "n_attempted": len(repaired),
        "n_repaired_valid": int(sum(item["repaired_valid"] for item in repaired)),
        "method": "shapely.geometry.Polygon.buffer(0)",
        "used_for_primary_measurements": False,
        "note": "Repaired geometries are stored separately and were not used for the primary morphology table.",
    }
    with (out / "morphology_extended_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    with (out / "invalid_contour_repair_attempts.json").open("w") as handle:
        json.dump(repaired, handle, indent=2)
    print("wrote", csv_path)
    print("invalid excluded", invalid)


if __name__ == "__main__":
    main()
