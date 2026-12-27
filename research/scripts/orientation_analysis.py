#!/usr/bin/env python3
"""Compare nuclear orientation with local tissue orientation.

The previous Phase 5A implementation unpacked the default scikit-image
``structure_tensor`` return order as Axx, Axy, Ayy. That default order is
Arr, Arc, Acc, so the reported fiber angles were not in Cartesian image
coordinates. This script uses ``order='xy'`` and compares nuclear and tissue
orientation only after that correction.
"""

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
from scipy.ndimage import distance_transform_edt

from orientation_measure import (
    cartesian_structure_tensor,
    eosin_od,
    fill_masked_pixels,
    fiber_orientation_from_tensor,
    fiber_orientation_map,
    grayscale_image,
    paired_deltas,
    rasterize_contours,
    summarize_deltas,
    tensor_orientation_in_annulus,
)
from phase5a_common import (
    figure_dir,
    add_title,
    class_name,
    draw_scale_bar,
    ensure_dir,
    load_config,
    load_json,
    prediction_paths,
)
from phase5a_geometry import axial_delta_deg, axial_mean_deg, polygon_morphology, um_to_px


PREVIOUS_PHASE5A = {
    "n_rois": 4,
    "n_nuclei": 253,
    "median_axial_delta_deg": 40.63819363370004,
    "mean_axial_delta_deg": 41.54802678272877,
    "fraction_delta_le_20": 0.2727272727272727,
    "note": (
        "Published Phase 5A values used default structure_tensor order='rc' "
        "unpacked as Axx, Axy, Ayy, and sampled tissue orientation at the "
        "nuclear centroid."
    ),
    "rois": [
        {"roi_id": "HROI-01", "median_axial_delta_deg": 22.2168877266662, "fiber_mean_orientation_deg": 128.29350145460623},
        {"roi_id": "HROI-02", "median_axial_delta_deg": 52.85934311819112, "fiber_mean_orientation_deg": 95.81580790665996},
        {"roi_id": "HROI-03", "median_axial_delta_deg": 46.43840996529707, "fiber_mean_orientation_deg": 109.73496571103553},
        {"roi_id": "HROI-11", "median_axial_delta_deg": 35.93093289277753, "fiber_mean_orientation_deg": 116.48555864229914},
    ],
}


def um_sigma_px(sigma_um: float, mpp: float) -> float:
    return max(0.6, float(sigma_um) / float(mpp))


def draw_orientation_panel(rgb, rows, roi, mpp, fiber, coherence, title_suffix):
    image = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(image)
    step = 28
    height, width = fiber.shape
    for y in range(step // 2, height, step):
        for x in range(step // 2, width, step):
            if coherence[y, x] < 0.25:
                continue
            ang = np.deg2rad(fiber[y, x])
            dx = 10 * np.cos(ang)
            dy = 10 * np.sin(ang)
            draw.line([(x - dx, y - dy), (x + dx, y + dy)], fill=(255, 220, 40), width=1)
    for row in rows:
        if not np.isfinite(row["nuclear_orientation_deg"]):
            continue
        cx = row["centroid_x_px"] - roi["x"]
        cy = row["centroid_y_px"] - roi["y"]
        if not (0 <= cx < width and 0 <= cy < height):
            continue
        ang = np.deg2rad(row["nuclear_orientation_deg"])
        length = max(6.0, row["major_axis_um"] / mpp / 2.0)
        dx = length * np.cos(ang)
        dy = length * np.sin(ang)
        color = (20, 90, 200) if row["reliable"] else (150, 150, 150)
        draw.line([(cx - dx, cy - dy), (cx + dx, cy + dy)], fill=color, width=1)
    draw_scale_bar(image, mpp, 50.0)
    return add_title(
        image,
        f"{roi['roi_id']} orientation overlay",
        title_suffix,
    )


def permute_within_roi(nuclear, fiber, rng, n_perm=499):
    observed = summarize_deltas(paired_deltas(nuclear, fiber))
    if observed["n"] < 3:
        return {"n_perm": 0, "observed": observed}
    fiber = np.asarray(fiber, dtype=float)
    nuc = np.asarray(nuclear, dtype=float)
    perm_medians = []
    perm_scores = []
    for _ in range(n_perm):
        shuffled = rng.permutation(fiber)
        stats = summarize_deltas(paired_deltas(nuc, shuffled))
        perm_medians.append(stats["median_axial_delta_deg"])
        perm_scores.append(stats["alignment_score"])
    perm_medians = np.asarray(perm_medians, dtype=float)
    perm_scores = np.asarray(perm_scores, dtype=float)
    return {
        "n_perm": n_perm,
        "observed_median": observed["median_axial_delta_deg"],
        "observed_score": observed["alignment_score"],
        "null_median_mean": float(np.mean(perm_medians)),
        "null_score_mean": float(np.mean(perm_scores)),
        "median_percentile": float(np.mean(perm_medians <= observed["median_axial_delta_deg"])),
        "score_percentile": float(np.mean(perm_scores <= observed["alignment_score"])),
        "note": (
            "Within-ROI permutation of tissue angles. Nuclei from one ROI share "
            "tissue and are not treated as independent biological replicates."
        ),
    }


def spatial_shift_null(fiber_map, coherence, rows, rng, n_perm=199):
    """Toroidal shift of the tissue-orientation map as a spatial null."""
    if not rows:
        return {"n_perm": 0}
    height, width = fiber_map.shape
    observed = [row["delta_primary_deg"] for row in rows if row["reliable"] and np.isfinite(row["delta_primary_deg"])]
    observed_stats = summarize_deltas(observed)
    scores = []
    medians = []
    for _ in range(n_perm):
        dy = int(rng.integers(8, max(9, height - 8)))
        dx = int(rng.integers(8, max(9, width - 8)))
        shifted = np.roll(np.roll(fiber_map, dy, axis=0), dx, axis=1)
        deltas = []
        for row in rows:
            if not row["reliable"]:
                continue
            x = int(np.clip(round(row["local_x"]), 0, width - 1))
            y = int(np.clip(round(row["local_y"]), 0, height - 1))
            deltas.append(axial_delta_deg(row["nuclear_orientation_deg"], float(shifted[y, x])))
        stats = summarize_deltas(deltas)
        if stats["n"]:
            medians.append(stats["median_axial_delta_deg"])
            scores.append(stats["alignment_score"])
    if not medians:
        return {"n_perm": 0, "observed": observed_stats}
    return {
        "n_perm": len(medians),
        "observed_median": observed_stats["median_axial_delta_deg"],
        "observed_score": observed_stats["alignment_score"],
        "null_median_mean": float(np.mean(medians)),
        "null_score_mean": float(np.mean(scores)),
        "score_percentile": float(np.mean(np.asarray(scores) <= observed_stats["alignment_score"])),
        "note": "Toroidal shift preserves spatial structure of the tissue map while breaking nuclear pairing.",
    }


def local_centroid_measurement(fiber, coherence, x, y):
    height, width = fiber.shape
    ix = int(np.clip(round(x), 0, width - 1))
    iy = int(np.clip(round(y), 0, height - 1))
    return float(fiber[iy, ix]), float(coherence[iy, ix])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = figure_dir(cfg, "orientation")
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
    rng = np.random.default_rng(int(cfg["random_seed"]))
    primary_neighborhood_um = float(cfg.get("orientation_neighborhood_um", 12.0))
    neighborhood_scales = [float(v) for v in cfg.get("orientation_neighborhood_scales_um", [8.0, 12.0, 16.0])]
    sigma_um = float(cfg.get("orientation_sigma_um", 1.0))
    sigma_scales_um = [float(v) for v in cfg.get("orientation_sigma_scales_um", [0.5, 1.0, 2.0])]
    min_ecc = float(cfg.get("orientation_min_eccentricity", 0.75))
    min_coherence = float(cfg.get("orientation_min_coherence", 0.25))
    sigma_px = um_sigma_px(sigma_um, mpp)

    nucleus_rows = []
    roi_summaries = []
    sensitivity = {
        "neighborhood_um": {},
        "sigma_um": {},
        "image_channel": {},
        "eccentricity": {},
        "coherence": {},
    }

    for roi in selected:
        rgb = np.array(
            slide.read_region((roi["x_px"], roi["y_px"]), 0, (roi["width_px"], roi["height_px"])).convert("RGB")
        )
        gray = grayscale_image(rgb)
        eosin = eosin_od(rgb)
        local_cells = [
            cell
            for cell in cells
            if roi["x_px"] <= cell["centroid"][0] < roi["x_px"] + roi["width_px"]
            and roi["y_px"] <= cell["centroid"][1] < roi["y_px"] + roi["height_px"]
        ]
        nuclear_mask = rasterize_contours(gray.shape, [cell["contour"] for cell in local_cells], (roi["x_px"], roi["y_px"]))
        gray_filled = fill_masked_pixels(gray, nuclear_mask)
        eosin_filled = fill_masked_pixels(eosin, nuclear_mask)

        fiber_a, coh_a = fiber_orientation_map(gray, sigma=sigma_px)
        fiber_b, coh_b = fiber_orientation_map(gray_filled, sigma=sigma_px)
        axx_c, axy_c, ayy_c = cartesian_structure_tensor(eosin_filled, sigma=sigma_px)
        fiber_c, coh_c = fiber_orientation_from_tensor(axx_c, axy_c, ayy_c)
        dist_out = distance_transform_edt(~nuclear_mask)

        roi_rows = []
        for cell in local_cells:
            metrics = polygon_morphology(cell["contour"], mpp)
            if not metrics["valid"] or not np.isfinite(metrics["orientation_deg"]):
                continue
            local_x = float(cell["centroid"][0] - roi["x_px"])
            local_y = float(cell["centroid"][1] - roi["y_px"])
            fiber_cent, coh_cent = local_centroid_measurement(fiber_a, coh_a, local_x, local_y)
            fiber_excl, coh_excl = local_centroid_measurement(fiber_b, coh_b, local_x, local_y)

            scale_measurements = {}
            for scale_um in neighborhood_scales:
                outer_px = scale_um / mpp
                inner_px = max(1.0, 1.0 / mpp)
                yy, xx = np.ogrid[: gray.shape[0], : gray.shape[1]]
                dist_cent = np.sqrt((yy - local_y) ** 2 + (xx - local_x) ** 2)
                annulus = (~nuclear_mask) & (dist_out >= inner_px) & (dist_cent <= outer_px)
                angle, coh, n_pix = tensor_orientation_in_annulus(axx_c, axy_c, ayy_c, annulus)
                scale_measurements[str(scale_um)] = {
                    "fiber_orientation_deg": angle,
                    "coherence": coh,
                    "n_pixels": n_pix,
                    "delta_deg": axial_delta_deg(metrics["orientation_deg"], angle) if np.isfinite(angle) else np.nan,
                }

            primary = scale_measurements[str(primary_neighborhood_um)]
            reliable = bool(
                metrics["eccentricity"] >= min_ecc
                and np.isfinite(primary["fiber_orientation_deg"])
                and primary["coherence"] >= min_coherence
                and primary["n_pixels"] >= 20
            )
            row = {
                "roi_id": roi["roi_id"],
                "class": class_name(cell["type"]),
                "centroid_x_px": float(cell["centroid"][0]),
                "centroid_y_px": float(cell["centroid"][1]),
                "local_x": local_x,
                "local_y": local_y,
                "nuclear_orientation_deg": float(metrics["orientation_deg"]),
                "eccentricity": float(metrics["eccentricity"]),
                "major_axis_um": float(metrics["major_axis_um"]),
                "elongated": bool(metrics["eccentricity"] >= 0.85),
                "approach_a_fiber_deg": fiber_cent,
                "approach_a_coherence": coh_cent,
                "approach_a_delta_deg": axial_delta_deg(metrics["orientation_deg"], fiber_cent),
                "approach_b_fiber_deg": fiber_excl,
                "approach_b_coherence": coh_excl,
                "approach_b_delta_deg": axial_delta_deg(metrics["orientation_deg"], fiber_excl),
                "approach_c_fiber_deg": primary["fiber_orientation_deg"],
                "approach_c_coherence": primary["coherence"],
                "approach_c_delta_deg": primary["delta_deg"],
                "approach_c_n_pixels": primary["n_pixels"],
                "delta_primary_deg": primary["delta_deg"],
                "reliable": reliable,
                "scale_measurements": scale_measurements,
            }
            roi_rows.append(row)
            nucleus_rows.append(row)

        reliable_rows = [row for row in roi_rows if row["reliable"]]
        unfiltered = summarize_deltas([row["delta_primary_deg"] for row in roi_rows])
        filtered = summarize_deltas([row["delta_primary_deg"] for row in reliable_rows])
        nuclear_angles = [row["nuclear_orientation_deg"] for row in reliable_rows]
        fiber_angles = [row["approach_c_fiber_deg"] for row in reliable_rows]
        mean_nuc, r_nuc = axial_mean_deg(nuclear_angles)
        mean_fib, r_fib = axial_mean_deg(fiber_angles)
        roi_summaries.append(
            {
                "roi_id": roi["roi_id"],
                "reason": roi["reason"],
                "n_oriented_nuclei": len(roi_rows),
                "n_reliable": len(reliable_rows),
                "n_excluded": len(roi_rows) - len(reliable_rows),
                "nuclear_mean_orientation_deg": mean_nuc,
                "nuclear_resultant_length": r_nuc,
                "fiber_mean_orientation_deg": mean_fib,
                "fiber_resultant_length": r_fib,
                "unfiltered": unfiltered,
                "filtered": filtered,
                "approach_a_unfiltered": summarize_deltas([row["approach_a_delta_deg"] for row in roi_rows]),
                "approach_b_unfiltered": summarize_deltas([row["approach_b_delta_deg"] for row in roi_rows]),
                "approach_c_unfiltered": unfiltered,
                "permutation": permute_within_roi(nuclear_angles, fiber_angles, rng),
                "spatial_shift_null": spatial_shift_null(fiber_c, coh_c, roi_rows, rng),
            }
        )
        overlay = draw_orientation_panel(
            rgb,
            roi_rows,
            {"roi_id": roi["roi_id"], "x": roi["x_px"], "y": roi["y_px"]},
            mpp,
            fiber_c,
            coh_c,
            "Blue: reliable nuclear axes. Gray: excluded nuclei. Yellow: eosin structure-tensor axis.",
        )
        overlay.save(out / f"{roi['roi_id']}_orientation.png")

        for scale_um in neighborhood_scales:
            sensitivity["neighborhood_um"].setdefault(str(scale_um), []).extend(
                [row["scale_measurements"][str(scale_um)]["delta_deg"] for row in roi_rows]
            )

        for sigma_try in sigma_scales_um:
            axx_s, axy_s, ayy_s = cartesian_structure_tensor(eosin_filled, sigma=um_sigma_px(sigma_try, mpp))
            deltas = []
            for row in roi_rows:
                outer_px = primary_neighborhood_um / mpp
                inner_px = max(1.0, 1.0 / mpp)
                yy, xx = np.ogrid[: gray.shape[0], : gray.shape[1]]
                dist_cent = np.sqrt((yy - row["local_y"]) ** 2 + (xx - row["local_x"]) ** 2)
                dist_out = distance_transform_edt(~nuclear_mask)
                annulus = (~nuclear_mask) & (dist_out >= inner_px) & (dist_cent <= outer_px)
                angle, _, _ = tensor_orientation_in_annulus(axx_s, axy_s, ayy_s, annulus)
                if np.isfinite(angle):
                    deltas.append(axial_delta_deg(row["nuclear_orientation_deg"], angle))
            sensitivity["sigma_um"].setdefault(str(sigma_try), []).extend(deltas)

        axx_g, axy_g, ayy_g = cartesian_structure_tensor(gray_filled, sigma=sigma_px)
        gray_deltas = []
        for row in roi_rows:
            outer_px = primary_neighborhood_um / mpp
            inner_px = max(1.0, 1.0 / mpp)
            yy, xx = np.ogrid[: gray.shape[0], : gray.shape[1]]
            dist_cent = np.sqrt((yy - row["local_y"]) ** 2 + (xx - row["local_x"]) ** 2)
            dist_out = distance_transform_edt(~nuclear_mask)
            annulus = (~nuclear_mask) & (dist_out >= inner_px) & (dist_cent <= outer_px)
            angle, _, _ = tensor_orientation_in_annulus(axx_g, axy_g, ayy_g, annulus)
            if np.isfinite(angle):
                gray_deltas.append(axial_delta_deg(row["nuclear_orientation_deg"], angle))
        sensitivity["image_channel"].setdefault("eosin_primary", []).extend(
            [row["delta_primary_deg"] for row in roi_rows]
        )
        sensitivity["image_channel"].setdefault("grayscale_filled", []).extend(gray_deltas)

    csv_path = table_dir / "orientation_nuclei.csv"
    csv_fields = [
        "roi_id",
        "class",
        "centroid_x_px",
        "centroid_y_px",
        "nuclear_orientation_deg",
        "eccentricity",
        "major_axis_um",
        "elongated",
        "approach_a_fiber_deg",
        "approach_a_coherence",
        "approach_a_delta_deg",
        "approach_b_fiber_deg",
        "approach_b_coherence",
        "approach_b_delta_deg",
        "approach_c_fiber_deg",
        "approach_c_coherence",
        "approach_c_delta_deg",
        "approach_c_n_pixels",
        "reliable",
    ]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in nucleus_rows:
            writer.writerow({key: row[key] for key in csv_fields})

    filtered_rows = [row for row in nucleus_rows if row["reliable"]]
    unfiltered_primary = summarize_deltas([row["delta_primary_deg"] for row in nucleus_rows])
    filtered_primary = summarize_deltas([row["delta_primary_deg"] for row in filtered_rows])

    def group_summary(rows, key):
        groups = {}
        for row in rows:
            groups.setdefault(row[key], []).append(row["delta_primary_deg"])
        return {str(name): summarize_deltas(vals) for name, vals in groups.items()}

    sensitivity_summary = {
        "neighborhood_um": {key: summarize_deltas(vals) for key, vals in sensitivity["neighborhood_um"].items()},
        "sigma_um": {key: summarize_deltas(vals) for key, vals in sensitivity["sigma_um"].items()},
        "image_channel": {key: summarize_deltas(vals) for key, vals in sensitivity["image_channel"].items()},
        "eccentricity": {
            "ecc_ge_0.70": summarize_deltas([row["delta_primary_deg"] for row in nucleus_rows if row["eccentricity"] >= 0.70]),
            "ecc_ge_0.75": summarize_deltas([row["delta_primary_deg"] for row in nucleus_rows if row["eccentricity"] >= 0.75]),
            "ecc_ge_0.85": summarize_deltas([row["delta_primary_deg"] for row in nucleus_rows if row["eccentricity"] >= 0.85]),
        },
        "coherence": {
            "coh_ge_0.15": summarize_deltas(
                [row["delta_primary_deg"] for row in nucleus_rows if row["approach_c_coherence"] >= 0.15]
            ),
            "coh_ge_0.25": summarize_deltas(
                [row["delta_primary_deg"] for row in nucleus_rows if row["approach_c_coherence"] >= 0.25]
            ),
            "coh_ge_0.40": summarize_deltas(
                [row["delta_primary_deg"] for row in nucleus_rows if row["approach_c_coherence"] >= 0.40]
            ),
        },
    }

    palette = cfg["palette"]
    series = palette.series_colors if palette is not None else ["#2c6fbb", "#8aa4c8", "#5b8c5a"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), constrained_layout=True)
    axes[0].hist(
        [row["delta_primary_deg"] for row in nucleus_rows if np.isfinite(row["delta_primary_deg"])],
        bins=18,
        range=(0, 90),
        color=series[1] if palette is None else "#9ECAE1",
        edgecolor="white",
    )
    axes[0].axvline(45.0, color="#444444", linestyle="--", label="Uniform-null median 45°")
    axes[0].set_title("Unfiltered primary deltas")
    axes[0].set_xlabel("Axial difference (degrees)")
    axes[0].set_ylabel("Nuclei")
    axes[0].legend()
    axes[1].hist(
        [row["delta_primary_deg"] for row in filtered_rows if np.isfinite(row["delta_primary_deg"])],
        bins=18,
        range=(0, 90),
        color=series[0],
        edgecolor="white",
    )
    axes[1].axvline(45.0, color="#444444", linestyle="--", label="Uniform-null median 45°")
    axes[1].set_title("Reliability-filtered primary deltas")
    axes[1].set_xlabel("Axial difference (degrees)")
    axes[1].legend()
    fig.savefig(out / "orientation_delta_histogram.png", dpi=160)
    plt.close(fig)

    approach_fig, ax = plt.subplots(figsize=(6.6, 4.2), constrained_layout=True)
    labels = ["A centroid", "B nucleus-excluded", "C perinuclear eosin"]
    medians = [
        summarize_deltas([row["approach_a_delta_deg"] for row in nucleus_rows])["median_axial_delta_deg"],
        summarize_deltas([row["approach_b_delta_deg"] for row in nucleus_rows])["median_axial_delta_deg"],
        summarize_deltas([row["approach_c_delta_deg"] for row in nucleus_rows])["median_axial_delta_deg"],
    ]
    if palette is None:
        ax.bar(labels, medians, color=["#8aa4c8", "#5b8c5a", "#2c6fbb"])
    else:
        bars = ax.bar(labels, medians, color=[series[4], series[1], series[0]], edgecolor="#222222")
        for bar, hatch in zip(bars, ("...", "///", "")):
            bar.set_hatch(hatch)
    ax.axhline(45.0, color="#444444", linestyle="--", label="Uniform-null median 45°")
    ax.set_ylabel("Median axial difference (degrees)")
    ax.set_title("Tissue-orientation approaches, unfiltered")
    ax.legend()
    approach_fig.savefig(out / "orientation_approach_comparison.png", dpi=160)
    plt.close(approach_fig)

    summary = {
        "coordinate_convention": {
            "image_x": "column, positive right",
            "image_y": "row, positive down",
            "angle": "degrees from +x toward +y, axial modulo 180",
            "structure_tensor_order": "xy",
            "previous_bug": "default order='rc' was unpacked as Axx, Axy, Ayy",
        },
        "primary_method": {
            "approach": "C",
            "image": "eosin optical density after nearest-tissue fill of nuclear pixels",
            "neighborhood_um": primary_neighborhood_um,
            "sigma_um": sigma_um,
            "min_eccentricity": min_ecc,
            "min_coherence": min_coherence,
            "min_annulus_pixels": 20,
        },
        "null_expectation": {
            "median_axial_delta_deg": 45.0,
            "alignment_score": 0.0,
            "note": "Independent uniformly distributed axial orientations.",
        },
        "previous_phase5a": PREVIOUS_PHASE5A,
        "corrected_unfiltered": unfiltered_primary,
        "corrected_filtered": filtered_primary,
        "n_nuclei": len(nucleus_rows),
        "n_reliable": len(filtered_rows),
        "n_excluded": len(nucleus_rows) - len(filtered_rows),
        "approaches_unfiltered": {
            "A_centroid": summarize_deltas([row["approach_a_delta_deg"] for row in nucleus_rows]),
            "B_nucleus_excluded": summarize_deltas([row["approach_b_delta_deg"] for row in nucleus_rows]),
            "C_perinuclear_eosin": summarize_deltas([row["approach_c_delta_deg"] for row in nucleus_rows]),
        },
        "by_roi": roi_summaries,
        "by_class_filtered": group_summary(filtered_rows, "class"),
        "by_elongation_filtered": group_summary(filtered_rows, "elongated"),
        "sensitivity": sensitivity_summary,
        "note": (
            "Orientation is axial with 180-degree periodicity. Alignment does not "
            "identify cell type. Structure-tensor orientation estimates local image "
            "texture, not a confirmed muscle-fiber identity. Thousands of nuclei "
            "from one slide are not independent biological replicates."
        ),
    }
    with (table_dir / "orientation_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)

    roi_csv = table_dir / "orientation_summary.csv"
    with roi_csv.open("w", newline="") as handle:
        fieldnames = [
            "roi_id",
            "reason",
            "n_oriented_nuclei",
            "n_reliable",
            "n_excluded",
            "filtered_median_axial_delta_deg",
            "filtered_alignment_score",
            "unfiltered_median_axial_delta_deg",
            "previous_median_axial_delta_deg",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        previous_by_roi = {row["roi_id"]: row["median_axial_delta_deg"] for row in PREVIOUS_PHASE5A["rois"]}
        for row in roi_summaries:
            writer.writerow(
                {
                    "roi_id": row["roi_id"],
                    "reason": row["reason"],
                    "n_oriented_nuclei": row["n_oriented_nuclei"],
                    "n_reliable": row["n_reliable"],
                    "n_excluded": row["n_excluded"],
                    "filtered_median_axial_delta_deg": row["filtered"]["median_axial_delta_deg"],
                    "filtered_alignment_score": row["filtered"]["alignment_score"],
                    "unfiltered_median_axial_delta_deg": row["unfiltered"]["median_axial_delta_deg"],
                    "previous_median_axial_delta_deg": previous_by_roi.get(row["roi_id"]),
                }
            )
    slide.close()
    print(json.dumps({k: summary[k] for k in ["n_nuclei", "n_reliable", "n_excluded", "corrected_unfiltered", "corrected_filtered", "approaches_unfiltered"]}, indent=2))


if __name__ == "__main__":
    main()
