#!/usr/bin/env python3
"""Convert grouped CellViT++ GeoJSON into individual QuPath detection objects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from phase5a_common import (
    class_name,
    ensure_dir,
    load_config,
    load_json,
    prediction_paths,
)
from viz_palette import DEFAULT_PALETTE_PATH, load_palette


def polygon_feature(cell: dict, index: int, colors: dict) -> dict:
    name = class_name(cell["type"])
    ring = [[float(x), float(y)] for x, y in cell["contour"]]
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    return {
        "type": "Feature",
        "id": f"cellvit-{index}",
        "geometry": {"type": "Polygon", "coordinates": [ring]},
        "properties": {
            "objectType": "detection",
            "classification": {"name": name, "color": list(colors[name])},
            "measurements": {
                "type_prob": float(cell.get("type_prob", 0.0)),
                "centroid_x": float(cell["centroid"][0]),
                "centroid_y": float(cell["centroid"][1]),
            },
        },
    }


def point_feature(cell: dict, index: int, colors: dict) -> dict:
    name = class_name(cell["type"])
    return {
        "type": "Feature",
        "id": f"cellvit-pt-{index}",
        "geometry": {
            "type": "Point",
            "coordinates": [float(cell["centroid"][0]), float(cell["centroid"][1])],
        },
        "properties": {
            "objectType": "detection",
            "classification": {"name": name, "color": list(colors[name])},
        },
    }


def write_geojson(path: Path, features: list[dict]) -> None:
    payload = {"type": "FeatureCollection", "features": features}
    with path.open("w") as handle:
        json.dump(payload, handle)


def inspect_original_geojson(path: Path) -> dict:
    obj = load_json(path)
    features = obj["features"] if isinstance(obj, dict) else obj
    summary = []
    for feature in features:
        geom = feature.get("geometry", {})
        props = feature.get("properties", {})
        coords = geom.get("coordinates") or []
        summary.append(
            {
                "geometry_type": geom.get("type"),
                "n_parts": len(coords),
                "objectType": props.get("objectType"),
                "classification": props.get("classification"),
            }
        )
    return {"n_features": len(features), "features": summary}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--accessible",
        action="store_true",
        help="Write a separate export under qupath/accessible/ using the accessible palette",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    paths = prediction_paths(cfg)
    if args.accessible:
        vis = cfg.get("visualization") or {}
        palette = load_palette(cfg["_root"] / vis.get("palette_path", DEFAULT_PALETTE_PATH), vis.get("overrides"))
        out = ensure_dir(cfg["output_dir"] / "qupath" / "accessible")
        colors = palette.colors
    else:
        out = ensure_dir(cfg["output_dir"] / "qupath")
        colors = cfg["legacy_class_colors"]

    original = {
        "detection": inspect_original_geojson(paths["detection_geojson"]),
        "segmentation": inspect_original_geojson(paths["cells_geojson"]),
    }
    with (out / "original_geojson_structure.json").open("w") as handle:
        json.dump(original, handle, indent=2)

    seg = load_json(paths["cells_json"])
    polygons = [
        polygon_feature(cell, i, colors) for i, cell in enumerate(seg["cells"], start=1)
    ]
    points = [
        point_feature(cell, i, colors) for i, cell in enumerate(seg["cells"], start=1)
    ]
    write_geojson(out / "cellvit_nuclei_polygons.geojson", polygons)
    write_geojson(out / "cellvit_nuclei_centroids.geojson", points)
    print("wrote", out / "cellvit_nuclei_polygons.geojson", "n=", len(polygons))
    print("wrote", out / "cellvit_nuclei_centroids.geojson", "n=", len(points))
    print("original segmentation features", original["segmentation"]["n_features"])
    print("original detection features", original["detection"]["n_features"])


if __name__ == "__main__":
    main()
