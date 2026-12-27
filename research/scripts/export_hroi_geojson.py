#!/usr/bin/env python3
"""Export histology-candidate ROI rectangles as QuPath annotations."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from phase5a_common import ensure_dir, load_config


def rectangle_feature(row: dict) -> dict:
    x = float(row["x_px"])
    y = float(row["y_px"])
    w = float(row["width_px"])
    h = float(row["height_px"])
    ring = [[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]]
    return {
        "type": "Feature",
        "id": row["roi_id"],
        "geometry": {"type": "Polygon", "coordinates": [ring]},
        "properties": {
            "objectType": "annotation",
            "classification": {"name": row["roi_id"], "color": [80, 80, 80]},
            "name": f"{row['roi_id']}: {row['reason']}",
            "measurements": {
                "x_um": float(row["x_um"]),
                "y_um": float(row["y_um"]),
                "n_nuclei": int(row["n_nuclei"]),
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    csv_path = cfg["output_dir"] / "roi_panels_4" / "histology_roi_summary.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing histology ROI table: {csv_path}")
    with csv_path.open() as handle:
        rows = list(csv.DictReader(handle))
    out = ensure_dir(cfg["output_dir"] / "qupath")
    payload = {"type": "FeatureCollection", "features": [rectangle_feature(row) for row in rows]}
    out_path = out / "histology_rois.geojson"
    with out_path.open("w") as handle:
        json.dump(payload, handle)
    print("wrote", out_path, "n=", len(rows))


if __name__ == "__main__":
    main()
