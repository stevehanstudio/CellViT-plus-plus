#!/usr/bin/env python3
"""Confirm Phase 5A prediction files and previously established counts."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch

from phase5a_common import class_name, load_config, load_json, prediction_paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    paths = prediction_paths(cfg)
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing prediction files:\n" + "\n".join(missing))

    det = load_json(paths["detection_json"])
    seg = load_json(paths["cells_json"])
    counts = Counter(class_name(cell["type"]) for cell in det["cells"])
    print("detection_json", paths["detection_json"])
    print("cells_json", paths["cells_json"])
    print("detection_geojson", paths["detection_geojson"])
    print("cells_geojson", paths["cells_geojson"])
    print("graph", paths["graph"])
    print("n_detection", len(det["cells"]))
    print("n_segmentation", len(seg["cells"]))
    print("counts", dict(counts))

    from cellvit.data.dataclass.cell_graph import CellGraphDataWSI

    with torch.serialization.safe_globals([CellGraphDataWSI]):
        graph = torch.load(paths["graph"], map_location="cpu")
    print("embedding_shape", tuple(graph.x.shape))

    expected = {
        "n": 37933,
        "Connective": 34333,
        "Inflammatory": 3563,
        "Neoplastic": 37,
        "embed": (37933, 1280),
    }
    ok = (
        len(det["cells"]) == expected["n"]
        and len(seg["cells"]) == expected["n"]
        and counts.get("Connective", 0) == expected["Connective"]
        and counts.get("Inflammatory", 0) == expected["Inflammatory"]
        and counts.get("Neoplastic", 0) == expected["Neoplastic"]
        and tuple(graph.x.shape) == expected["embed"]
    )
    print("validation", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
