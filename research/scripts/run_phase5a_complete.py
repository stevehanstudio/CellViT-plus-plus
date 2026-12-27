#!/usr/bin/env python3
"""Run the extended Phase 5A analyses without regenerating earlier outputs."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


SCRIPTS = [
    "validate_predictions.py",
    "histology_roi_gallery.py",
    "neoplastic_review.py",
    "cluster_review.py",
    "morphology_extended.py",
    "orientation_analysis.py",
    "qc_extended.py",
    "export_hroi_geojson.py",
    "accessible_figures.py",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    for name in SCRIPTS:
        cmd = [sys.executable, str(here / name)]
        if args.config is not None:
            cmd.extend(["--config", str(args.config)])
        print("==>", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=str(here))


if __name__ == "__main__":
    main()
