#!/usr/bin/env python3
"""Run the Phase 5A visualization and morphology workflow."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


SCRIPTS = [
    "validate_predictions.py",
    "convert_qupath.py",
    "whole_slide_figures.py",
    "select_rois.py",
    "nuclear_galleries.py",
    "morphology.py",
    "segmentation_qc.py",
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
