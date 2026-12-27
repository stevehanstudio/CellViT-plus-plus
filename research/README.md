# Research workflows

This directory contains research-specific analysis that is separate from the
original CellViT++ inference package.

## Phase 5A: example-slide visual validation

Activate the existing `cellvit` environment, then run from the repository
root.

Initial visualization and morphology workflow:

```bash
python research/scripts/run_phase5a.py
```

Extended review of histology-candidate ROIs, all 37 neoplastic predictions,
orientation, and expanded QC:

```bash
python research/scripts/run_phase5a_complete.py
python research/scripts/export_hroi_geojson.py
python -m unittest research.tests.test_phase5a
```

Phase 5A.1 corrected the structure-tensor coordinate convention and replaced
ID-based neoplastic clustering with DBSCAN in micrometers. Public
documentation uses generic aliases for private research slides.

## Accessible visualization

Class colors, marker shapes, marker sizes, drawing order and the density
colormap are defined in `research/configs/visualization_palette.yaml` and
loaded by `research/scripts/viz_palette.py`. Per-slide overrides go in
`visualization.overrides` of the workflow config.

```bash
python research/scripts/accessible_figures.py
python research/scripts/accessible_figures.py --marker-scale 1.3 --colormap inferno
```

With the accessible palette active, research figures are written to
`figures/accessible/` inside the output directory, so earlier figures stay
in place. Set `visualization.palette: legacy` to reproduce the original
Phase 5A colors and locations.

The default configuration is
`research/configs/phase5a_jp2k33003.yaml`. Paths are relative to the
repository root so the same workflow can later be pointed at another slide
by editing that file or passing `--config`.

Generated figures, converted GeoJSON, morphology tables and QuPath helper
files are written to `research/outputs/phase5a_jp2k33003/`. That directory
is gitignored.

The educational report is
`reports/05a_example_slide_visual_validation.md`.

QuPath import instructions are in `research/qupath/README.md`.
