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
