# Research workflows

This directory contains research-specific analysis that is separate from the
original CellViT++ inference package.

## Phase 5A: example-slide visual validation

Activate the existing `cellvit` environment, then run from the repository
root:

```bash
python research/scripts/run_phase5a.py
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
