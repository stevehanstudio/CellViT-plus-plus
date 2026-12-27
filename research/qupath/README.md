# QuPath workflow for CellViT++ example-slide predictions

Installed QuPath used for this phase: `/opt/QuPath` (QuPath v0.7.0).

These instructions assume the original H&E slide is already open.

## Why conversion is required

CellViT++ writes one GeoJSON Feature per predicted class. Detection files use
`MultiPoint` and segmentation files use `MultiPolygon`. QuPath 0.7.0 imported
the original detection file as three grouped objects. The original
segmentation `MultiPolygon` file failed to import in this QuPath build
because of geometry precision/validity errors. Converted files are therefore
required for interactive review of individual nuclei.

Use the converted files:

- `research/outputs/phase5a_jp2k33003/qupath/cellvit_nuclei_polygons.geojson`
- `research/outputs/phase5a_jp2k33003/qupath/cellvit_nuclei_centroids.geojson`
- `research/outputs/phase5a_jp2k33003/qupath/rois.geojson`
- `research/outputs/phase5a_jp2k33003/qupath/histology_rois.geojson`

Import polygons for contour and classification review. Import centroids only
when you want a centroid-only view. Do not import both files at the same time
unless you intentionally want duplicate objects.

## Color mapping

Preferred display colors used by the converted files:

| Class | Converted / figure color | Original CellViT++ GeoJSON |
|---|---|---|
| Neoplastic | red | red `[255, 0, 0]` |
| Inflammatory | blue | green `[34, 221, 77]` |
| Connective | green | blue `[35, 92, 236]` |
| Epithelial | orange | orange `[255, 159, 68]` |
| Dead | gray | yellow `[254, 255, 0]` |

## Optional accessible colors

The accessible palette is optional in QuPath. The default export keeps the
Phase 5A colors above.

| Class | Accessible color |
|---|---|
| Connective | `#0072B2` |
| Inflammatory | `#E69F00` |
| Neoplastic | `#CC79A7` |
| Epithelial | `#56B4E9` |
| Dead | `#555555` |

To recolor detections that are already imported, run
`research/qupath/apply_accessible_colors.groovy`. Pass
`research/qupath/accessible_colors.json` or the generated
`figures/accessible/qupath_colors.json` as the first argument to use a
custom mapping.

To export separate GeoJSON files with these colors:

```bash
python research/scripts/convert_qupath.py --accessible
```

Those files are written to
`research/outputs/phase5a_jp2k33003/qupath/accessible/`.

QuPath draws every centroid with the same marker shape. Use
`set_class_visibility.groovy` to inspect one class at a time.

## Open the slide

1. Start QuPath: `/opt/QuPath/bin/QuPath`
2. Open `test_database/x40_svs/JP2K-33003-2.svs` if it is not already open.
3. Confirm the image is brightfield and that the pixel size is about
   `0.2498 µm`.
4. Press `D` and `A` as needed so you can first review H&E alone.

## Suggested review order in the GUI

The original H&E can be examined first, then overlays can be added without
changing the slide or the original CellViT++ files.

1. **H&E alone.** Press `D` until detections are hidden. Press `A` until
   annotations are hidden. Pan and zoom through muscle, vessels, edges and
   folds with no overlay.
2. **Detection centroids.** Run `import_cellvit_centroids.groovy` with
   `cellvit_nuclei_centroids.geojson`. Set the display mode to centroids.
   Press `D` to toggle the centroid layer.
3. **Nuclear contours and classifications.** Run
   `import_cellvit_detections.groovy` with `cellvit_nuclei_polygons.geojson`.
   Leave fill off so chromatin remains visible. Class colors show the
   predicted labels.
4. **One class at a time.** Run `set_class_visibility.groovy` with
   `Connective`, then `Inflammatory`, then `Neoplastic`, then `ALL`.
5. **Return to H&E.** Press `D` to hide detections again.

Import polygons **or** centroids. Importing both at once duplicates every
nucleus.

## Import contours and classifications

1. Open `Automate -> Script editor`.
2. Open `research/qupath/import_cellvit_detections.groovy`.
3. Run the script with:
   - `research/outputs/phase5a_jp2k33003/qupath/cellvit_nuclei_polygons.geojson`
   - optionally `research/outputs/phase5a_jp2k33003/qupath/rois.geojson`
4. Alternatively use `File -> Import objects from file` and choose the
   converted polygon GeoJSON.

The polygon detections carry class names and `type_prob`.

## Import centroids only

1. Run `research/qupath/import_cellvit_centroids.groovy` with
   `cellvit_nuclei_centroids.geojson`.
2. This replaces existing detections. Re-import the polygon file afterwards
   if you want contours again.

## Toggle overlays, colors, opacity and classes

- `D`: show or hide detections.
- `A`: show or hide annotations, including ROI rectangles.
- `F`: fill detections. Leave fill off to keep nuclear chromatin visible.
- Detection display modes include boundaries, centroids, and nuclei.
  Boundaries show contours. Centroids show detection points. Use
  `View -> Cell display` or the detection-display toolbar control to switch.
- Overlay opacity is the toolbar opacity slider. Lower opacity keeps the
  H&E visible under the outlines.
- Outline thickness follows the current QuPath detection-display settings.
  Thin outlines are preferred so nuclear morphology remains readable.
- To inspect one class, run
  `research/qupath/set_class_visibility.groovy` with `Connective`,
  `Inflammatory`, `Neoplastic`, or `ALL`. In the GUI, the Annotations or
  hierarchy class list can also hide a class.
- Class colors can be changed in the QuPath class list by selecting a class
  and editing its color. The imported files already use the preferred
  Phase 5A colors: Connective green, Inflammatory blue, Neoplastic red.
- Click a nucleus to read classification, centroid and `type_prob`.
  Converted polygons store those measurements. Converted centroids store
  classification and coordinates.

## Navigate to review regions

- Double-click an ROI annotation from `rois.geojson` or
  `histology_rois.geojson`.
- Or enter coordinates from
  `research/outputs/phase5a_jp2k33003/roi_summary.csv` or
  `research/outputs/phase5a_jp2k33003/roi_panels_4/histology_roi_summary.csv`.
- The approximate QuPath cursor neighborhood used in this phase is
  `x = 5260 µm`, `y = 2605 µm`, which converts to about
  `(21057, 10428)` full-resolution pixels at 0.2498 µm/px. These are
  cursor coordinates, not necessarily the screenshot center.

Command-line import test:

```bash
/opt/QuPath/bin/QuPath script \
  --image test_database/x40_svs/JP2K-33003-2.svs \
  --args research/outputs/phase5a_jp2k33003/qupath/cellvit_nuclei_polygons.geojson \
  --args research/outputs/phase5a_jp2k33003/qupath/rois.geojson \
  research/qupath/import_cellvit_detections.groovy
```

The command-line runner does not save a project unless `--save` is used
with a project.

## Coordinate system

Converted coordinates are full-resolution pixels with origin at the
top-left of the SVS image. This matches CellViT++ JSON centroids and
contours and QuPath's default image coordinate system. QuPath cursor
readouts in micrometers convert to pixels by dividing by 0.2498.
