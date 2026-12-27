# QuPath workflow for CellViT++ example-slide predictions

Installed QuPath used for this phase: `/opt/QuPath` (QuPath v0.7.0).

## Why conversion is required

CellViT++ writes one GeoJSON Feature per predicted class. Detection files use
`MultiPoint` and segmentation files use `MultiPolygon`. QuPath 0.7.0 imported
the original detection file as three grouped objects. The original
segmentation `MultiPolygon` file failed to import in this QuPath build
because of geometry precision/validity errors. Converted files are therefore
required for interactive review of individual nuclei.

Use the converted files instead:

- `research/outputs/phase5a_jp2k33003/qupath/cellvit_nuclei_polygons.geojson`
- `research/outputs/phase5a_jp2k33003/qupath/rois.geojson`

Import the polygon file as the nuclear objects. Do not also import
`cellvit_nuclei_centroids.geojson` unless you intentionally want a second
copy of every nucleus. Centroids can be inspected from each polygon
detection.

## Color mapping

Preferred display colors used by the converted files:

| Class | Converted / figure color | Original CellViT++ GeoJSON |
|---|---|---|
| Neoplastic | red | red `[255, 0, 0]` |
| Inflammatory | blue | green `[34, 221, 77]` |
| Connective | green | blue `[35, 92, 236]` |
| Epithelial | orange | orange `[255, 159, 68]` |
| Dead | gray | yellow `[254, 255, 0]` |

## Open the slide and import predictions

1. Start QuPath: `/opt/QuPath/bin/QuPath`
2. Open `test_database/x40_svs/JP2K-33003-2.svs`.
3. Confirm the image is brightfield and that the pixel size is about
   `0.2498 µm`.
4. Open `Automate -> Script editor`.
5. Open `research/qupath/import_cellvit_detections.groovy`.
6. Run the script with arguments pointing to the converted polygon GeoJSON
   and, optionally, `rois.geojson`.
7. Alternatively use `File -> Import objects from file` and choose the
   converted polygon GeoJSON.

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

## Display controls

- Press `D` to show or hide detections.
- Press `A` to show or hide annotations, including ROI rectangles.
- Press `F` to fill detections, or leave them as outlines.
- Use the brightness/contrast or opacity controls if the overlay is too
  strong.
- In the Annotations or Hierarchy view, select a class name to inspect or
  hide that predicted class.
- Double-click an ROI annotation, or use the ROI centroid coordinates from
  `roi_summary.csv`, to navigate to a region.
- Click an individual nucleus to read its classification and measurements.

## Coordinate system

Converted coordinates are full-resolution pixels with origin at the
top-left of the SVS image. This matches CellViT++ JSON centroids and
contours and QuPath's default image coordinate system.
