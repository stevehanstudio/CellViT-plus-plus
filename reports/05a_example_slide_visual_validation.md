# Phase 5A: Example-slide visual and quantitative validation

This report documents visual and quantitative validation of CellViT++
predictions on the public example slide `JP2K-33003-2.svs`. The work uses
the existing validated inference results. Inference was not rerun.

Predictions are computational labels. They are not a diagnosis. Nuclei from
one slide are not independent biological replicates. Detection quality,
segmentation quality, and classification validity are treated separately
throughout.

Generated figures and derived tables live in
`research/outputs/phase5a_jp2k33003/`. That directory is gitignored.

## 1. Repository, environment and existing inference

| Item | Value |
| --- | --- |
| Repository | `~/Projects/Bioinformatics/CellViT-plus-plus` |
| Branch | `gb10-research` |
| Environment | existing `cellvit` |
| Slide | `test_database/x40_svs/JP2K-33003-2.svs` |
| Prediction directory | `test-results/x_40/gb10-research-validation/` |
| Checkpoint | `checkpoints/CellViT-SAM-H-x40-AMP.pth` |

Published upstream pull requests and the `main`, `arm64-support`, and
`fix-ray-scheduling` branches were left unchanged.

Required prediction files were present:

| File | Role |
| --- | --- |
| `JP2K-33003-2_cell_detection.json` | Detection centroids and classes |
| `JP2K-33003-2_cells.json` | Segmentation contours, `type_prob`, `cell_status` |
| `JP2K-33003-2_cell_detection.geojson` | Grouped MultiPoint GeoJSON |
| `JP2K-33003-2_cells.geojson` | Grouped MultiPolygon GeoJSON |
| `JP2K-33003-2_cells.pt` | Graph with 1,280-dimensional embeddings |

Confirmed baseline:

| Quantity | Value |
| --- | --- |
| Total nuclei | 37,933 |
| Connective | 34,333 (90.51%) |
| Inflammatory | 3,563 (9.39%) |
| Neoplastic | 37 (0.10%) |
| Epithelial | 0 |
| Dead | 0 |
| Embedding shape | 37,933 × 1,280 |

Coordinate alignment checks:

- Detection and segmentation centroids match exactly (maximum absolute
  difference 0).
- Graph `positions` match segmentation centroids exactly.
- Every graph embedding row is finite and non-zero.
- All centroids lie inside the 32,671 × 47,076 slide.
- Inference metadata records `base_mpp` 0.2498, matching OpenSlide
  `openslide.mpp-x` / `mpp-y`.

The approximate QuPath cursor coordinates `x = 5260 µm`, `y = 2605 µm`
convert to `(21056.85, 10428.34)` full-resolution pixels and lie inside the
slide. Those values are cursor coordinates, not necessarily the screenshot
center. HROI-11 is a 250 µm window containing that point.

## 2. Slide provenance

### 2.1 Verified embedded metadata

These values were read from the SVS file with OpenSlide.

| Field | Value | Source |
| --- | --- | --- |
| Vendor backend | Aperio | `openslide.vendor` |
| Full-resolution size | 32,671 × 47,076 px | OpenSlide dimensions |
| Pyramid levels | 3; downsamples 1, 4.000, 16.004 | OpenSlide |
| Objective power | 40× | `openslide.objective-power` / `aperio.AppMag` |
| Microns per pixel | 0.2498 µm | `openslide.mpp-x` and `openslide.mpp-y` |
| Compression / format | Aperio SVS; JPEG 2000 | Aperio `ImageDescription` |
| Scanner identifier | ScanScope ID `SS1283` | `aperio.ScanScope ID` |
| ICC profile name | `ScanScope v1` | `aperio.ICC Profile` |
| Scan date / time | 07/16/09, 21:59:00 | `aperio.Date`, `aperio.Time` |
| Title string | `univ missouri 07.15.09` | `aperio.Title` |
| Filename / ImageID | 6811 | `aperio.Filename`, `aperio.ImageID` |
| Associated images | label, macro, thumbnail | OpenSlide |
| Slide SHA-256 | `1a13cef86b55b51127cebd94a1f6069f7de494c98e3e708640d1ce7181d9e3fd` | Local hash |

### 2.2 Catalog information and missing fields

Public OpenSlide catalogs describe this file as heart tissue. histolab
labels the same OpenSlide heart slide as H&E. Those statements are catalog
evidence. They are not present as an organ or stain tag inside the SVS
properties.

Not found in embedded metadata or the catalog pages consulted:

- Species
- Disease or diagnosis
- Normal versus pathological tissue
- Patient or animal identifiers beyond the label text
- An explicit stain statement inside the SVS file itself

A diagnosis must not be inferred from CellViT++ class counts.

The macro image shows two tissue pieces. The overview is dominated by pink
tissue with scattered dark nuclei and elongated clefts.

## 3. Methods

### 3.1 What CellViT++ is detecting

CellViT++ segments nuclei and assigns each nucleus a PanNuke class:
Neoplastic, Inflammatory, Connective, Dead, or Epithelial
([Hörst et al., 2024](https://doi.org/10.1016/j.media.2024.103143);
[Hörst et al., 2025](https://arxiv.org/abs/2501.05269);
[Gamper et al., PanNuke](https://arxiv.org/abs/2003.10778)).

The model looks at nuclear appearance and local context. It does not output
a tissue diagnosis or a certainty that a predicted neoplastic cell is
malignant.

### 3.2 Meaning of `type_prob`

In `cellvit/inference/postprocessing_cupy.py`, `_get_instance_type` assigns
the instance type by majority vote of the type-map pixels inside the
instance mask. `type_prob` is the fraction of those mask pixels that carry
the winning class. It is a within-mask vote fraction, not a calibrated
diagnostic probability.

| Class | n | min | median | max | n < 0.5 | n < 0.7 |
| --- | --- | --- | --- | --- | --- | --- |
| All | 37,933 | 0.009 | 0.992 | 1.000 | 269 | 698 |
| Connective | 34,333 | 0.009 | 0.992 | 1.000 | 187 | 438 |
| Inflammatory | 3,563 | 0.015 | 0.983 | 1.000 | 81 | 256 |
| Neoplastic | 37 | 0.232 | 0.935 | 1.000 | 1 | 4 |

### 3.3 Color scheme

| Class | Preferred color |
| --- | --- |
| Connective | green `[40, 160, 70]` |
| Inflammatory | blue `[40, 90, 210]` |
| Neoplastic | red `[220, 40, 40]` |
| Epithelial | orange `[240, 140, 40]` |
| Dead | gray `[120, 120, 120]` |

Original CellViT++ GeoJSON colors were preserved only as a documented
mapping. Converted files and figures use the preferred scheme.

### 3.4 Image reading, tissue mask and density

Full-resolution WSI pixels were never loaded as one array. Overview figures
used OpenSlide pyramid level 2. ROI, gallery, morphology, and QC crops used
OpenSlide `read_region` at level 0.

A tissue mask was built at level 2 by grayscale Otsu thresholding. Density
used 250 µm bins. Measured tissue area on the level-2 mask: 27.305 mm².
Mean total density among counted on-mask nuclei: 1,300 nuclei/mm² tissue.

### 3.5 Morphology and orientation

For each valid nuclear contour:

- Area in µm² = polygon area in px² × MPP²
- Perimeter in µm = polygon length in px × MPP
- Equivalent diameter = √(4 × area / π)
- Circularity = 4πA / P²
- Eccentricity, orientation, and major/minor axes from contour second
  moments; axes are scaled so the equivalent ellipse has the same area as
  the polygon
- Solidity = area / convex-hull area
- Aspect ratio = long side / short side of the axis-aligned bounding box

Orientation is axial with 180-degree periodicity. Local fiber orientation
was estimated from the structure tensor of the H&E grayscale crop. The
fiber axis was taken as perpendicular to the dominant gradient. Alignment
used the smallest axial difference and doubled-angle mean statistics.

Shape groups used for classification-pattern review:

- Elongated: eccentricity ≥ 0.85
- Rounded: eccentricity ≤ 0.55
- Intermediate: otherwise

Invalid polygons were excluded from primary morphology calculations.
Original contours were preserved. Repair attempts used
`shapely.geometry.Polygon.buffer(0)` and were stored separately.

### 3.6 Reproducibility

- Environment: existing `cellvit`
- Random seed: `20261226`
- Config: `research/configs/phase5a_jp2k33003.yaml`
- Initial workflow: `python research/scripts/run_phase5a.py`
- Extended workflow: `python research/scripts/run_phase5a_complete.py`
- Tests: `python -m unittest research.tests.test_phase5a`

The extended workflow validates existing predictions and writes only the
new review products. It does not rerun inference and does not regenerate
the earlier Phase 5A overview figures.

## 4. Classification limitations

### 4.1 Checkpoint configuration

The checkpoint used for this slide records:

| Field | Value |
| --- | --- |
| Architecture | `CellViTSAM` |
| Backbone | `SAM-H` |
| Epoch | 129 |
| Dataset | PanNuke |
| Nuclei classes | 6, including background |
| Tissue classes | 19 |
| Mixed precision | true |

Nuclei type map:

| Index | Class |
| --- | --- |
| 0 | Background |
| 1 | Neoplastic |
| 2 | Inflammatory |
| 3 | Connective |
| 4 | Dead |
| 5 | Epithelial |

The 19 PanNuke tissue classes are Adrenal_gland, Bile-duct, Bladder,
Breast, Cervix, Colon, Esophagus, HeadNeck, Kidney, Liver, Lung, Ovarian,
Pancreatic, Prostate, Skin, Stomach, Testis, Thyroid, and Uterus. Heart is
not among them.

### 4.2 PanNuke labels versus cardiac cell populations

PanNuke class names are broad training labels, not a cardiac cell atlas.

| Biological population often discussed in heart H&E | Dedicated CellViT++ / PanNuke nuclear label? |
| --- | --- |
| Cardiomyocytes | No |
| Endothelial cells | No |
| Fibroblasts | No |
| Smooth-muscle cells | No |
| Pericytes | No |
| Leukocytes | Only through the broad Inflammatory class |
| Epithelial / mesothelial cells | Only through Epithelial or Neoplastic, which are not cardiac-specific |

A predicted **connective** nucleus is a nucleus that the model placed in
the PanNuke connective class. It is not a confirmed fibroblast.
A predicted **inflammatory** nucleus is a model call, not a leukocyte
lineage assignment.
A predicted **neoplastic** nucleus is a model call, not proof of
malignancy.

### 4.3 Why about 90.5% of detections are classified as connective

The available evidence supports this statement: the model assigned 34,333
of 37,933 nuclei to Connective. It does not prove that 90.51% of nuclei
are fibroblasts.

Plausible contributing factors, kept separate from proof:

- The sections are matrix-rich and contain many elongated nuclei lying
  along pink fibers. Predicted connective nuclei have median eccentricity
  0.850 and median major/minor axes 6.35 / 3.26 µm.
- If the catalog heart-tissue description is accepted, cardiac-muscle and
  interstitial nuclei would be expected to dominate a nuclear count. The
  model has no cardiomyocyte label, so those nuclei must be placed in one
  of the five PanNuke classes.
- Endothelial and other vessel-associated nuclei also lack dedicated
  labels.
- The model was trained on PanNuke, which does not include heart as a
  tissue class.
- Zero epithelial calls are compatible with absent glandular epithelium,
  but they are not proof that no epithelial or mesothelial nuclei exist.

Detection of a nucleus and classification of that nucleus are different
questions. On this slide, many contours follow visible nuclear profiles.
The class names remain limited by the training ontology.

## 5. QuPath visualization

### 5.1 Installation

- Path: `/opt/QuPath`
- Version: QuPath v0.7.0
- Launch: `/opt/QuPath/bin/QuPath`

### 5.2 Original GeoJSON structure

CellViT++ does **not** export one object per nucleus.

| File | Features | Geometry | `objectType` | Parts |
| --- | --- | --- | --- | --- |
| Detection GeoJSON | 3 | `MultiPoint` | `annotation` | 37 / 3,563 / 34,333 |
| Segmentation GeoJSON | 3 | `MultiPolygon` | `annotation` | 37 / 3,563 / 34,333 |

Each feature is one predicted class. Coordinates are full-resolution pixels
with origin at the top-left of the SVS image. This grouped structure is not
suitable for reviewing individual nuclei in QuPath.

### 5.3 Conversion and compatibility

The original prediction files were not modified. A separate conversion
wrote individual detection objects:

- `research/outputs/phase5a_jp2k33003/qupath/cellvit_nuclei_polygons.geojson`
- `research/outputs/phase5a_jp2k33003/qupath/cellvit_nuclei_centroids.geojson`
- `research/outputs/phase5a_jp2k33003/qupath/rois.geojson`
- `research/outputs/phase5a_jp2k33003/qupath/histology_rois.geojson`

Converted polygons: 37,933 features, `objectType: detection`, with class
name, color, `type_prob`, `centroid_x`, and `centroid_y`. Class counts
match the baseline. Converted centroids preserve classification and
coordinates.

Previously tested in QuPath 0.7.0:

| Test | Result |
| --- | --- |
| Original detection GeoJSON | Imported as 3 grouped annotation point sets |
| Original segmentation GeoJSON | Failed: JTS `PrecisionReducer` error |
| Converted polygon GeoJSON | Imported as 37,933 detections |
| Converted centroid points | Import; area 0, as expected |
| Calibration after import | MPP 0.2498; image 32,671 × 47,076 |

### 5.4 Step-by-step QuPath instructions

These steps assume the original H&E slide is already open.

1. Confirm brightfield H&E and pixel size about 0.2498 µm.
2. **H&E alone.** Press `D` until detections are hidden and `A` until
   annotations are hidden. Review tissue without overlays.
3. **Detection centroids.** `Automate -> Script editor`, open
   `research/qupath/import_cellvit_centroids.groovy`, and run it with
   `cellvit_nuclei_centroids.geojson`. Set the display mode to centroids.
4. **Nuclear contours and classifications.** Run
   `research/qupath/import_cellvit_detections.groovy` with
   `cellvit_nuclei_polygons.geojson`. Optionally pass
   `histology_rois.geojson` as the second argument. Leave fill off.
5. **One class at a time.** Run
   `research/qupath/set_class_visibility.groovy` with `Connective`,
   `Inflammatory`, `Neoplastic`, then `ALL`.
6. Toggle overlays:
   - `D` shows or hides detections
   - `A` shows or hides annotations
   - `F` fills detections; leave fill off
   - Switch display mode among boundaries, centroids, and nuclei
   - Use the overlay opacity slider to keep H&E visible under outlines
   - Change a class color from the QuPath class list if needed
7. Navigate by double-clicking an HROI annotation, or by entering
   coordinates from
   `research/outputs/phase5a_jp2k33003/roi_panels_4/histology_roi_summary.csv`.
8. Click a nucleus to inspect classification, centroid, and `type_prob`.

Import polygons or centroids, not both, unless a duplicate overlay is
intentional.

Command-line import used previously for validation:

```bash
/opt/QuPath/bin/QuPath script \
  --image test_database/x40_svs/JP2K-33003-2.svs \
  --args research/outputs/phase5a_jp2k33003/qupath/cellvit_nuclei_polygons.geojson \
  --args research/outputs/phase5a_jp2k33003/qupath/rois.geojson \
  research/qupath/import_cellvit_detections.groovy
```

Full instructions: `research/qupath/README.md`.

## 6. Whole-slide overview

All overview figures use origin at the top-left, y increasing downward.

| Figure | Path |
| --- | --- |
| A. Original H&E | `research/outputs/phase5a_jp2k33003/figures/whole_slide/A_he_thumbnail.png` |
| B. All nuclei by class | `research/outputs/phase5a_jp2k33003/figures/whole_slide/B_all_nuclei.png` |
| C. Connective map | `research/outputs/phase5a_jp2k33003/figures/whole_slide/C_connective_map.png` |
| C. Inflammatory map | `research/outputs/phase5a_jp2k33003/figures/whole_slide/C_inflammatory_map.png` |
| C. Neoplastic map | `research/outputs/phase5a_jp2k33003/figures/whole_slide/C_neoplastic_map.png` |
| D. Total density | `research/outputs/phase5a_jp2k33003/figures/whole_slide/D_total_density.png` |
| E. Inflammatory density | `research/outputs/phase5a_jp2k33003/figures/whole_slide/E_inflammatory_density.png` |
| F. 37 neoplastic predictions | `research/outputs/phase5a_jp2k33003/figures/whole_slide/F_neoplastic_map.png` |
| Numbered neoplastic map | `research/outputs/phase5a_jp2k33003/figures/neoplastic/neoplastic_numbered_map.png` |

Measured overview observations:

- The slide contains two tissue pieces.
- Predicted connective nuclei are distributed throughout both pieces.
- Predicted inflammatory nuclei are widespread, with denser pockets.
- The 37 neoplastic predictions are spatially clustered. Thirty-two of
  them occupy one compact focus.

## 7. Representative histology-candidate ROI galleries

Thirteen 250 µm ROIs were selected. Each figure has four aligned panels:

A. Original H&E  
B. Detection centroids  
C. Segmentation outlines  
D. Classification-colored outlines  

Outlines are thin. Each panel includes a 50 µm scale bar, ROI origin in
pixels and micrometers, class counts, and a legend.

CSV: `research/outputs/phase5a_jp2k33003/roi_panels_4/histology_roi_summary.csv`  
Figures: `research/outputs/phase5a_jp2k33003/figures/roi_panels_4/HROI-XX_four_panel.png`

These identities are computational candidates unless a later histological
review confirms them. Tissue names below describe visual appearance only.

| ROI | Selection | Origin px | n | C / I / N | Visual review of the candidate |
| --- | --- | --- | --- | --- | --- |
| HROI-01 | longitudinal fiber candidate | 17017, 10010 | 61 | 58 / 3 / 0 | Parallel fibers and elongated nuclei are plausible |
| HROI-02 | differently oriented fiber candidate | 17017, 29029 | 68 | 64 / 4 / 0 | Fiber direction differs from HROI-01; orientation coherence is lower |
| HROI-03 | elongated-nuclei candidate | 15015, 39039 | 54 | 54 / 0 / 0 | Elongated nuclei along pink fibers are plausible |
| HROI-04 | rounded-nuclei candidate | 12012, 33033 | 89 | 75 / 14 / 0 | Mixed; some rounder nuclei plus elongated nuclei and a vessel-like space |
| HROI-05 | vessel/capillary candidate | 2002, 37037 | 95 | 82 / 13 / 0 | Pale loosely textured tissue; a vessel is not confirmed |
| HROI-06 | adipose-like pale-region candidate | 3003, 35035 | 70 | 58 / 12 / 0 | Pale tissue and scattered red cells; adipose is not confirmed |
| HROI-07 | high nuclear density | 10010, 38038 | 176 | 156 / 20 / 0 | High density; also contains vessel-like spaces and red cells |
| HROI-08 | low nuclear density tissue | 27027, 9009 | 40 | 35 / 5 / 0 | Lower density, but the window also includes a tissue edge |
| HROI-09 | tissue edge | 18018, 25025 | 30 | 29 / 1 / 0 | Clear tissue-glass boundary |
| HROI-10 | fold or staining-artifact candidate | 18018, 8008 | 65 | 57 / 8 / 0 | Overlapping darker tissue consistent with a fold or compression artifact |
| HROI-11 | QuPath cursor neighborhood | 20556, 9928 | 70 | 60 / 10 / 0 | Muscle-like field with small vessel-like spaces; user coordinates lie inside this window |
| HROI-12 | representative random tissue | 25025, 12012 | 80 | 74 / 6 / 0 | Ordinary matrix-rich field |
| HROI-13 | neoplastic cluster / vessel-like candidate | 15068, 15584 | 103 | 65 / 6 / 32 | Compact red-cell-rich foci containing most neoplastic predictions |

HROI-05 and HROI-06 show that simple color features can select pale tissue
without confirming a vessel or adipose identity. The stronger vessel-like
examples on this slide are HROI-07 and HROI-13.

Earlier 1 mm context ROIs from the first Phase 5A pass remain available in
`research/outputs/phase5a_jp2k33003/figures/rois/`.

## 8. All 37 neoplastic predictions

This review does not assume that neoplastic classifications indicate
cancer, and it does not assume that they are false positives.

| Product | Path |
| --- | --- |
| Numbered table | `research/outputs/phase5a_jp2k33003/neoplastic/neoplastic_predictions.csv` |
| Summary | `research/outputs/phase5a_jp2k33003/neoplastic/neoplastic_summary.json` |
| Close-up contact sheet | `research/outputs/phase5a_jp2k33003/figures/neoplastic/neoplastic_closeup_contact_sheet.png` |
| Wider-context contact sheet | `research/outputs/phase5a_jp2k33003/figures/neoplastic/neoplastic_context_contact_sheet.png` |
| Cluster zoom | `research/outputs/phase5a_jp2k33003/figures/neoplastic/neoplastic_cluster_zoom.png` |
| Whole-slide numbered map | `research/outputs/phase5a_jp2k33003/figures/neoplastic/neoplastic_numbered_map.png` |

Each contact-sheet tile reports the detection identifier, pixel and
micrometer coordinates, `type_prob`, area, equivalent diameter,
eccentricity, and solidity. All 37 contours were valid.

### 8.1 Spatial distribution

| Observation | Value |
| --- | --- |
| Predictions | 37 |
| Median `type_prob` | 0.935 |
| Minimum `type_prob` | 0.232 (N36) |
| x range | 15,315–24,685 px |
| y range | 8,726–32,192 px |
| Nuclei with ≥5 neighbors within 100 µm | 32 |
| Maximum neighbors within 100 µm | 32 |
| Median distance to background | 184 µm |
| Within 50 µm of background | 1 (N03, 28.8 µm) |
| Off tissue mask | 0 |
| Local dark fraction > 0.2 | 0 |

The numbered map shows one dense red cluster and five spatially separate
predictions: N01, N02, N03, N36, and N37.

The cluster occupies roughly `x = 3825–3909 µm`, `y = 3996–4045 µm`.
HROI-13 contains 32 of the 37 neoplastic predictions.

### 8.2 Visual observations

Close-up and context sheets show two morphological settings:

- **N01–N03.** Larger, more isolated nuclei in the upper tissue piece.
  Areas are 36.8, 53.9, and 49.8 µm². These are among the largest
  neoplastic predictions. They are not inside the main cluster.
- **N04–N35.** Most of these nuclei sit in compact foci that also contain
  many red blood cells and a vessel-like outline. Several contours follow
  elongated or crowded profiles. The cluster zoom shows two neighboring
  red-cell-rich spaces rather than a large epithelial nest.
- **N36–N37.** Isolated nuclei outside the main cluster. N36 has the
  lowest `type_prob` (0.232) and sits in a more fibrous field.

These predictions are concentrated in a vessel-like, red-cell-rich region,
with a few additional isolated nuclei. They are not concentrated at tissue
edges, and the local dark-fraction screen did not flag them as sitting in
obviously dark fold pixels. That spatial pattern is a review finding. It
does not decide whether the classifications are correct.

Median neoplastic measurements: area 14.60 µm², equivalent diameter
4.31 µm, eccentricity 0.802, solidity 0.932. The neoplastic group is
closer in size to the connective group than to the inflammatory group, and
the IQR is wide.

## 9. Nuclear morphology

Invalid contours excluded: 147. Valid nuclei: 34,192 connective, 3,557
inflammatory, and 37 neoplastic.

| Product | Path |
| --- | --- |
| Extended table | `research/outputs/phase5a_jp2k33003/morphology/nuclear_morphology_extended.csv` |
| Extended summary | `research/outputs/phase5a_jp2k33003/morphology/morphology_extended_summary.json` |
| Shape-group plot | `research/outputs/phase5a_jp2k33003/figures/morphology_extended/shape_group_class_composition.png` |
| Metric plots | `research/outputs/phase5a_jp2k33003/figures/morphology_extended/` |

No p-values are reported. The thousands of nuclei share tissue, stain,
scanner, and model.

### 9.1 Per-class medians and IQRs

| Metric | Connective | Inflammatory | Neoplastic |
| --- | --- | --- | --- |
| Area (µm²) | 16.44 (11.70) | 10.30 (6.46) | 14.60 (11.26) |
| Perimeter (µm) | 17.76 (6.88) | 12.56 (4.00) | 16.83 (8.06) |
| Equivalent diameter (µm) | 4.58 (1.61) | 3.62 (1.15) | 4.31 (1.70) |
| Major axis (µm) | 6.35 (2.67) | 4.25 (1.33) | 5.94 (3.41) |
| Minor axis (µm) | 3.26 (1.42) | 3.07 (1.10) | 3.01 (1.21) |
| Aspect ratio | 1.41 (0.57) | 1.20 (0.28) | 1.42 (0.49) |
| Eccentricity | 0.850 (0.146) | 0.674 (0.195) | 0.802 (0.214) |
| Solidity | 0.946 (0.037) | 0.965 (0.018) | 0.932 (0.037) |
| Circularity | 0.677 (0.183) | 0.830 (0.068) | 0.669 (0.153) |

Predicted inflammatory nuclei are smaller, rounder, and more circular.
Predicted connective nuclei are larger and more elongated. Predicted
neoplastic nuclei are intermediate in size and more variable.

### 9.2 Elongated versus rounded classification patterns

| Shape group | n | Connective | Inflammatory | Neoplastic |
| --- | --- | --- | --- | --- |
| Elongated | 17,213 | 17,034 (99.0%) | 166 (1.0%) | 13 |
| Intermediate | 18,245 | 15,640 (85.7%) | 2,584 (14.2%) | 21 |
| Rounded | 2,328 | 1,518 (65.2%) | 807 (34.7%) | 3 |

Elongated nuclei are almost always classified as connective. Rounded
nuclei are still mostly connective, but the inflammatory fraction is much
higher than in the elongated group. Shape is associated with the predicted
class on this slide. Shape does not identify cell type.

### 9.3 Orientation in representative muscle-candidate regions

| Product | Path |
| --- | --- |
| Summary | `research/outputs/phase5a_jp2k33003/orientation/orientation_summary.json` |
| Histogram | `research/outputs/phase5a_jp2k33003/figures/orientation/orientation_delta_histogram.png` |
| HROI-01 overlay | `research/outputs/phase5a_jp2k33003/figures/orientation/HROI-01_orientation.png` |
| HROI-02 overlay | `research/outputs/phase5a_jp2k33003/figures/orientation/HROI-02_orientation.png` |
| HROI-03 overlay | `research/outputs/phase5a_jp2k33003/figures/orientation/HROI-03_orientation.png` |
| HROI-11 overlay | `research/outputs/phase5a_jp2k33003/figures/orientation/HROI-11_orientation.png` |

Across 253 nuclei in four ROIs:

- Median axial difference between nuclear major axis and local
  structure-tensor axis: 40.6°
- Mean axial difference: 41.5°
- Fraction with difference ≤ 20°: 27.3%

| ROI | Nuclear mean | Nuclear resultant | Fiber mean | Fiber resultant | Median axial difference |
| --- | --- | --- | --- | --- | --- |
| HROI-01 | 141.5° | 0.833 | 128.3° | 0.626 | 22.2° |
| HROI-02 | 178.5° | 0.551 | 95.8° | 0.422 | 52.9° |
| HROI-03 | 159.9° | 0.652 | 109.7° | 0.494 | 46.4° |
| HROI-11 | 153.7° | 0.595 | 116.5° | 0.632 | 35.9° |

HROI-01 shows the strongest nuclear orientation coherence and the closest
median alignment. The histogram across the four ROIs is broad. Structure
tensor orientation estimates local image texture, not a confirmed
muscle-fiber identity. Alignment must not be used to infer cell identity.

## 10. Segmentation quality control

| Product | Path |
| --- | --- |
| Extended summary | `research/outputs/phase5a_jp2k33003/qc_extended/qc_extended_summary.json` |
| Per-nucleus flags | `research/outputs/phase5a_jp2k33003/qc_extended/qc_flags.csv` |
| Valid gallery | `research/outputs/phase5a_jp2k33003/figures/qc_extended/valid_contour_gallery.png` |
| Invalid gallery | `research/outputs/phase5a_jp2k33003/figures/qc_extended/invalid_contour_gallery.png` |
| Other flag galleries | `research/outputs/phase5a_jp2k33003/figures/qc_extended/` |
| Repair attempts | `research/outputs/phase5a_jp2k33003/morphology/invalid_contour_repair_attempts.json` |

Automatic flags are candidate screens. They are not confirmed segmentation
errors unless visually reviewed. Original contours were preserved.

### 10.1 The 147 invalid contours

All 147 invalid contours failed because of self-intersection. By class:
Connective 141, Inflammatory 6, Neoplastic 0.

The invalid gallery shows that some flagged contours still follow a
visible nuclear profile, while others are kinked or locally distorted.
Computational invalidity is therefore not the same as a confirmed
segmentation failure.

Repair with `Polygon.buffer(0)` made all 147 geometries valid. In this
run the repaired polygon area matched the original shoelace area, so the
repair mainly restored validity rather than changing measured size.
Repaired geometries were stored separately and were not used for the
primary morphology table.

### 10.2 Quantified candidate flags

| Flag | Rule | n | By class |
| --- | --- | --- | --- |
| Invalid / self-intersecting | Shapely invalid | 147 | C 141; I 6 |
| Extremely small | area < 1st percentile of valid nuclei | 363 | C 241; I 121; N 1 |
| Extremely large | area > Q3 + 3×IQR | 303 | C 303 |
| Unusual aspect ratio | aspect ≥ 99th percentile | 378 | C 377; N 1 |
| Candidate merged | circularity < 0.45 and area > median | 1,173 | C 1,172; N 1 |
| Candidate fragmented | area < 2nd percentile | 737 | C 524; I 212; N 1 |
| Artifact-prone edge or dark | distance to background < 25 µm or local dark pixel | 7,295 | C 6,456; I 839 |
| Patch margin or border | `cell_status` ≠ 0 | 6,715 | C 6,068; I 641; N 6 |

The earlier Phase 5A unusually-small cutoff using Q1 − 3×IQR flagged zero
nuclei. The extended screen uses a percentile rule and therefore flags a
small-size tail. Small size is not proof of fragmentation. Several
extremely small examples sit near red cells or tissue edges.

The candidate-merged gallery includes elongated nuclei whose contours
follow a single visible profile, as well as more irregular outlines.
Elongation is expected on this slide, so low circularity is a weak merge
screen.

The candidate-fragmented gallery includes tiny contours on small nuclear
profiles and some edge objects. Visual review is required before calling
any of them split nuclei.

`cell_status` is a CellViT++ patch-margin flag. It is not automatically a
visible tissue artifact.

Detection, segmentation, and classification remain separate: a nucleus can
be detected, segmented with a valid contour, and still receive a class
label that is not biologically specific for cardiac tissue.

## 11. Earlier Phase 5A galleries and morphology

The first-pass products remain available and were not overwritten:

- Class galleries: `research/outputs/phase5a_jp2k33003/figures/galleries/`
- Original morphology table: `research/outputs/phase5a_jp2k33003/morphology/nuclear_morphology.csv`
- Original QC figures: `research/outputs/phase5a_jp2k33003/figures/qc/`
- Original 14 ROIs: `research/outputs/phase5a_jp2k33003/roi_summary.csv`

Those products remain useful for class-level visual review. The extended
review adds histology-candidate four-panel ROIs, the full neoplastic
contact sheets, axis and orientation measurements, and the expanded QC
screens.

## 12. Tests

```bash
python -m unittest research.tests.test_phase5a -v
```

Result: 9 tests, all passed.

| Test | Purpose |
| --- | --- |
| `test_um_px_roundtrip` | Physical-unit conversion |
| `test_qupath_cursor_conversion` | QuPath µm to full-resolution pixels |
| `test_circle_metrics` | Area, circularity, eccentricity |
| `test_ellipse_orientation_and_axes` | Axes and axial orientation |
| `test_axial_periodicity` | 180-degree orientation statistics |
| `test_invalid_bowtie` | Invalid contour detection |
| `test_counts_and_alignment` | Baseline counts and detection/segmentation alignment |
| `test_object_to_embedding_correspondence` | Graph positions versus segmentation centroids |
| `test_centroids_inside_slide` | Coordinate bounds |

## 13. Preparation for Phase 5B

This section is a read-only assessment of the existing
bladder-he-mini-thesis project. No bladder research tissue was processed
during Phase 5A. The mini-thesis repository was not modified.

The H&E images in that project are confidential unpublished research
images. They must not be shared, redistributed, or uploaded.

### 13.1 Six previously analyzed matched fields

The Cellpose-SAM resolution and diameter comparison used six 1024 × 1024
native 40× fields, each 269.324288 µm wide, at 0.263012 µm/px.

| Field | Crop ID | Parent ROI | ROI-relative origin px | Level-0 origin px | Descriptive note from the mini-thesis |
| --- | --- | --- | --- | --- | --- |
| F1 | `r1_dense_lymph` | ROI_1 | 1024, 3072 | 77380, 76024 | Dense lymphocyte-like region |
| F2 | `r1_epithelial_vessel` | ROI_1 | 1024, 1024 | 77380, 73976 | Epithelial-like and vascular region |
| F3 | `r1_sparse_rbc` | ROI_1 | 0, 0 | 76356, 72952 | Blood-rich region |
| F4 | `r2_dense_fold` | ROI_2 | 2048, 1024 | 67203, 74180 | Suspected tissue-fold region |
| F5 | `r2_mixed_nuclei` | ROI_2 | 2048, 2048 | 67203, 75204 | Mixed nuclear morphology |
| F6 | `r2_stroma_sparse` | ROI_2 | 0, 3072 | 65155, 76228 | Sparse stromal-like region |

Parent ROIs:

| ROI | Level-0 origin | Size |
| --- | --- | --- |
| ROI_1 | 76356, 72952 | 4096 × 4096 px |
| ROI_2 | 65155, 73156 | 4096 × 4096 px |

The descriptive names are previous visual notes. They are not
pathologist-confirmed identities.

### 13.2 Availability of coordinates, dimensions, masks and slide information

| Resource | Available? | Location / note |
| --- | --- | --- |
| Field coordinates and physical size | Yes | `figures/12_nuclear_vs_whole_cell/overview/comparison_field_coordinates.csv` |
| Spatial validation of crop origins | Yes | `figures/12_nuclear_vs_whole_cell/overview/spatial_validation.json` |
| Level-0 origins | Yes | `experiments/resolution_compare/outputs/resolution_summary.json` |
| Source slide name and recorded path | Yes | `roi_metadata.json`; slide file `PH 001 C13_085117.svs` is present at the recorded local path |
| Native calibration | Yes | 40×, 0.263012 µm/px; slide dimensions previously recorded as 113,415 × 87,668 |
| Parent ROI images | Yes | `rois/ROI_1.png`, `rois/ROI_2.png` |
| 40× field crops | Yes | `experiments/resolution_compare/crops/{field}_40x.png` |
| Cellpose-SAM masks and object tables | Yes | `experiments/resolution_compare/outputs/{field}_40x_{diamNone,diam50}_{masks.npy,objects.csv}` |
| Later nuclear-versus-cell masks | Yes | `experiments/nuclear_vs_cell/masks/{field}_{C,D}_masks.npy` |
| CellViT++ predictions on these fields | No | Not generated; bladder tissue was not processed in Phase 5A |

The previous comparison did not treat either Cellpose setting as ground
truth, and no QuPath nuclear annotations were available for precision,
recall, or IoU against a reference.

### 13.3 Proposed reproducible comparison

Phase 5B should compare CellViT++ and Cellpose-SAM on the same physical
tissue regions. Neither method should be treated as ground truth.

Proposed workflow:

1. Keep the mini-thesis repository read-only, or copy only the coordinate
   table and calibration into a new CellViT++ Phase 5B config.
2. Confirm authorization before opening the confidential slide.
3. Extract the six 1024 × 1024 level-0 fields from the recorded origins.
4. Run CellViT++ on those same physical fields, or crop CellViT++ objects
   from a whole-slide run using the same origins. Record runtime and peak
   memory.
5. Load the existing Cellpose-SAM 40× masks. Prefer experiment C
   (diameter 50) as the conservative native-resolution comparator, and
   keep experiment D as a sensitivity comparator because the previous
   review found extra lumen objects in the blood-rich field.
6. Convert both outputs to a common object table: centroid, contour or
   mask, area, and physical units using 0.263012 µm/px.
7. Match objects within each field. Report unmatched objects in both
   directions.
8. Review disagreements visually. Do not convert disagreement counts into
   accuracy without a reference annotation.

Proposed metrics:

| Topic | Metrics |
| --- | --- |
| Detection matching | One-to-one matches within a fixed centroid radius, for example 0.5 × median equivalent diameter; unmatched counts in both directions |
| Nuclear counts | Count per field and per mm²; difference and ratio, without declaring a winner |
| Object-level IoU | IoU for matched pairs; distribution rather than a single mean |
| Centroid displacement | Euclidean distance in µm for matched pairs |
| Nuclear morphology | Area, equivalent diameter, eccentricity, solidity, circularity for matched and unmatched objects |
| Split and merge events | One CellViT++ object overlapping multiple Cellpose objects, and the reverse |
| Runtime and memory | Wall time, peak RSS, and GPU memory if CellViT++ is run on GPU |
| Visual review | Side-by-side overlays of agreements, splits, merges, and method-only objects, including the fold and blood-rich fields |

Classification should not be the primary Phase 5B endpoint. The public
example slide already shows that PanNuke labels are not a cardiac or
bladder cell atlas. Phase 5B is first a detection and segmentation
comparison.

## 14. Limitations and remaining scientific uncertainties

- One public example slide was analyzed.
- Species, diagnosis, and normal-versus-pathological status are unknown.
- Heart-tissue and H&E labels come from public catalogs.
- PanNuke labels have no cardiomyocyte, endothelial, or fibroblast class.
- Heart is not a PanNuke tissue class in this checkpoint.
- Connective is not synonymous with fibroblast.
- Neoplastic is not synonymous with malignant, and is not automatically a
  false positive.
- `type_prob` is a within-mask vote fraction.
- Several histology ROI identities remain computational candidates.
- HROI-05 and HROI-06 did not visually confirm the intended vessel or
  adipose identity.
- Orientation alignment is moderate and ROI-dependent.
- QC flags include expected biological variation as well as possible
  errors.
- The original segmentation GeoJSON failed to import in QuPath 0.7.0.
- Interactive QuPath review by the user is still required.
- No independent pathologist annotation was available.
- Bladder tissue was not processed. Phase 5B remains a proposal.

Open review questions:

1. In the neoplastic cluster, which nuclei belong to vessel wall, blood,
   inflammatory cells, or another population?
2. Are N01–N03 morphologically distinct from the clustered predictions?
3. How many predicted inflammatory nuclei are leukocytes versus small
   stromal or endothelial nuclei?
4. Which of the 147 invalid contours are visible segmentation errors?
5. Would the six bladder fields, with known epithelial and inflammatory
   architecture, produce different CellViT++ class patterns?

## 15. How to reproduce

From the repository root, with the existing `cellvit` environment active:

```bash
python research/scripts/run_phase5a.py
python research/scripts/run_phase5a_complete.py
python -m unittest research.tests.test_phase5a -v
```

`run_phase5a.py` rebuilds the first-pass products. `run_phase5a_complete.py`
validates the existing predictions and writes the extended review products
without rerunning inference.

To adapt the workflow to another public slide, copy
`research/configs/phase5a_jp2k33003.yaml` and change the relative
`slide_path`, `prediction_dir`, `slide_stem`, and `output_dir` fields.

## 16. References

1. Hörst F, Rempe M, Heine L, et al. CellViT: Vision Transformers for
   precise cell segmentation and classification. *Medical Image Analysis*.
   2024;94:103143. https://doi.org/10.1016/j.media.2024.103143
2. Hörst F, Rempe M, Becker H, Heine L, Keyl J, Kleesiek J. CellViT++:
   Energy-Efficient and Adaptive Cell Segmentation and Classification
   Using Foundation Models. arXiv:2501.05269, 2025.
   https://arxiv.org/abs/2501.05269
3. Gamper J, Alemi Koohbanani N, Benet K, Khuram A, Rajpoot N. PanNuke: An
   Open Pan-Cancer Histology Dataset for Nuclei Instance Segmentation and
   Classification. arXiv:2003.10778.
   https://arxiv.org/abs/2003.10778
4. Ruifrok AC, Johnston DA. Quantification of histochemical staining by
   color deconvolution. *Analytical and Quantitative Cytology and
   Histology*. 2001;23(4):291-299.
5. Bankhead P, Loughrey MB, Fernández JA, et al. QuPath: Open source
   software for digital pathology image analysis. *Scientific Reports*.
   2017;7:16878. https://doi.org/10.1038/s41598-017-17204-5
6. OpenSlide Aperio format documentation.
   https://openslide.org/formats/aperio/
7. OpenSlide testdata, Aperio directory.
   https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/
8. histolab data module, `heart_tissue()`.
   https://histolab.readthedocs.io/en/latest/api/data.html
9. pathology.network record for `JP2K-33003-2.svs`.
   https://the.pathology.network/view.aspx?View=%2FSupported+Formats%2FOpenSlide%2FAperio%2FJP2K-33003-2.svs&global=%2FSupported+Formats%2FOpenSlide%2FAperio
10. Young B, O'Dowd G, Woodford P. *Wheater's Functional Histology*.
    Elsevier.
11. Kumar V, Abbas AK, Aster JC. *Robbins and Cotran Pathologic Basis of
    Disease*. Elsevier.
