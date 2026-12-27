# Phase 5A: Example-slide visual validation and biological exploration

This report documents an exploratory review of CellViT++ predictions on the
example whole-slide image `JP2K-33003-2.svs`. The goal is to learn how to
read H&E tissue morphology and to understand what the model is detecting.

Predictions are computational labels. They are not a diagnosis. Nuclei from
one slide are not independent biological replicates.

Generated figures and derived tables live in
`research/outputs/phase5a_jp2k33003/`. That directory is gitignored.

## 1. Slide provenance

### 1.1 Files used

| Item | Path |
| --- | --- |
| Slide | `test_database/x40_svs/JP2K-33003-2.svs` |
| Slide SHA-256 | `1a13cef86b55b51127cebd94a1f6069f7de494c98e3e708640d1ce7181d9e3fd` |
| Detection JSON | `test-results/x_40/gb10-research-validation/JP2K-33003-2_cell_detection.json` |
| Segmentation JSON | `test-results/x_40/gb10-research-validation/JP2K-33003-2_cells.json` |
| Detection GeoJSON | `test-results/x_40/gb10-research-validation/JP2K-33003-2_cell_detection.geojson` |
| Segmentation GeoJSON | `test-results/x_40/gb10-research-validation/JP2K-33003-2_cells.geojson` |
| Graph embeddings | `test-results/x_40/gb10-research-validation/JP2K-33003-2_cells.pt` |

Inference was not rerun for this phase. The previously validated counts were
confirmed:

| Quantity | Value |
| --- | --- |
| Total nuclei | 37,933 |
| Connective | 34,333 (90.51%) |
| Inflammatory | 3,563 (9.39%) |
| Neoplastic | 37 (0.10%) |
| Epithelial | 0 |
| Dead | 0 |
| Embedding shape | 37,933 × 1,280 |

### 1.2 Verified embedded metadata

These values were read from the SVS file with OpenSlide.

| Field | Value | Source |
| --- | --- | --- |
| Vendor backend | Aperio | `openslide.vendor` |
| Full-resolution size | 32,671 × 47,076 px | OpenSlide dimensions |
| Pyramid levels | 3; downsamples 1, 4.000, 16.004 | OpenSlide |
| Objective power | 40× | `openslide.objective-power` / `aperio.AppMag` |
| Microns per pixel | 0.2498 µm | `openslide.mpp-x` and `openslide.mpp-y` |
| Compression / format | Aperio SVS; JPEG 2000 | Aperio `ImageDescription` and public catalogs |
| Scanner identifier | ScanScope ID `SS1283` | `aperio.ScanScope ID` |
| ICC profile name | `ScanScope v1` | `aperio.ICC Profile` |
| Scan date / time | 07/16/09, 21:59:00 | `aperio.Date`, `aperio.Time` |
| Title string | `univ missouri 07.15.09` | `aperio.Title` |
| Filename / ImageID | 6811 | `aperio.Filename`, `aperio.ImageID` |
| Associated images | label, macro, thumbnail | OpenSlide |

The Aperio `ImageDescription` also records JPEG 2000 quality, stripe width,
original scan dimensions 34,000 × 47,176, and a left/top origin. Those fields
describe the scan, not the tissue diagnosis.

### 1.3 Label and macro observations

These are observations from the associated images, not a diagnosis.

- The label image shows handwritten or printed text that appears to read
  `SNOWGOAT`, `227-2B`, and a circled `25`.
- The macro image shows two tissue pieces on one slide.
- The whole-slide thumbnail shows two eosinophilic tissue sections with
  elongated clefts, relatively uniform pink extracellular material, and no
  obvious glandular architecture at overview scale.

### 1.4 Public catalog information

The official OpenSlide Aperio testdata page timed out during this session.
The same catalog description was recovered from a public Hugging Face mirror
of the OpenSlide testdata and from histolab documentation that redistributes
the OpenSlide file.

| Claim | Status | Reference |
| --- | --- | --- |
| Organ / tissue type: heart | Public catalog description, not present in SVS metadata | [Hugging Face OpenSlide mirror README](https://huggingface.co/datasets/neurodeskorg/webapps/raw/main/openslide/README.md); [histolab `heart_tissue()`](https://histolab.readthedocs.io/en/latest/api/data.html) |
| Brightfield | Public catalog description | Same as above |
| JPEG 2000, YCbCr | Public catalog description; consistent with Aperio compression type 33003 | Same as above; [OpenSlide Aperio format notes](https://openslide.org/formats/aperio/) |
| Staining: H&E | Stated by histolab for this OpenSlide heart slide; not stated in the SVS properties | [histolab data module](https://histolab.readthedocs.io/en/latest/api/data.html) |
| Magnification 40× | Embedded metadata and [pathology.network slide record](https://the.pathology.network/view.aspx?View=%2FSupported+Formats%2FOpenSlide%2FAperio%2FJP2K-33003-2.svs&global=%2FSupported+Formats%2FOpenSlide%2FAperio) |
| Pixel dimensions 32,671 × 47,076 | Embedded metadata and pathology.network | Same |
| License | Free to use and distribute, with or without modification | Local `test_database/x40_svs/LICENSE`; OpenSlide testdata source URL listed there |
| Official download location | `https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/` | OpenSlide testdata; local LICENSE |

### 1.5 Information that is unavailable

The following were **not** found in embedded metadata or in the public
catalog pages consulted for this slide:

- Species
- Disease or diagnosis
- Normal versus pathological tissue
- Patient or animal identifiers beyond the label text noted above
- Scanner model beyond the ScanScope ID `SS1283` and ICC profile name
- An explicit stain statement inside the SVS file itself

A diagnosis must not be inferred from CellViT++ class counts. Heart-tissue
wording comes from public OpenSlide catalogs, not from a pathology report.

The pink-and-purple appearance of the sections is consistent with H&E, and
histolab labels the slide as H&E. That is supporting catalog evidence, not
an embedded stain tag.

## 2. Methods

### 2.1 What CellViT++ is detecting

CellViT++ segments nuclei and assigns each nucleus a PanNuke class:
Neoplastic, Inflammatory, Connective, Dead, or Epithelial
([Hörst et al., 2024](https://doi.org/10.1016/j.media.2024.103143);
[Hörst et al., 2025](https://arxiv.org/abs/2501.05269);
[Gamper et al., PanNuke](https://arxiv.org/abs/2003.10778)).

The model looks at nuclear appearance and local context. It does not output
a tissue diagnosis, a species, or a certainty that a predicted neoplastic
cell is malignant.

### 2.2 Meaning of `type_prob`

The segmentation JSON stores `type_prob`. The detection JSON does not.

In `cellvit/inference/postprocessing_cupy.py`, `_get_instance_type` assigns
the instance type by majority vote of the type-map pixels inside the
instance mask. `type_prob` is the fraction of those mask pixels that carry
the winning class:

```text
type_prob = type_dict[inst_type] / (sum(inst_map_local) + 1e-6)
```

The source comments call this a probability. Computationally it is a
within-mask vote fraction. It is not a calibrated diagnostic probability.

On this slide:

| Class | n | min | median | max | n < 0.5 | n < 0.7 |
| --- | --- | --- | --- | --- | --- | --- |
| All | 37,933 | 0.009 | 0.992 | 1.000 | 269 | 698 |
| Connective | 34,333 | 0.009 | 0.992 | 1.000 | 187 | 438 |
| Inflammatory | 3,563 | 0.015 | 0.983 | 1.000 | 81 | 256 |
| Neoplastic | 37 | 0.232 | 0.935 | 1.000 | 1 | 4 |

Galleries include both high- and low-scoring examples for connective and
inflammatory nuclei. All 37 neoplastic predictions are shown.

### 2.3 Color scheme

Figures and converted QuPath files use the preferred Phase 5A colors:

| Class | Preferred color | Original CellViT++ GeoJSON color |
| --- | --- | --- |
| Connective | green `[40, 160, 70]` | blue `[35, 92, 236]` |
| Inflammatory | blue `[40, 90, 210]` | green `[34, 221, 77]` |
| Neoplastic | red `[220, 40, 40]` | red `[255, 0, 0]` |
| Epithelial | orange `[240, 140, 40]` | orange `[255, 159, 68]` |
| Dead | gray `[120, 120, 120]` | yellow `[254, 255, 0]` |

Original CellViT++ GeoJSON colors were preserved only as a documented
mapping. Converted files and figures use the preferred scheme so connective
and inflammatory overlays remain visually distinct from the pink H&E
background.

### 2.4 Image reading and tissue mask

Full-resolution WSI pixels were never loaded as one array. Overview figures
used OpenSlide pyramid level 2. ROI, gallery, morphology, and QC crops used
OpenSlide `read_region` at level 0.

A tissue mask was built at level 2 by grayscale Otsu thresholding, followed
by light morphological opening and closing. Background glass was excluded
from density denominators.

### 2.5 Density calculation

- Spatial bin size: 250 µm
- Units: nuclei per mm² of tissue inside each bin
- A bin is displayed only if at least 50% of its pixels are tissue
- Only nuclei whose level-2 centroid falls on the tissue mask are counted
- Color scale saturates at the 99th percentile of valid-bin densities

After this filter, 35,504 nuclei contributed to the total-density map.
2,429 nuclei (2,172 connective, 257 inflammatory) had centroids off the
level-2 tissue mask, mostly near tissue edges. Those nuclei remain in the
whole-slide counts and overlays.

Measured tissue area on the level-2 mask: 27.305 mm². Mean total density
among counted on-mask nuclei: 1,300 nuclei/mm² tissue. Mean inflammatory
density: 121 nuclei/mm² tissue.

### 2.6 Morphology measurements

For each valid nuclear contour:

- Area in µm² = polygon area in px² × MPP²
- Perimeter in µm = polygon length in px × MPP
- Equivalent diameter = √(4 × area / π)
- Circularity = 4πA / P²
- Eccentricity from second moments of the contour vertices
- Solidity = area / convex-hull area
- Aspect ratio = long side / short side of the axis-aligned bounding box

Hematoxylin optical density was estimated with `skimage.color.rgb2hed`,
which implements the Ruifrok–Johnston H&E stain matrix
([Ruifrok and Johnston, 2001](https://doi.org/10.1023/A:1013999314539)).
Values are relative optical-density units, not calibrated stain
concentrations.

Invalid polygons were excluded from morphology calculations. Original
predictions were not modified.

### 2.7 Reproducibility

- Environment: existing `cellvit`
- Random seed: `20261226`
- Config: `research/configs/phase5a_jp2k33003.yaml`
- Workflow: `python research/scripts/run_phase5a.py`

No additional packages were installed. `seaborn` was not required;
matplotlib was used for plots.

## 3. Whole-slide overview

All overview figures use the same orientation as the SVS image: origin at
the top-left, y increasing downward.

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
| Tissue mask | `research/outputs/phase5a_jp2k33003/figures/whole_slide/tissue_mask_level2.png` |

### 3.1 Measured overview observations

- The slide contains two tissue pieces.
- Predicted connective nuclei are distributed throughout both pieces.
- Predicted inflammatory nuclei are also widespread, with denser pockets
  rather than a single uniform field.
- The 37 neoplastic predictions are spatially clustered. ROI-01 contains
  32 of them.
- Density maps align with the two tissue pieces. Some boundary bins remain
  cooler or hotter than neighboring interior bins because of residual
  partial-tissue effects.

### 3.2 Histology teaching notes from the overview

H&E uses two dyes. Hematoxylin stains nuclei blue-purple. Eosin stains
cytoplasm and extracellular matrix pink. At overview scale, a reader first
asks: How many tissue pieces are present? Is the architecture glandular,
muscular, lymphoid, or mixed? Are there pale spaces, vessels, or tears?

On this slide the overview is dominated by pink tissue with scattered dark
nuclei. That pattern is compatible with a solid, matrix-rich tissue. It is
not, by itself, a diagnosis.

## 4. Predicted cell-type composition

| Predicted class | Count | Percent |
| --- | --- | --- |
| Connective | 34,333 | 90.51% |
| Inflammatory | 3,563 | 9.39% |
| Neoplastic | 37 | 0.10% |
| Epithelial | 0 | 0% |
| Dead | 0 | 0% |

### 4.1 How to read these class names

PanNuke class names are broad training labels, not a complete cell atlas.

- A predicted **connective** nucleus is a nucleus that the model placed in
  the PanNuke connective class. It is not automatically a fibroblast.
  Endothelial, smooth-muscle, and other stromal nuclei can also be grouped
  under connective labels depending on training data.
- A predicted **inflammatory** nucleus is a model call for the PanNuke
  inflammatory class, which includes several leukocyte types in the
  original dataset. It is not a lineage assignment.
- A predicted **neoplastic** nucleus is a model call. It is not proof of
  malignancy.
- **Epithelial** in PanNuke usually refers to non-neoplastic epithelial
  nuclei, distinct from the neoplastic class.
- **Dead** is a separate PanNuke class for nuclei with dead-cell
  appearance in the training annotations.

### 4.2 Plausible explanations, kept separate from proof

**Why 90.51% connective?**  
The sections are matrix-rich and contain many elongated nuclei lying along
pink fibers. That morphology is common among stromal and muscle-associated
nuclei. If the catalog description of heart tissue is accepted, cardiac
muscle and interstitial nuclei would also be expected to dominate a nuclear
count. The available evidence supports “the model assigned most nuclei to
the connective class.” It does not prove that 90.51% of nuclei are
fibroblasts.

**Why only 37 neoplastic predictions?**  
The model found a small minority class, mostly in one spatial cluster. That
can happen if true neoplastic nuclei are rare, if the tissue is not a
tumor, or if the model is using the neoplastic label for a visually
distinct minority population. Visual review of ROI-01 and the neoplastic
gallery is required before any biological interpretation.

**Why no epithelial predictions?**  
Zero epithelial calls can occur if conventional epithelial structures are
absent, if epithelial nuclei were assigned to another class, or if the
section simply does not contain the epithelial patterns PanNuke learned.
Catalog heart tissue would usually lack glands, but species and diagnosis
remain unverified. Zero predictions are not proof that no epithelial cells
exist on the slide.

**Why no dead-cell predictions?**  
The Dead class is uncommon in many PanNuke-trained models. Zero calls can
mean that the model found no nuclei matching its dead-cell appearance, or
that such nuclei are rare or poorly represented. This analysis did not
perform an independent dead-cell annotation.

## 5. QuPath visualization

### 5.1 Installation and version

- Path: `/opt/QuPath`
- Version: QuPath v0.7.0, build time 2026-03-22 13:28
- Launch: `/opt/QuPath/bin/QuPath`

### 5.2 Original GeoJSON structure

CellViT++ does **not** export one object per nucleus.

| File | Features | Geometry | `objectType` | Parts |
| --- | --- | --- | --- | --- |
| Detection GeoJSON | 3 | `MultiPoint` | `annotation` | 37 / 3,563 / 34,333 |
| Segmentation GeoJSON | 3 | `MultiPolygon` | `annotation` | 37 / 3,563 / 34,333 |

Each feature is one predicted class. Coordinates are full-resolution pixels
with origin at the top-left of the SVS image.

### 5.3 What was actually tested in QuPath 0.7.0

These results come from headless QuPath script runs, not from a full GUI
click-through.

| Test | Result |
| --- | --- |
| Original detection GeoJSON | Imported as 3 grouped `PathAnnotationObject` point sets |
| Original segmentation GeoJSON | **Failed**: JTS `PrecisionReducer` error, “Reduction failed, possible invalid input” |
| Converted polygon GeoJSON | Imported as 37,933 detections: Connective 34,333; Inflammatory 3,563; Neoplastic 37 |
| Converted centroid points | Import; area 0, as expected for points |
| ROI GeoJSON | Imported as 14 annotations |
| Calibration after import | MPP 0.2498; image 32,671 × 47,076 |

Converted files:

- `research/outputs/phase5a_jp2k33003/qupath/cellvit_nuclei_polygons.geojson`
- `research/outputs/phase5a_jp2k33003/qupath/cellvit_nuclei_centroids.geojson`
- `research/outputs/phase5a_jp2k33003/qupath/rois.geojson`

Original prediction files were not overwritten.

Import polygons **or** centroids, not both, unless a duplicate overlay is
intentional.

### 5.4 Step-by-step QuPath instructions

1. Start QuPath: `/opt/QuPath/bin/QuPath`.
2. Open `test_database/x40_svs/JP2K-33003-2.svs`.
3. Confirm the image type is brightfield and the pixel size is about
   0.2498 µm. If QuPath asks, set the image type to brightfield H&E.
4. Import nuclear contours with one of these methods:
   - `File -> Import objects from file` and choose
     `research/outputs/phase5a_jp2k33003/qupath/cellvit_nuclei_polygons.geojson`
   - Or `Automate -> Script editor`, open
     `research/qupath/import_cellvit_detections.groovy`, and run it with
     the polygon file and optional ROI file as script arguments.
5. Optionally import
   `research/outputs/phase5a_jp2k33003/qupath/rois.geojson` as
   annotations.
6. Toggle overlays:
   - `D` shows or hides detections
   - `A` shows or hides annotations, including ROI rectangles
   - `F` fills detections; leave fill off to keep outlines readable
7. Show or hide classes from the hierarchy or annotations list by
   selecting a class name. The converted files use Connective, Inflammatory,
   and Neoplastic.
8. Adjust opacity with the detection display / overlay opacity controls.
   Use outline-only mode if fills obscure nuclear chromatin.
9. Navigate to an ROI by double-clicking its annotation, or by entering the
   `x`/`y` coordinates from
   `research/outputs/phase5a_jp2k33003/roi_summary.csv`.
10. Click an individual nucleus to inspect classification, centroid, and
    measurements. Converted polygons store `type_prob`, `centroid_x`, and
    `centroid_y`.

Command-line import used for validation:

```bash
/opt/QuPath/bin/QuPath script \
  --image test_database/x40_svs/JP2K-33003-2.svs \
  --args research/outputs/phase5a_jp2k33003/qupath/cellvit_nuclei_polygons.geojson \
  --args research/outputs/phase5a_jp2k33003/qupath/rois.geojson \
  research/qupath/import_cellvit_detections.groovy
```

Coordinate mapping: converted objects use the same full-resolution pixel
coordinates as CellViT++ JSON. QuPath reports MPP 0.2498 for this slide, so
1,000 px ≈ 249.8 µm.

## 6. Representative regions of interest

Fourteen spatially separated ROIs were selected with seed `20261226`.
Context fields are approximately 1 mm (4,003 px). Detail fields are
approximately 250 µm (1,001 px).

CSV: `research/outputs/phase5a_jp2k33003/roi_summary.csv`  
QuPath annotations: `research/outputs/phase5a_jp2k33003/qupath/rois.geojson`  
Panels: `research/outputs/phase5a_jp2k33003/figures/rois/ROI-XX_context.png`
and `ROI-XX_detail.png`

| ROI | Reason | x, y | n nuclei | C / I / N | Invalid contours | Tissue fraction |
| --- | --- | --- | --- | --- | --- | --- |
| ROI-01 | predicted neoplastic cells | 14007, 14007 | 1269 | 1095 / 142 / 32 | 3 | 0.966 |
| ROI-02 | predicted neoplastic cells | 22011, 8004 | 1181 | 1106 / 73 / 2 | 10 | 0.936 |
| ROI-03 | predicted neoplastic cells | 14007, 26013 | 1432 | 1286 / 145 / 1 | 5 | 0.990 |
| ROI-04 | inflammatory-rich tissue | 14007, 18009 | 532 | 438 / 94 / 0 | 3 | 0.335 |
| ROI-05 | inflammatory-rich tissue | 2001, 32016 | 575 | 475 / 100 / 0 | 4 | 0.302 |
| ROI-06 | predominantly connective tissue | 14007, 36018 | 1086 | 1052 / 34 / 0 | 6 | 0.980 |
| ROI-07 | predominantly connective tissue | 18009, 22011 | 370 | 352 / 18 / 0 | 1 | 0.254 |
| ROI-08 | mixed connective/inflammatory tissue | 22011, 20010 | 198 | 168 / 30 / 0 | 0 | 0.159 |
| ROI-09 | high nuclear density | 18009, 16008 | 1446 | 1274 / 172 / 0 | 2 | 0.988 |
| ROI-10 | low nuclear density tissue | 26013, 6003 | 544 | 501 / 43 / 0 | 1 | 0.473 |
| ROI-11 | tissue boundary | 20010, 26013 | 563 | 525 / 38 / 0 | 0 | 0.440 |
| ROI-12 | potential segmentation artifact | 8004, 32016 | 1340 | 1196 / 144 / 0 | 12 | 1.000 |
| ROI-13 | representative random tissue | 14007, 10005 | 1099 | 1019 / 80 / 0 | 5 | 0.655 |
| ROI-14 | representative random tissue | 22011, 12006 | 1394 | 1263 / 131 / 0 | 3 | 0.991 |

ROI-07 and ROI-08 have low tissue fractions because the 1 mm window also
covers glass or a cleft. They remain useful as mixed or sparse-tissue
examples, and they should be reviewed with that caveat.

### 6.1 Five ROIs worth reviewing together

1. **ROI-01, neoplastic cluster.** Context view shows a compact dark focus
   inside otherwise pink tissue. The detail crop contains densely packed
   nuclei, elongated profiles, and red blood cells in nearby spaces. Many
   predicted neoplastic contours sit inside that crowded focus. This is the
   highest-priority review region. The morphology is not sufficient for a
   diagnosis.
2. **ROI-04 / ROI-05, inflammatory-rich edges.** Small, dark, relatively
   round nuclei sit among elongated stromal nuclei and along tissue edges.
   These regions are useful for comparing predicted inflammatory versus
   connective labels.
3. **ROI-06, connective-majority muscle-like field.** Elongated nuclei lie
   in parallel with pink fibers. This is a good teaching field for nuclear
   shape, extracellular matrix, and why “connective” is a broad label.
4. **ROI-09, high nuclear density.** A cellular field with mixed elongated
   and rounder nuclei, useful for checking whether density reflects true
   cellularity or local crowding.
5. **ROI-12, invalid-contour enrichment.** Twelve invalid contours in one
   1 mm window. Useful for seeing whether automatic validity failures
   correspond to visible segmentation problems.

ROI-02 is also useful because its detail crop shows a vessel-like space
with red blood cells and surrounding elongated nuclei, almost all predicted
connective.

## 7. Nuclear morphology galleries

| Gallery | Path |
| --- | --- |
| Connective, 36 nuclei | `research/outputs/phase5a_jp2k33003/figures/galleries/gallery_connective.png` |
| Inflammatory, 36 nuclei | `research/outputs/phase5a_jp2k33003/figures/galleries/gallery_inflammatory.png` |
| Neoplastic, all 37 | `research/outputs/phase5a_jp2k33003/figures/galleries/gallery_neoplastic.png` |

Each crop is about 48 µm wide. The top tile is H&E without overlay. The
bottom tile shows the predicted contour. Captions report `type_prob`.

### 7.1 Morphological features that help distinguish broad populations

These are general histology cues, not rules that replace a pathologist.

- **Nuclear size.** Small, dark nuclei are often seen in lymphocytes and
  other leukocytes. Larger or more open nuclei are more typical of many
  stromal, endothelial, epithelial, or muscle-associated cells. Size alone
  is not diagnostic.
- **Nuclear shape.** Round nuclei and elongated nuclei often belong to
  different tissue compartments. Elongation can also be produced by
  sectioning angle.
- **Chromatin appearance.** Vesicular, speckled, or densely hyperchromatic
  chromatin can differ among cell types and among activation states.
- **Staining intensity.** Darker hematoxylin often reflects condensed
  chromatin. Intensity also depends on stain batch and scan color.
- **Pleomorphism.** Variation in size and shape can be a warning sign in
  neoplasia, but reactive and crowded nuclei can also vary.
- **Extracellular matrix.** Abundant pink matrix with relatively few
  nuclei suggests stroma or muscle rather than a packed epithelial sheet.
- **Architecture.** Glands, vessels, muscle bundles, and tissue edges
  provide context that a nucleus-only crop cannot supply.

### 7.2 Measured gallery observations

- Many predicted connective nuclei are elongated and sit in pink fibrous
  tissue. Some low-`type_prob` connective examples look less typical.
- Many predicted inflammatory nuclei are smaller, darker, and rounder.
  Some sit in clusters along clefts or tissue edges.
- Most of the 37 predicted neoplastic nuclei come from one or a few
  crowded foci. In the gallery, many of those crops show densely packed
  nuclei together with red blood cells. Several contours follow elongated
  profiles rather than large, pleomorphic epithelial nuclei.

These are visual observations. They raise a specific review question:
whether the neoplastic cluster represents true neoplastic nuclei, vessel or
blood-associated nuclei, crowded inflammatory nuclei, or a mixture. The
current evidence is not sufficient to choose among those explanations.

## 8. Quantitative morphology

Invalid contours excluded: 147. Valid nuclei used: 34,192 connective,
3,557 inflammatory, and 37 neoplastic.

Plots: `research/outputs/phase5a_jp2k33003/figures/morphology/`  
Table: `research/outputs/phase5a_jp2k33003/morphology/nuclear_morphology.csv`  
Summary: `research/outputs/phase5a_jp2k33003/morphology/morphology_summary.json`

This is exploratory description from one slide. The thousands of nuclei
share tissue, stain, scanner, and model, so they are not independent
replicates. No p-values are reported.

### 8.1 Per-class medians and IQRs

| Metric | Connective median (IQR) | Inflammatory median (IQR) | Neoplastic median (IQR) |
| --- | --- | --- | --- |
| Area (µm²) | 16.44 (11.70) | 10.30 (6.46) | 14.60 (11.26) |
| Perimeter (µm) | 17.76 (6.88) | 12.56 (4.00) | 16.83 (8.06) |
| Equivalent diameter (µm) | 4.58 (1.61) | 3.62 (1.15) | 4.31 (1.70) |
| Circularity | 0.677 (0.183) | 0.830 (0.068) | 0.669 (0.153) |
| Eccentricity | 0.850 (0.146) | 0.674 (0.195) | 0.802 (0.214) |
| Solidity | 0.946 (0.037) | 0.965 (0.018) | 0.932 (0.037) |
| Aspect ratio | 1.41 (0.57) | 1.20 (0.28) | 1.42 (0.49) |
| Mean hematoxylin OD | 0.057 (0.033) | 0.088 (0.026) | 0.053 (0.013) |
| Hematoxylin OD SD | 0.034 (0.015) | 0.043 (0.012) | 0.023 (0.004) |

### 8.2 Interpretation of the measurements

Measured pattern:

- Predicted inflammatory nuclei are smaller, rounder, and more strongly
  hematoxylin-stained than predicted connective nuclei.
- Predicted connective nuclei are larger, more elongated, and more
  variable in circularity.
- The 37 predicted neoplastic nuclei have median size closer to the
  connective group than to the inflammatory group, with a wide IQR. Their
  hematoxylin OD is closer to connective nuclei than to inflammatory
  nuclei.

Biological reading, kept separate:

- Smaller, darker, rounder nuclei are a reasonable morphological cue for
  many inflammatory cells in H&E.
- Elongated nuclei in matrix-rich tissue are a reasonable cue for stromal
  or muscle-associated nuclei.
- The neoplastic measurements do **not** show a clean “large, pale,
  pleomorphic epithelial nucleus” pattern on this slide. That is a reason
  to review the images, not a diagnosis.

## 9. Segmentation quality control

Summary: `research/outputs/phase5a_jp2k33003/segmentation_qc_summary.json`  
Figures: `research/outputs/phase5a_jp2k33003/figures/qc/`

Automatic flags are candidate screens. They are not confirmed segmentation
errors unless visually reviewed.

| Flag | Rule | n | By class | Visual note |
| --- | --- | --- | --- | --- |
| Invalid contour | Shapely invalid or empty | 147 | Connective 141; Inflammatory 6 | Some contours are only mildly irregular; others are visibly distorted |
| Unusually large | area > Q3 + 3×IQR = 56.78 µm² | 303 | Connective 303 | Example is an elongated nucleus; large size is not automatically a merge |
| Unusually small | area < max(0, Q1 − 3×IQR) | 0 | — | No nuclei met this cutoff |
| Highly elongated | aspect ratio ≥ 99th percentile (3.24) | 378 | Connective 377; Neoplastic 1 | Many elongated stromal nuclei are expected on this slide |
| Low-circularity candidate merged | circularity < 0.55 and area > median | 3,758 | Connective 3,757; Neoplastic 1 | Threshold is too broad for elongated tissue nuclei; treat as a weak screen |
| Small-fragment candidate split | area < 2nd percentile | 737 | Connective 524; Inflammatory 212; Neoplastic 1 | Small size is not proof of a split nucleus |
| Patch margin or border | `cell_status` ≠ 0 | 6,715 | Connective 6,068; Inflammatory 641; Neoplastic 6 | CellViT++ margin/border flag relative to the inference patch; not automatically a visible artifact |

`cell_status` is assigned in `get_cell_position_marging`: 0 means the
nucleus is in the patch interior; 1–8 mark margin or border positions
clockwise from the top-left.

The previously noted 147 invalid contours were confirmed. They were
excluded from morphology calculations and left unchanged in the original
prediction files. The CellViT++ segmentation algorithm was not modified.

## 10. Limitations

- One example slide was analyzed. Findings do not generalize to other
  organs, stains, scanners, or laboratories.
- Species, diagnosis, and normal-versus-pathological status are unknown.
- Heart-tissue and H&E labels come from public catalogs, not from a
  pathology report or an embedded stain tag.
- CellViT++ PanNuke labels are broad. Connective is not synonymous with
  fibroblast. Neoplastic is not synonymous with malignant.
- `type_prob` is a within-mask vote fraction.
- The original segmentation GeoJSON failed to import in QuPath 0.7.0.
- Density estimates depend on an Otsu tissue mask and 250 µm bins. 2,429
  nuclei had centroids outside that mask.
- Morphology uses 2D nuclear contours, not 3D nuclear volume.
- Hematoxylin OD is relative and stain-dependent.
- QC flags include expected biological elongation as well as possible
  errors.
- QuPath testing was performed with headless scripts. Interactive GUI
  review by the user is still required.
- No independent pathologist annotation was available for this slide.
- UMAP, Leiden clustering, classifier training, and CellDIVE integration
  were deferred.

## 11. Questions for further investigation

1. In ROI-01, are the predicted neoplastic nuclei inside a vessel, a
   tissue tear, a packed inflammatory focus, or a true atypical nest?
2. Do the 37 neoplastic predictions remain neoplastic if a pathologist
   reviews the same coordinates in QuPath?
3. How many predicted inflammatory nuclei are true leukocytes versus
   small stromal or endothelial nuclei?
4. Are the 147 invalid contours concentrated at tissue edges, folds, or
   patch boundaries?
5. Does a more conservative tissue mask recover the 2,429 off-mask nuclei
   without including glass?
6. Would a bladder H&E slide, with known epithelial architecture, produce
   the epithelial and neoplastic patterns that this example slide lacks?
7. After later embedding analysis, do the 1,280-dimensional vectors
   separate the small, dark inflammatory nuclei from elongated connective
   nuclei?

## 12. How to reproduce

From the repository root, with the `cellvit` environment active:

```bash
python research/scripts/run_phase5a.py
```

To adapt the workflow to another slide, copy
`research/configs/phase5a_jp2k33003.yaml` and change the relative
`slide_path`, `prediction_dir`, `slide_stem`, and `output_dir` fields.

## 13. References

1. Hörst F, Rempe M, Heine L, et al. CellViT: Vision Transformers for
   precise cell segmentation and classification. *Medical Image Analysis*.
   2024;94:103143. https://doi.org/10.1016/j.media.2024.103143
2. Hörst F, Rempe M, Becker H, Heine L, Keyl J, Kleesiek J. CellViT++:
   Energy-Efficient and Adaptive Cell Segmentation and Classification
   Using Foundation Models. arXiv:2501.05269, 2025.
   https://arxiv.org/abs/2501.05269
3. Gamper J, Alemi Koohbanani N, Benet K, Khuram A, Rajpoot N. PanNuke: An
   Open Pan-Cancer Histology Dataset for Nuclei Instance Segmentation and
   Classification. *ECDP / arXiv:2003.10778*.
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
8. Hugging Face mirror of OpenSlide testdata README.
   https://huggingface.co/datasets/neurodeskorg/webapps/raw/main/openslide/README.md
9. histolab data module, `heart_tissue()`.
   https://histolab.readthedocs.io/en/latest/api/data.html
10. pathology.network record for `JP2K-33003-2.svs`.
    https://the.pathology.network/view.aspx?View=%2FSupported+Formats%2FOpenSlide%2FAperio%2FJP2K-33003-2.svs&global=%2FSupported+Formats%2FOpenSlide%2FAperio
11. Young B, O'Dowd G, Woodford P. *Wheater's Functional Histology*.
    Elsevier. Standard reference for H&E appearance of nuclei, stroma, and
    vessels.
12. Kumar V, Abbas AK, Aster JC. *Robbins and Cotran Pathologic Basis of
    Disease*. Elsevier. Standard reference for inflammation, nuclear
    morphology, and the distinction between model labels and diagnosis.
