# AI Developer Intern Assignment

## Problem 1: CAD-to-real part presence

This sample reads the per-part pixel map and instance mask, aligns the CAD render with a real photo, and overlays each mask instance with a preliminary status:

- **Green:** likely present
- **Red:** likely absent
- **Amber:** uncertain or too small/occluded to assess

For alignment, it first attempts ORB feature matching with a RANSAC homography. If the CAD render and photo do not share enough local features, it falls back to matching the assembly silhouette to photo edges using a limited scale/rotation/translation search. Part scoring combines support from the projected mask boundary with support from edges in the rendered CAD part patch.

The supplied archive uses different filenames than the assignment placeholders. The first case is mapped as follows:

| Input role | File |
| --- | --- |
| Real photo | `assignment_data/BG_00.png` |
| CAD render | `assignment_data/FG_00.png` |
| Instance mask | `assignment_data/Mask_00_00.bmp` |
| Part-name/pixel map | `assignment_data/0000.json` |

The second case is under `assignment_data/TestCase2/`. Three additional photos for case 1 are named `BG_00_TestImage.png`, `BG_00_TestImage2.png`, and `BG_00_TestImage3.png`.

## Run

Use PowerShell from this folder:

```powershell
python -m pip install -r requirements.txt
python .\presence_check.py `
  --real .\assignment_data\BG_00.png `
  --cad .\assignment_data\FG_00.png `
  --mask .\assignment_data\Mask_00_00.bmp `
  --parts .\assignment_data\0000.json `
  --out .\results\new_run
```

To run case 2, use:

```powershell
python .\presence_check.py `
  --real .\assignment_data\TestCase2\BG_00.png `
  --cad .\assignment_data\TestCase2\FG_00.png `
  --mask .\assignment_data\TestCase2\Mask_00_00.bmp `
  --parts .\assignment_data\TestCase2\0000.json `
  --out .\results\case2_new_run
```

Each output folder contains `cad_parts.png`, `real_parts.png`, `results.csv`, and `summary.json`. The CSV/JSON report provides boundary, CAD-template, and combined edge-support fractions. These fractions are **not probabilities**. Thresholds can be adjusted with `--present-threshold`, `--absent-threshold`, `--edge-tolerance`, and `--min-area`.

## Supplied-photo sanity check

The following counts were produced with the default thresholds. They are example outputs, not a formal accuracy evaluation.

| Photo | Present | Absent | Uncertain | Observation |
| --- | ---: | ---: | ---: | --- |
| `BG_00.png` | 10 | 0 | 22 | Main view; no absent calls |
| `BG_00_TestImage.png` | 7 | 2 | 23 | Flags two instances at the visibly missing upper-right fastener |
| `BG_00_TestImage2.png` | 7 | 0 | 25 | No absent calls |
| `BG_00_TestImage3.png` | 9 | 1 | 22 | Flags `hex nut style 1 gradeab_iso-7_BRep_1.017`; inspect this different-looking upper-left head |
| `TestCase2/BG_00.png` | 8 | 2 | 22 | Flags the two bolt masks at the visibly empty upper holes |

Annotated example outputs are included in `results/` for all five photos.

## Problem 2: location and dimension architecture

1. **Input normalization:** Load the CAD assembly, part map, instance masks, units, camera metadata, and real image. Validate part identifiers and image dimensions.
2. **Camera calibration and registration:** Calibrate lens distortion. Estimate camera pose relative to CAD using fiducials, known geometry, or robust feature matching, then refine with CAD-to-image edge alignment. Track pose uncertainty and reject weak fits.
3. **Part identity and presence:** Project expected part silhouettes into the photo. Train an instance-segmentation/keypoint model using synthetic CAD renders and labeled real captures. Associate detections with CAD instances using geometry and class/instance features. Return present, absent, occluded, or uncertain with calibrated confidence.
4. **Location verification:** Estimate each detected part's 2D/3D pose, transform observed landmarks or point clouds into the CAD coordinate frame, and compare translation and rotation with assembly tolerances.
5. **Dimension verification:** Use calibrated multi-view stereo, structured light, or a depth sensor for metric measurements. Fit observed surfaces to CAD, compare dimensions with GD&T tolerances, and include measurement uncertainty. A single uncalibrated RGB image cannot reliably establish physical dimensions.
6. **Review and traceability:** Display overlays, per-part scores, tolerances, and uncertainty. Store input IDs, model version, calibration, results, and reviewer overrides.

## Scope and limitations

This is a classical-vision baseline, not a production inspection system. Silhouette alignment assumes a sufficiently similar view and may not handle large viewpoint changes, occlusion, repeated hardware, or strong perspective. CAD/photo edge differences and lighting can produce incorrect part statuses; the third test photo includes a part flagged absent that needs human review. The many uncertain results are intentional. A dependable detector needs manually labeled present/absent examples, camera calibration, per-part precision/recall evaluation, and review of low-confidence cases.
