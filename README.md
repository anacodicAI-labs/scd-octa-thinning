# scd-oct-thinning

Detection of temporal retinal thinning in sickle cell disease from exported
structural OCT B-scans. Replicates the method of Hoyek et al., *Artificial
intelligence for the detection of maculopathy in pediatric patients with sickle
cell disease*, RETINA 2026;46:179-186, on a new cohort.

## Pipeline

```
 screenshot export (Heidelberg IR&OCT)        label sheet (xlsx)
          |                                           |
   1 index      file name -> patient, eye, location, visit; join labels
          |
   2 parse      B-scan crop, 200 um bar -> axial um/px,
                green scan line + yellow marker -> ST point, lateral um/px
          |
   3 segment    ILM and Bruch's membrane per column (dynamic programming)
          |
   4 measure    thickness profile (um); ROI:
                  foveal scan : foveal pit, central 1 mm, ETDRS-style rings
                  ST scan     : 3 mm temporal / 1 mm superior point
                paper-style features: retina pixels / area in 4 regions
          |
   5 classify   logistic regression, KNN, random forest
                  paper_holdout : published protocol (80/20, duplication)
                  grouped_cv    : patient-level cross-validation
          |
   6 validate   vs device thickness map (ETDRS)  and  vs fellows' grading
```

Scan numbering follows the paper: 1 = OD fovea, 2 = OD ST, 3 = OS fovea,
4 = OS ST. "k scans" uses scans 1..k per patient.

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make index        # results/index.csv
make features     # results/features.csv + results/qc/<image>.png
make train        # results/models/{cv_metrics.csv, results_like_paper.xlsx, ...}
make longitudinal # results/longitudinal/thickness_change*.csv
```

Paths default to `data/raw/images` (screenshot folders) and `data/raw/labels.xlsx`
(label sheet), which are not tracked by git; override with
`make features DATA_ROOT=... LABELS=...`.

## Outputs

| File | Content |
|------|---------|
| `results/index.csv` | one row per image with its label |
| `results/features.csv` | thickness / region features, calibration, QC flags |
| `results/qc/*.png` | B-scan with traced ILM (red), BM (yellow), ROI (magenta) and thickness profile |
| `results/models/results_like_paper.xlsx` | Table 2 layout, one sheet per protocol x feature set |
| `results/models/cv_metrics.csv` | all metrics, with patient-bootstrap AUC 95% CI |
| `results/models/oof_predictions.csv` | per-scan probability of thinning (grouped CV) |
| `results/models/thickness_only_auc.csv` | AUC of ROI thickness alone, without a model |
| `results/longitudinal/` | initial -> final thickness change per eye and location |

## Quality control

An image passes QC when the screenshot is calibrated (200 um bar found),
at least 70 % of columns have a valid trace, ROI thickness is within
80-650 um, and the ST point lies within 500 um of the scanned line. Failed
images are kept in `features.csv` with the reason in `qc_notes` and are
excluded from training unless `--include-qc-fail` is passed. Review the QC
overlays before reporting results.

Zeiss Cirrus exports carry no calibrated scale bar and are excluded from the
thickness analysis.

## Validation against clinical references

```bash
make templates                      # data/templates/*.csv to fill in
make device  DEVICE_CSV=data/device_thickness.csv
make graders GRADERS_CSV=data/grader_labels.csv
```

* `device`: Pearson r, bias, 95 % limits of agreement, MAE and Bland-Altman
  plots of pipeline thickness vs device thickness.
* `graders`: accuracy, sensitivity, specificity and Cohen's kappa of the
  model vs each grader, and kappa between graders.

## Notes on the protocols

* `paper_holdout` with duplication copies every scan before the 80/20 split,
  so test scans also appear in training. It is reported only to compare with
  the published table.
* `make ab_test` compares the protocols directly. Four arms share features,
  models, grids and seeds and differ only in the split: duplicate then split
  scans, split scans, split patients, split patients with oversampling inside
  the training set. Each arm is repeated over 30 seeds, compared seed by seed
  with the patient split (Wilcoxon signed-rank), audited for train/test
  overlap, and rerun with labels shuffled between patients (a valid protocol
  gives AUC near 0.5 on shuffled labels). Outputs: `results/ab_test/`.
* `grouped_cv` keeps every scan of a patient (both eyes, both visits) in one
  fold; oversampling, when used, is applied inside training folds only. Use
  this protocol for the reported performance.
