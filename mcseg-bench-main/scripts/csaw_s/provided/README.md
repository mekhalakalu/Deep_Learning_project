# Data preparation (Akshay)

Scripts that turn the raw CSAW-S and INbreast downloads into the layout `mcbench` expects.
They keep **raw pixel values** (no resizing, no normalization): `mcbench` normalizes during training,
so every model gets identical preprocessing.

Put this `dataprep/` folder in the root of the `mcseg-bench` repo and run everything from the repo root.

## 0. Setup

```bash
pip install -r requirements.txt pydicom
python scripts/validate_splits.py
```

## 1. INbreast (evaluation only, 94 images)

Download from Kaggle. You only need `AllDICOMs/`, `AllXML/`, `INbreast.csv` and `README.txt`.

```bash
python dataprep/prepare_inbreast.py --inbreast-root /path/to/INbreast --out-root data/inbreast
python dataprep/audit_data.py --manifest data/inbreast/inbreast_eval94.csv --data-root data/inbreast --out reports/inbreast
```

Output: `images/` (16-bit PNG, pixel-exact copy of the DICOM), `masks/` (0/255),
`inbreast_contour27.csv`, `inbreast_negative67.csv`, `inbreast_eval94.csv` (test-only manifests),
`inbreast_report.csv`, `inbreast_summary.json` (lists the XML ROI labels it saw).

Open settings, to confirm with the lead:
- `--labels Calcification` sets which XML ROI names count as MC (add `,Cluster` if told to).
- `--point-radius 0` draws single-point calcifications as 1 pixel.

## 2. CSAW-S development pool (all 5 folds, 237 images)

First check the unzipped folder: find where the images (`009_0.png`) and the calcification masks
(`009_0_calcifications.png`) live, and pass those folders as the two roots.

```bash
python dataprep/prepare_csaw.py --ids-csv splits/csaw_s/development.csv \
    --images-root /path/CsawS/anonymized_dataset --masks-root /path/CsawS/anonymized_dataset \
    --out-root data/csaw
```

If the masks use a different name ending, change `--mask-suffix`.

## 3. Fold-1 manifest and audit

```bash
python scripts/prepare_manifest.py --train-csv splits/csaw_s/fold_1/train.csv \
    --dev-csv splits/csaw_s/fold_1/validation.csv --data-root data/csaw \
    --label-status dense_verified --out data/fold1.csv     # dense_verified only after lead OK
python -m mcbench validate --manifest data/fold1.csv --data-root data/csaw
python dataprep/audit_data.py --manifest data/fold1.csv --data-root data/csaw --out reports/fold1
```

## 4. CSAW-S expert set (26 images, one run per annotator, separate folders)

```bash
python dataprep/prepare_csaw.py --ids-csv splits/csaw_s/expert_evaluation.csv \
    --images-root /path/CsawS/test_data/anonymized_dataset --masks-root /path/CsawS/test_data/<annotator_A_folder> \
    --out-root data/csaw_expert_A --manifest-out data/csaw_expert_A/expert_A.csv
# repeat with annotator B -> data/csaw_expert_B
python dataprep/audit_data.py --manifest data/csaw_expert_A/expert_A.csv --data-root data/csaw_expert_A --out reports/expert_A
```

Which annotator folder is "A" and which is "B" must come from the lead.

## What the audit checks

The audit checks that files exist and are readable, that each image and mask have the same size, and that masks are binary.
It checks label status against mask content and patient leakage across splits.
It also counts MC components (8-connected), split into tiny (<11 px) and regular.
`reports/*/audit_summary.md` is the table to share with the team.
A non-zero exit code means problems were found; they are listed at the bottom of the summary.

## Safety

The scripts never overwrite existing outputs unless you pass `--overwrite`. A missing mask is reported, never assumed empty.
