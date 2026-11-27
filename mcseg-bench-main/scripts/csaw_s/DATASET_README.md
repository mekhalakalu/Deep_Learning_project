# CSAW-S prepared arrays

This shared dataset contains **338 real grayscale images and364 calcification reference masks**, stored as702 NumPy `.npy` files. Images retain their original **uint8 pixel values, native dimensions, orientation, and filename stems**. No resizing, normalization, enhancement, augmentation, or model inference was applied.

The term binary file means NumPy serialization: **the grayscale images have not been thresholded into black/white**. Only reference masks use binary uint8 values0/1, with foreground defined by the source mask intensity>0.

## Layout

```text
development/
  images/009_0.npy
  masks/009_0_calcifications.npy
expert/
  images/<original_image_stem>.npy
  masks/annotator_1/<original_mask_stem>.npy
  masks/annotator_2/<original_mask_stem>.npy
manifests/
  fold_1.csv ... fold_5.csv
  fold_1_expert_annotator_1.csv ... fold_5_expert_annotator_1.csv
  fold_1_expert_annotator_2.csv ... fold_5_expert_annotator_2.csv
  expert_annotator_1_only.csv
  expert_annotator_2_only.csv
registered_splits/       unchanged source split snapshots
verification/           conversion and reference audit results
tools/                  adapted scripts, tests, and unmodified member originals
inventory.csv           one row per image/mask array
source_inventory.json   minimal source ZIP inventory for rebuilding
provenance.json
checksums.sha256
```

Development/expert are separate because20 original image stems occur in both source pools. Original annotator names are preserved; no inferred A/B renaming is applied. The expert images are stored once, with two separate reference sets.

## Which files belong in the benchmark?

| Source cohort | Images | Usage |
|---|---:|---|
| Complete source development pool |312|Available for source completeness; do not train by globbing this directory |
| Registered benchmark development pool |237|Used by every published five-fold train/dev partition |
| Other source-development images |75|Excluded from the registered benchmark manifests;15 are registered expert-linked exclusions |
| Expert cohort |26|Test-only references, evaluated separately per annotator |

Use the prepared manifests, not the old source's suggested train/validation assignment. Split seed20261024 is preserved. Fold train/dev image counts are193/44,185/52,194/43,189/48,187/50. Each expert-combined manifest adds the same26 test images.

An exact image-content duplicate exists in the full source under different development/expert IDs. It is recorded in provenance; the duplicated source-development image is outside the registered237-image pool. No registered fold has group or exact-image leakage across train/dev/expert roles.

## Load images and masks

```python
from pathlib import Path
import numpy as np

root = Path("CSAW-S-prepared")
image = np.load(root / "development/images/009_0.npy",
                allow_pickle=False, mmap_mode="r")  # uint8, H x W
mask = np.load(root / "development/masks/009_0_calcifications.npy",
               allow_pickle=False, mmap_mode="r")  # uint8 {0,1}, same H x W
```

The registered plain U-Net's loader already supports `.npy`. Apply its normalization **once to the full image before cropping/tiling**:

```python
from mcbench.baseline import normalize
image_float = normalize(image)  # float32, percentile1/99.5 over input intensities>0
```

Do not additionally divide by255 and treat that as the baseline's percentile normalization. For PyTorch tensors, copy a read-only memory-mapped array before in-place operations. Training patches/augmentation are created at runtime, not stored in this package.

## Manifest use and reference status

Paths are relative to this dataset root. Original case IDs/group IDs and published split roles are preserved; only paths and file hashes change to describe the NPY arrays.

The exported manifests retain **`label_status=unknown`**, matching the member script's conservative default. Conversion verifies bytes, geometry, and mask encoding; it does not establish clinical annotation completeness. The organizer must confirm the reference policy before marking a separate working manifest `dense_verified` for the strict baseline trainer/calibrator. Do not treat a successful structural audit as that confirmation.

For separate annotators, use separate combined manifests. Train/dev rows are identical between the two. Keep the same trained weights; calibrate locks against the corresponding full manifest because the existing evaluator binds the manifest hash. Do not combine annotators into duplicated independent images or tune on expert labels.

## Known source reference detail

One expert `annotator_1` mask contains intermediate grayscale values. Conversion uses **foreground>0**, consistent with the supplied code and recorded source policy, rather than silently changing to a128 threshold. The original PNG hash and value inventory are retained. All exported masks are0/1 with exactly preserved source foreground footprints under that rule.

## Verification

```bash
python CSAW-S-prepared/tools/verify_integrity.py
```

This standard-library check verifies every listed dataset file. For a full array/reference audit, install NumPy, Pillow and SciPy, then run:

```bash
python CSAW-S-prepared/tools/audit_data.py --data-root CSAW-S-prepared
```

Auditing again rewrites the audit reports/timestamps; use a working copy if retaining the exact delivered checksum snapshot. See `verification/audit_summary.json` and `verification/audit_summary.md` for the delivered results. Every image passed pixel-for-pixel roundtrip from decoded source; every mask passed roundtrip against its source-derived binary footprint. All702 arrays and17 manifests were independently audited.

## Code provenance and rebuilding

Akshay's provided `prepare_csaw.py` and `audit_data.py` are preserved unchanged under `tools/provided/`. The adapter directly reuses the grayscale loader and filename-matching functions, and the audit retains its8-connectivity and tiny<11px definitions. Changes: ZIP streaming, cohort-aware indexing, original-stem NPY output,0/1 mask encoding, strict failure on missing/ambiguous data, full roundtrip/hash checks, and registered-fold manifests.

With the original source ZIP and the supplied snapshot, rebuild into a **new nonexistent output folder**:

```bash
python CSAW-S-prepared/tools/prepare_csaw.py --archive CSAW-S.zip --source-audit CSAW-S-prepared/source_inventory.json --splits-dir CSAW-S-prepared/registered_splits --out-root CSAW-S-prepared-new
python CSAW-S-prepared-new/tools/audit_data.py --data-root CSAW-S-prepared-new
python CSAW-S-prepared-new/tools/finalize_dataset.py --data-root CSAW-S-prepared-new --zip CSAW-S-prepared-new.zip
```

Preparation never overwrites existing outputs. All data stay local; this package has not been uploaded to GitHub or sent to other people.
