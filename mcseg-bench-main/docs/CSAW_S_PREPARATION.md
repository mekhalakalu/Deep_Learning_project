# CSAW-S: calcification-only NumPy preparation

Run from the repository root with Python 3.10+ and the original, locally obtained CSAW-S ZIP. The scripts adapt the member-provided preprocessing; unchanged originals are in `scripts/csaw_s/provided/`. No medical images, masks, private manifests, source inventories, or dataset archives are included in Git.

## Prepare and verify

```bash
python -m pip install -r requirements.txt
python scripts/csaw_s/prepare_csaw.py --archive /path/to/CSAW-S.zip --out-root data/CSAW-S-prepared
python scripts/csaw_s/audit_data.py --data-root data/CSAW-S-prepared
python scripts/csaw_s/finalize_dataset.py --data-root data/CSAW-S-prepared --zip data/CSAW-S-prepared.zip
python scripts/csaw_s/verify_integrity.py --data-root data/CSAW-S-prepared
```

Use a new output folder; existing datasets/archives are never overwritten. Omit `--zip` to create only the README and checksum manifest. The ZIP contains the prepared folder, rebuild tools, provenance, private source inventory, and audit reports. Keep its distribution within the group's authorized data access.

The converter scans the ZIP locally, checks source coverage and reference presence, and reads the registered lists in `splits/csaw_s`. It does not require an organizer's pre-existing private inventory. Optionally supply `--source-audit /path/to/source_inventory.json` to bind a rebuild to a prior source snapshot; a source SHA-256 mismatch fails. An archive with different layout/counts fails for inspection rather than silently changing benchmark membership. Allow approximately 10 GB for the output arrays plus space for the ZIP and original archive.

## Exact output policy

- **338 real images:** 312 source-development images and 26 expert images.
- **364 masks:** 312 development references and 26 references from each expert annotator.
- Only source files ending in **`_calcifications.png`** are used as labels. Masses and other lesion masks are excluded. This preserves the source calcification class; it does not establish a new micro/macro size-based clinical class.
- Image arrays are native-resolution **raw uint8**, with no resizing, normalization, enhancement, generated lesions, or inference.
- Masks are **uint8 {0,1}**, using source intensity **>0** as foreground. This also preserves antialiased source foreground; the audit records nonbinary source masks.
- Original filename stems and leading zeros are retained. Only `.png` changes to `.npy`. Development/expert and expert annotators have separate directories because source names overlap.
- Missing or ambiguous references fail. An explicitly present empty calcification mask is retained as an empty reference; its clinical completeness still follows the source/reference policy.

```text
CSAW-S-prepared/
  development/images/<original_stem>.npy
  development/masks/<original_stem>_calcifications.npy
  expert/images/<original_stem>.npy
  expert/masks/annotator_1/<original_stem>_calcifications.npy
  expert/masks/annotator_2/<original_stem>_calcifications.npy
  manifests/fold_1.csv ... fold_5.csv
  manifests/fold_1_expert_annotator_1.csv ... fold_5_expert_annotator_1.csv
  manifests/fold_1_expert_annotator_2.csv ... fold_5_expert_annotator_2.csv
  manifests/expert_annotator_1_only.csv
  manifests/expert_annotator_2_only.csv
  registered_splits/
  verification/
  tools/
  inventory.csv
  source_inventory.json
  provenance.json
  checksums.sha256
```

## Use the registered benchmark membership

Only the **237 registered development images** enter the folds. The other 75 source-development images are included for source completeness and excluded from benchmark manifests; do not build training lists by globbing image folders. Train/dev image counts remain 193/44, 185/52, 194/43, 189/48, and 187/50. The 26 expert images remain test-only, scored separately against each annotator. Group and exact-image leakage checks run before manifest export.

The 17 manifests use paths relative to the prepared dataset root. They retain **`label_status=unknown`**. A successful structural audit does not certify clinically complete references. The organizer must approve the reference policy and create a separate working manifest with the appropriate status before the strict baseline trainer/calibrator accepts it. Freeze the full train/dev/test manifest before training and calibration. Keep original generated manifests for provenance.

## Load arrays and normalize once

```python
from pathlib import Path
import numpy as np

root = Path("data/CSAW-S-prepared")
image = np.load(root / "development/images/009_0.npy", allow_pickle=False, mmap_mode="r")
mask = np.load(root / "development/masks/009_0_calcifications.npy", allow_pickle=False, mmap_mode="r")
```

The baseline already reads `.npy` and applies its canonical p1/p99.5 normalization over positive input intensities to each full image before patch extraction. Supply these raw arrays directly; do not pre-normalize them again. See [baseline settings](BASELINE_SETTINGS.md) and [training/evaluation commands](STUDENT_QUICKSTART.md).

The full audit checks all 702 arrays, shape/dtype, binary masks, foreground preservation, file/pixel hashes, all 17 manifests, fold membership, and expert-reference separation. It counts 8-connected components with tiny defined as fewer than 11 pixels. Running it again rewrites audit reports; do so before finalizing checksums or use a working copy of a finalized delivery.
