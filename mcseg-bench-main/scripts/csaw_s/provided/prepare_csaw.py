"""Prepare CSAW-S images + calcification masks with the exact filenames the repo split CSVs expect.

The repo lists (splits/csaw_s/*.csv) name files like 009_0.png. The raw Zenodo download keeps
images and one mask PER CLASS in nested folders (e.g. .../009/009_0.png and
.../009/009_0_calcifications.png). This script finds them, keeps only the calcification mask,
and writes a flat layout:

    <out-root>/images/<image_filename>    raw image, untouched pixel values (no resize/normalize)
    <out-root>/masks/<mask_filename>      binary 0/255 calcification mask, same size

Run it twice:

  # 1) development pool (covers every fold's train/validation images)
  python dataprep/prepare_csaw.py --ids-csv splits/csaw_s/development.csv \
      --images-root /path/CsawS/anonymized_dataset --masks-root /path/CsawS/anonymized_dataset \
      --out-root data/csaw

  # 2) expert test set, once per annotator, into SEPARATE output roots
  python dataprep/prepare_csaw.py --ids-csv splits/csaw_s/expert_evaluation.csv \
      --images-root /path/CsawS/test_data/anonymized_dataset --masks-root /path/CsawS/test_data/annotator_1 \
      --out-root data/csaw_expert_A --manifest-out data/csaw_expert_A/expert_A.csv

Folder names above are examples: point --images-root / --masks-root at wherever the files are.
Missing masks are reported, never silently treated as empty.
"""
import argparse
import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from mcbench.io import sha, manifest as validate_manifest
except ImportError:
    import hashlib

    def sha(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()

    validate_manifest = None

IMAGE_EXTS = (".png", ".tif", ".tiff", ".jpg", ".jpeg")


def index_tree(root):
    idx = defaultdict(list)
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            idx[p.stem.lower()].append(p)
    return idx


def pick(idx, stem, what, cid, problems):
    hits = idx.get(stem.lower(), [])
    if not hits:
        problems.append(f"{cid}: {what} not found (looked for '{stem}.*')")
        return None
    if len(hits) > 1:
        problems.append(f"{cid}: {what} ambiguous, {len(hits)} matches: {[str(h) for h in hits[:3]]}")
        return None
    return hits[0]


def load_gray(path):
    with Image.open(path) as im:
        a = np.asarray(im).copy()
    if a.ndim == 3:
        if a.shape[2] == 4:
            a = a[..., :3]
        if not (np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 0], a[..., 2])):
            raise ValueError("color image with unequal channels")
        a = a[..., 0]
    if a.ndim != 2:
        raise ValueError(f"unexpected shape {a.shape}")
    return a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids-csv", required=True, type=Path, help="repo split list (needs image_id, group_id)")
    ap.add_argument("--images-root", required=True, type=Path)
    ap.add_argument("--masks-root", required=True, type=Path)
    ap.add_argument("--out-root", required=True, type=Path)
    ap.add_argument("--mask-suffix", default="_calcifications",
                    help="raw mask name = <image_id><suffix>.<ext> (default _calcifications)")
    ap.add_argument("--manifest-out", type=Path,
                    help="optional: also write a test-only manifest (use for the expert sets)")
    ap.add_argument("--label-status", default="unknown",
                    choices=("dense_verified", "contour_positive", "unknown"),
                    help="label_status for --manifest-out rows; keep 'unknown' until the lead approves")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    with open(args.ids_csv, encoding="utf-8-sig", newline="") as f:
        src = list(csv.DictReader(f))  # ids stay strings -> leading zeros preserved
    print(f"Indexing {args.images_root} ...")
    img_idx = index_tree(args.images_root)
    mask_idx = img_idx if args.masks_root.resolve() == args.images_root.resolve() else index_tree(args.masks_root)

    (args.out_root / "images").mkdir(parents=True, exist_ok=True)
    (args.out_root / "masks").mkdir(parents=True, exist_ok=True)
    problems, report, rows, mask_values_seen = [], [], [], set()

    for r in src:
        cid = r["image_id"].strip()
        img_name = (r.get("image_filename") or f"{cid}.png").strip()
        mask_name = (r.get("mask_filename") or f"{cid}.png").strip()
        src_img = pick(img_idx, cid, "image", cid, problems)
        src_mask = pick(mask_idx, cid + args.mask_suffix, "mask", cid, problems)
        rec = dict(case_id=cid, group_id=r.get("group_id", ""),
                   src_image=str(src_img or ""), src_mask=str(src_mask or ""))
        if src_img is None or src_mask is None:
            rec["error"] = "missing_or_ambiguous"
            report.append(rec)
            continue
        try:
            img = load_gray(src_img)
            raw_mask = load_gray(src_mask)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{cid}: unreadable ({e})")
            rec["error"] = "unreadable"
            report.append(rec)
            continue
        if img.shape != raw_mask.shape:
            problems.append(f"{cid}: image {img.shape} vs mask {raw_mask.shape} size mismatch")
            rec["error"] = "shape_mismatch"
            report.append(rec)
            continue

        vals = np.unique(raw_mask)
        mask_values_seen.update(int(v) for v in vals[:20])
        if len(vals) > 2:
            problems.append(f"{cid}: raw mask has {len(vals)} distinct values (binarized with >0); check")
        mask = ((raw_mask > 0) * 255).astype(np.uint8)

        out_img = args.out_root / "images" / img_name
        out_mask = args.out_root / "masks" / mask_name
        if not args.overwrite and (out_img.exists() or out_mask.exists()):
            sys.exit(f"Refusing to overwrite {out_img}; use --overwrite")
        # Keep the original image bytes when it is already a 2D grayscale PNG with the same name format.
        with Image.open(src_img) as im:
            already_gray_png = src_img.suffix.lower() == ".png" and im.mode in ("L", "I;16", "I")
        if already_gray_png and out_img.suffix.lower() == ".png":
            shutil.copy2(src_img, out_img)
        else:
            Image.fromarray(img).save(out_img)
        Image.fromarray(mask).save(out_mask)

        rec.update(height=img.shape[0], width=img.shape[1], dtype=str(img.dtype),
                   min=int(img.min()), max=int(img.max()), fg_pixels=int((mask > 0).sum()),
                   raw_mask_values=" ".join(str(int(v)) for v in vals[:5]))
        report.append(rec)
        rows.append(dict(case_id=cid, group_id=r.get("group_id", ""), split="test",
                         image=f"images/{img_name}", mask=f"masks/{mask_name}",
                         label_status=args.label_status, image_sha256=sha(out_img), mask_sha256=sha(out_mask)))

    tag = args.ids_csv.stem
    fields = sorted({k for x in report for k in x}, key=lambda k: (k != "case_id", k))
    with open(args.out_root / f"{tag}_prep_report.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(report)
    (args.out_root / f"{tag}_prep_summary.json").write_text(json.dumps(dict(
        ids_csv=str(args.ids_csv), expected=len(src), written=len(rows), mask_suffix=args.mask_suffix,
        raw_mask_values_seen=sorted(mask_values_seen), problems=problems), indent=2) + "\n")

    if args.manifest_out and rows:
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.manifest_out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        if validate_manifest:
            validate_manifest(args.manifest_out, args.out_root, check_files=True)
        print(f"Manifest: {args.manifest_out}")

    print(f"Wrote {len(rows)}/{len(src)} image+mask pairs to {args.out_root}")
    if problems:
        print(f"{len(problems)} problem(s):")
        for p in problems[:50]:
            print("  -", p)
    else:
        print("No problems found.")


if __name__ == "__main__":
    main()
