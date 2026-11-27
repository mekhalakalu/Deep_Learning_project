"""Audit a prepared dataset described by an mcseg-bench manifest.

Checks every row:
  - image and mask files exist and are readable 2D grayscale
  - image and mask have the same height x width
  - mask is strictly binary (0/1 or 0/255)
  - label_status agrees with mask content (assumed_empty -> empty, contour_positive -> non-empty)
  - no patient/group appears in more than one split
And counts, per image, MC pixels and 8-connected MC components, split into
tiny (< 11 px) and regular (>= 11 px), matching the repo protocol.

Outputs (in --out):  audit_per_image.csv, audit_summary.json, audit_summary.md

Example
  python dataprep/audit_data.py --manifest data/fold1.csv --data-root data/csaw --out reports/fold1
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

TINY = 11
EIGHT = np.ones((3, 3), dtype=int)


def load(path):
    with Image.open(path) as im:
        a = np.asarray(im).copy()
    if a.ndim != 2:
        raise ValueError(f"not 2D grayscale (shape {a.shape})")
    return a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    with open(args.manifest, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    args.out.mkdir(parents=True, exist_ok=True)

    per, problems = [], []
    group_splits = defaultdict(set)
    for r in rows:
        cid = r["case_id"]
        group_splits[r["group_id"]].add(r["split"])
        rec = dict(case_id=cid, group_id=r["group_id"], split=r["split"], label_status=r["label_status"])
        ip, mp = args.data_root / r["image"], args.data_root / r["mask"]
        try:
            img = load(ip)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{cid}: image problem: {e}")
            rec["status"] = "FAIL_image"
            per.append(rec)
            continue
        rec.update(height=img.shape[0], width=img.shape[1], dtype=str(img.dtype),
                   img_min=int(img.min()), img_max=int(img.max()))
        if not r.get("mask"):
            rec["status"] = "no_mask"
            per.append(rec)
            continue
        try:
            m = load(mp)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{cid}: mask problem: {e}")
            rec["status"] = "FAIL_mask"
            per.append(rec)
            continue
        status = "OK"
        if m.shape != img.shape:
            problems.append(f"{cid}: size mismatch image {img.shape} vs mask {m.shape}")
            status = "FAIL_shape"
        vals = set(np.unique(m).tolist())
        if not (vals <= {0, 1} or vals <= {0, 255}):
            problems.append(f"{cid}: mask not binary, values {sorted(vals)[:6]}")
            status = "FAIL_binary"
        fg = m > 0
        lab, n = ndimage.label(fg, structure=EIGHT)
        sizes = np.bincount(lab.ravel())[1:] if n else np.array([], dtype=int)
        tiny = int((sizes < TINY).sum())
        if r["label_status"] == "assumed_empty" and fg.any():
            problems.append(f"{cid}: assumed_empty but mask has {int(fg.sum())} foreground px")
            status = "FAIL_label"
        if r["label_status"] == "contour_positive" and not fg.any():
            problems.append(f"{cid}: contour_positive but mask is empty")
            status = "FAIL_label"
        rec.update(status=status, fg_pixels=int(fg.sum()), components=int(n), tiny_components=tiny,
                   regular_components=int(n - tiny), largest_component=int(sizes.max()) if n else 0,
                   empty_mask=int(not fg.any()))
        per.append(rec)

    for g, s in group_splits.items():
        if len(s) > 1:
            problems.append(f"group {g} appears in several splits {sorted(s)} (patient leakage)")

    fields = ["case_id", "group_id", "split", "label_status", "status", "height", "width", "dtype",
              "img_min", "img_max", "fg_pixels", "components", "tiny_components", "regular_components",
              "largest_component", "empty_mask"]
    with open(args.out / "audit_per_image.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(per)

    summary = {}
    for split in sorted({r["split"] for r in per}):
        sel = [r for r in per if r["split"] == split and "components" in r]
        allsel = [r for r in per if r["split"] == split]
        if not allsel:
            continue
        hs = [r["height"] for r in allsel if "height" in r]
        ws = [r["width"] for r in allsel if "width" in r]
        summary[split] = dict(
            images=len(allsel), groups=len({r["group_id"] for r in allsel}),
            failed=sum(1 for r in allsel if not str(r.get("status", "")).startswith("OK")),
            empty_masks=sum(r["empty_mask"] for r in sel),
            images_with_mc=sum(1 for r in sel if not r["empty_mask"]),
            mc_components=sum(r["components"] for r in sel),
            tiny_components=sum(r["tiny_components"] for r in sel),
            regular_components=sum(r["regular_components"] for r in sel),
            height_range=[min(hs), max(hs)] if hs else None, width_range=[min(ws), max(ws)] if ws else None,
            dtypes=sorted({r["dtype"] for r in allsel if "dtype" in r}))
    out = dict(manifest=str(args.manifest), rows=len(rows), passed=not problems, splits=summary, problems=problems)
    (args.out / "audit_summary.json").write_text(json.dumps(out, indent=2) + "\n")

    lines = [f"# Data audit: `{args.manifest.name}`", "", f"**Result: {'PASS' if not problems else 'ISSUES FOUND'}** "
             f"({len(rows)} rows, {len(problems)} problems)", "",
             "| Split | Images | Groups | Failed | With MC | Empty | MC comps | Tiny (<11px) | Regular | H range | W range | dtype |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, d in summary.items():
        lines.append(f"| {s} | {d['images']} | {d['groups']} | {d['failed']} | {d['images_with_mc']} | {d['empty_masks']} | "
                     f"{d['mc_components']} | {d['tiny_components']} | {d['regular_components']} | "
                     f"{d['height_range']} | {d['width_range']} | {', '.join(d['dtypes'])} |")
    if problems:
        lines += ["", "## Problems", ""] + [f"- {p}" for p in problems[:200]]
    (args.out / "audit_summary.md").write_text("\n".join(lines) + "\n")

    print("\n".join(lines[:4 + len(summary) + 2]))
    print(f"\nReports written to {args.out}")
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
