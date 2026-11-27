"""NPY adaptation of the supplied CSAW audit: hashes, geometry, binary masks,8CC.

Uses the supplied TINY/EIGHT definitions; unlike the original, missing masks
cannot result in a passing report. Audits references without model evaluation.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import time

import numpy as np
from scipy import ndimage

from common import digest, member_module, pixel_digest, read_csv, read_json, safe_file, write_csv, write_json


def load(path):
    # Adapted from supplied audit_data.load; binary NPY instead of PIL-only PNG.
    value=np.load(path,allow_pickle=False,mmap_mode="r")
    if value.ndim!=2 or value.dtype!=np.uint8:
        raise ValueError("Expected2D uint8 NPY: "+str(path))
    return value


def validate_rows(rows):
    groups=defaultdict(set)
    images=defaultdict(set)
    ids=set()
    paths=set()
    for r in rows:
        if r["case_id"] in ids or r["image"] in paths:
            raise ValueError("Duplicate case/image inside benchmark manifest")
        ids.add(r["case_id"])
        paths.add(r["image"])
        if not r.get("mask"):
            raise ValueError("Missing reference; never treated as empty")
        if r["split"] not in {"train","dev","test"} or r["label_status"]!="unknown":
            raise ValueError("Unexpected role or automatic label promotion")
        groups[r["group_id"]].add(r["split"])
        images[r["image_sha256"]].add(r["split"])
    if any(len(s)>1 for s in groups.values()) or any(len(s)>1 for s in images.values()):
        raise ValueError("Group or exact-image leakage across benchmark roles")


def audit(root):
    root=Path(root)
    supplied=member_module("audit_data")
    start=time.time()
    inventory=read_csv(root/"inventory.csv")
    provenance=read_json(root/"provenance.json")
    if len(inventory)!=702 or Counter(r["kind"] for r in inventory)!={"image":338,"mask":364}:
        raise ValueError("Incomplete payload inventory")
    unique_paths={r["relative_path"] for r in inventory}
    if len(unique_paths)!=702 or {p.relative_to(root).as_posix() for p in root.rglob("*.npy")}!=unique_paths:
        raise ValueError("Missing, duplicate, or unlisted arrays")
    index={r["relative_path"]:r for r in inventory}
    images={(r["cohort"],r["case_id"]):r for r in inventory if r["kind"]=="image"}
    masks=[]
    numeric={}
    for number,row in enumerate(inventory,1):
        path=safe_file(root,row["relative_path"])
        if not path.is_file() or digest(path)!=row["sha256"]:
            raise ValueError("Missing/corrupt array: "+row["relative_path"])
        value=load(path)
        if list(value.shape)!=[int(row["height"]),int(row["width"])]:
            raise ValueError("Shape mismatch")
        if pixel_digest(value)!=row["pixel_sha256"]:
            raise ValueError("Decoded NPY pixels differ from the source-derived expected array")
        if row["kind"]=="mask":
            image=images[(row["cohort"],row["case_id"])]
            if (row["height"],row["width"])!=(image["height"],image["width"]):
                raise ValueError("Image/mask shape mismatch")
            if not set(np.unique(value)).issubset({0,1}):
                raise ValueError("Mask is not binary0/1")
            fg=int(np.count_nonzero(value))
            if fg!=int(row["foreground_pixels"]):
                raise ValueError("Reference foreground count changed")
            labels,n=ndimage.label(value,structure=supplied.EIGHT)
            sizes=np.bincount(labels.ravel())[1:] if n else np.array([],dtype=int)
            result=dict(cohort=row["cohort"],case_id=row["case_id"],annotator=row["annotator"],
                        benchmark_eligibility=row["benchmark_eligibility"],status="OK",height=int(row["height"]),width=int(row["width"]),
                        dtype="uint8",fg_pixels=fg,components=int(n),tiny_components=int((sizes<supplied.TINY).sum()),
                        regular_components=int((sizes>=supplied.TINY).sum()),largest_component=int(sizes.max()) if n else 0,empty_mask=int(fg==0))
            masks.append(result)
            numeric[row["relative_path"]]=result
            del labels,sizes
        del value
        if number%50==0 or number==len(inventory):
            print(f"Audited {number}/{len(inventory)} arrays; {time.time()-start:.0f}s",flush=True)
    fold_summaries=[]
    registered=root/"registered_splits"
    expert_ids={r["image_id"] for r in read_csv(registered/"expert_evaluation.csv")}
    eligible={r["image_id"] for r in read_csv(registered/"development.csv")}
    for fold in range(1,6):
        base=read_csv(root/"manifests"/f"fold_{fold}.csv")
        train=read_csv(registered/f"fold_{fold}/train.csv")
        dev=read_csv(registered/f"fold_{fold}/validation.csv")
        expected={r["image_id"]:("train",r["group_id"]) for r in train}|{r["image_id"]:("dev",r["group_id"]) for r in dev}
        if set(expected)!=eligible or len(base)!=237:
            raise ValueError("Published fold membership changed")
        for annotator in (None,"annotator_1","annotator_2"):
            path=root/"manifests"/(f"fold_{fold}.csv" if annotator is None else f"fold_{fold}_expert_{annotator}.csv")
            rows=read_csv(path)
            validate_rows(rows)
            if {r["case_id"] for r in rows if r["split"]!="test"}!=eligible:
                raise ValueError("Non-benchmark images entered fold")
            test={r["case_id"] for r in rows if r["split"]=="test"}
            if test!=(expert_ids if annotator else set()):
                raise ValueError("Expert cohort changed")
            for row in rows:
                if row["split"]!="test" and expected[row["case_id"]]!=(row["split"],row["group_id"]):
                    raise ValueError("Patient/group or fold role changed")
                for field in ("image","mask"):
                    recorded=index.get(row[field])
                    if recorded is None or recorded["sha256"]!=row[field+"_sha256"]:
                        raise ValueError("Manifest points to absent or mismatched array")
                if annotator and row["split"]=="test" and index[row["mask"]]["annotator"]!=annotator:
                    raise ValueError("Expert annotator masks mixed")
            fold_summaries.append(dict(fold=fold,reference=annotator or "development",images=len(rows),groups=len({r["group_id"] for r in rows}),
                                       train=sum(r["split"]=="train" for r in rows),dev=sum(r["split"]=="dev" for r in rows),test=sum(r["split"]=="test" for r in rows)))
    for annotator in ("annotator_1","annotator_2"):
        rows=read_csv(root/"manifests"/f"expert_{annotator}_only.csv")
        validate_rows(rows)
        if len(rows)!=26 or {r["case_id"] for r in rows}!=expert_ids:
            raise ValueError("Expert-only manifest mismatch")
    write_csv(root/"verification"/"audit_per_reference.csv",masks)
    write_csv(root/"verification"/"audit_manifests.csv",fold_summaries)
    totals=[]
    for cohort,annotator in sorted({(r["cohort"],r["annotator"]) for r in masks}):
        sel=[r for r in masks if (r["cohort"],r["annotator"])==(cohort,annotator)]
        totals.append(dict(cohort=cohort,annotator=annotator,reference_images=len(sel),foreground_pixels=sum(r["fg_pixels"] for r in sel),
                           components=sum(r["components"] for r in sel),tiny_components=sum(r["tiny_components"] for r in sel),
                           regular_components=sum(r["regular_components"] for r in sel),reference_empty=sum(r["empty_mask"] for r in sel)))
    summary=dict(status="passed",images=338,masks=364,arrays_verified=702,source_rule_pixel_roundtrips=provenance["source_roundtrip_verified_arrays"],
                 manifest_count=17,registered_development_images=237,extra_source_development_images=75,
                 source_archive_sha256=provenance["source_archive_sha256"],normalization_applied=False,resizing_applied=False,
                 mask_encoding="uint8{0,1}",image_encoding="raw uint8",label_status="unknown; not promoted by structural conversion audit",
                 findings=provenance["warnings"],reference_statistics=totals,all_shapes_hashes_and_pixels_passed=True,
                 published_split_membership_preserved=True,benchmark_group_and_exact_image_separation_passed=True,
                 seconds=time.time()-start)
    write_json(root/"verification"/"audit_summary.json",summary)
    lines=["# CSAW-S prepared-array audit","","**PASS**:338 images,364 masks,702 arrays;17 manifests.","",
           "Every exported array passed source-rule pixel roundtrip, file/pixel hash, dtype and geometry checks. All published benchmark partitions and annotator references are preserved.","",
           "| Cohort | Source annotator | Reference images | Foreground pixels |8CC components | Tiny<11px | Empty references |",
           "|---|---|---:|---:|---:|---:|---:|"]
    lines += [f"|{r['cohort']}|{r['annotator']}|{r['reference_images']}|{r['foreground_pixels']}|{r['components']}|{r['tiny_components']}|{r['reference_empty']}|" for r in totals]
    lines += ["","The one antialiased expert reference uses the documented source foreground>0 policy. The75 extra source-development images are excluded from benchmark manifests. Labels remain unknown until organizer reference approval; this audit does not certify clinical completeness."]
    (root/"verification"/"audit_summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
    print("PASS: all arrays, references and17 manifests verified.",flush=True)
    return summary


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root",required=True,type=Path)
    audit(ap.parse_args().data_root)


if __name__=="__main__":
    main()
