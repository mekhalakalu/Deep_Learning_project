"""Adapt Akshay's supplied CSAW preparation to a complete ZIP-to-NPY export.

Reuses the supplied load_gray() and pick() functions directly. The original
scripts are preserved byte-for-byte in tools/provided in the delivered dataset.
No normalization, resizing, augmentation, or clinical label promotion occurs.
"""
import argparse
from collections import defaultdict, Counter
import datetime
import io
from pathlib import Path, PurePosixPath
import re
import shutil
import time
import zipfile

import numpy as np

from common import FIELDS, HERE, digest, member_module, pixel_digest, read_csv, read_json, save_array, write_csv, write_json


def validate_source(archive, assessment, splits):
    print("Verifying source archive SHA256...", flush=True)
    if digest(archive) != assessment["archive_sha256"]:
        raise ValueError("Original ZIP differs from the recorded source audit")
    records = assessment["per_image"]
    pools = Counter(r["pool"] for r in records)
    if pools != {"anonymized_dataset":312, "test_data/anonymized_dataset":26}:
        raise ValueError("Expected312 development-source and26 expert images")
    registry = {r["image_id"]:r for r in read_csv(splits/"development.csv")}
    experts = {r["image_id"]:r for r in read_csv(splits/"expert_evaluation.csv")}
    excluded = {r["image_id"]:r for r in read_csv(splits/"excluded_expert_linked.csv")}
    if len(registry)!=237 or len(experts)!=26 or len(excluded)!=15:
        raise ValueError("Unexpected published cohort size")
    if registry.keys() & experts.keys() or registry.keys() & excluded.keys():
        raise ValueError("Registered case ID overlap")
    development = {r["image_id"]:r for r in records if r["pool"]=="anonymized_dataset"}
    expert = {r["image_id"]:r for r in records if r["pool"].startswith("test_data")}
    if not registry.keys() <= development.keys() or experts.keys()!=expert.keys():
        raise ValueError("Source and registered cohort membership differ")
    if {r["decoded_pixel_sha256"] for k,r in development.items() if k in registry} & {r["decoded_pixel_sha256"] for r in expert.values()}:
        raise ValueError("An exact image duplicate would cross benchmark development/expert roles")
    return records, registry, experts, excluded


def member_index(zip_handle):
    """Cohort-aware adaptation of the supplied recursive stem index."""
    index = defaultdict(lambda:defaultdict(list))
    names = zip_handle.namelist()
    if len(names)!=len(set(names)):
        raise ValueError("Duplicate ZIP entries")
    for name in names:
        p = PurePosixPath(name)
        if p.suffix.lower() != ".png":
            continue
        # Namespace includes source pool/annotator folder;20 image stems collide.
        marker = "/CsawS/"
        if marker not in name:
            continue
        suffix = name.split(marker,1)[1]
        if suffix.startswith("test_data/"):
            namespace = "/".join(suffix.split("/")[:2])
        else:
            namespace = suffix.split("/",1)[0]
        index[namespace][p.stem.lower()].append(name)
    return index


def preflight(zip_handle, records, supplied):
    index = member_index(zip_handle)
    problems = []
    expected = set()
    for row in records:
        cid = row["image_id"]
        namespace = row["pool"]
        found = supplied.pick(index[namespace],cid,"image",cid,problems)
        if found != row["image_path_in_archive"]:
            problems.append("Source image path does not match recorded lineage")
        expected.add(row["image_path_in_archive"])
        required = {"training_nonexpert"} if namespace=="anonymized_dataset" else {"annotator_1","annotator_2"}
        if set(row["calcification_masks"])!=required:
            problems.append("Missing or unexpected calcification annotator")
        for annotator,mask in row["calcification_masks"].items():
            mask_ns = namespace if annotator=="training_nonexpert" else "test_data/"+annotator
            found = supplied.pick(index[mask_ns],cid+"_calcifications","calcification mask",cid,problems)
            if found != mask["path_in_archive"]:
                problems.append("Source mask path does not match recorded calcification lineage")
    actual = {name for ns,table in index.items() if ns in {"anonymized_dataset","test_data/anonymized_dataset"}
              for stem,hits in table.items() if re.fullmatch(r"\d+_\d+",stem) for name in hits}
    if actual!=expected:
        problems.append("Source audit does not cover exactly all bare image filenames in the ZIP")
    if problems:
        raise ValueError("Source preflight failed: "+"; ".join(problems[:15]))


def manifest_row(cid, group, role, image, mask):
    return dict(case_id=cid,group_id=group,split=role,image=image["relative_path"],mask=mask["relative_path"],
                label_status="unknown",image_sha256=image["sha256"],mask_sha256=mask["sha256"])


def write_manifests(root, splits, arrays, registry, experts):
    fold_summary = []
    for fold in range(1,6):
        train,dev = read_csv(splits/f"fold_{fold}/train.csv"),read_csv(splits/f"fold_{fold}/validation.csv")
        if {r["group_id"] for r in train} & {r["group_id"] for r in dev}:
            raise ValueError("Patient/group overlap")
        if {r["image_id"] for r in train+dev}!=set(registry):
            raise ValueError("Fold does not preserve registered development membership")
        base = []
        for role,rows in (("train",train),("dev",dev)):
            for r in rows:
                cid=r["image_id"]
                base.append(manifest_row(cid,r["group_id"],role,arrays[("development",cid,"image")],arrays[("development",cid,"training_nonexpert")]))
        write_csv(root/"manifests"/f"fold_{fold}.csv",base,FIELDS)
        for annotator in ("annotator_1","annotator_2"):
            test=[manifest_row(cid,r["group_id"],"test",arrays[("expert",cid,"image")],arrays[("expert",cid,annotator)]) for cid,r in experts.items()]
            combined = base+test
            if len({r["case_id"] for r in combined})!=len(combined):
                raise ValueError("Case IDs collide inside benchmark manifest")
            role_groups = defaultdict(set)
            role_images = defaultdict(set)
            for r in combined:
                role_groups[r["group_id"]].add(r["split"])
                role_images[r["image_sha256"]].add(r["split"])
            if any(len(s)>1 for s in role_groups.values()) or any(len(s)>1 for s in role_images.values()):
                raise ValueError("Group or exact-image leakage in benchmark manifest")
            write_csv(root/"manifests"/f"fold_{fold}_expert_{annotator}.csv",combined,FIELDS)
            if fold==1:
                write_csv(root/"manifests"/f"expert_{annotator}_only.csv",test,FIELDS)
        fold_summary.append(dict(fold=fold,train=len(train),dev=len(dev),expert_images=len(experts)))
    return fold_summary


def prepare(args):
    start=time.time()
    if args.out_root.exists():
        raise FileExistsError("Output already exists; refusing overwrite: "+str(args.out_root))
    supplied=member_module("prepare_csaw")
    if args.source_audit:
        assessment=read_json(args.source_audit)
    else:
        from source_inventory import scan_archive
        assessment=scan_archive(args.archive)
    records,registry,experts,excluded=validate_source(args.archive,assessment,args.splits_dir)
    with zipfile.ZipFile(args.archive) as source:
        preflight(source,records,supplied)
    output=args.out_root
    output.mkdir(parents=True,exist_ok=False)
    inventory=[]
    arrays={}
    warnings=[]
    data_bytes=0
    with zipfile.ZipFile(args.archive) as source:
        for position,row in enumerate(records,1):
            cid=row["image_id"]
            cohort="development" if row["pool"]=="anonymized_dataset" else "expert"
            eligibility = "expert_test_reference" if cohort=="expert" else "registered_development" if cid in registry else "excluded_expert_linked" if cid in excluded else "outside_registered_development"
            png=source.read(row["image_path_in_archive"])
            import hashlib
            if hashlib.sha256(png).hexdigest()!=row["png_sha256"]:
                raise ValueError("Source PNG hash changed")
            image=supplied.load_gray(io.BytesIO(png))
            old_audit_digest=hashlib.sha256(str((row["mode"],list(image.shape))).encode("ascii")+image.tobytes()).hexdigest()
            if image.dtype!=np.uint8 or list(image.shape)!=row["shape_hw"] or old_audit_digest!=row["decoded_pixel_sha256"]:
                raise ValueError("Original decoded image differs from recorded lineage")
            image_path=f"{cohort}/images/{PurePosixPath(row['image_path_in_archive']).stem}.npy"
            info=save_array(output,image_path,image)
            entry=dict(cohort=cohort,case_id=cid,source_group_id=row["patient_folder"],kind="image",annotator="",
                       benchmark_eligibility=eligibility,relative_path=image_path,source_archive_path=row["image_path_in_archive"],
                       source_png_sha256=row["png_sha256"],**info,foreground_pixels="",raw_mask_unique_values="",source_pixel_roundtrip_exact=True)
            inventory.append(entry)
            arrays[(cohort,cid,"image")]=entry
            data_bytes+=info["bytes"]
            for annotator,original in row["calcification_masks"].items():
                png=source.read(original["path_in_archive"])
                if hashlib.sha256(png).hexdigest()!=original["sha256"]:
                    raise ValueError("Source calcification mask hash changed")
                mask=supplied.load_gray(io.BytesIO(png))
                if mask.shape!=image.shape or mask.dtype!=np.uint8:
                    raise ValueError("Source image/mask alignment or dtype differs")
                values=np.unique(mask).tolist()
                if values!=original["values"] or int(np.count_nonzero(mask))!=original["foreground_pixels"]:
                    raise ValueError("Source reference policy differs from recorded audit")
                binary=(mask>0).astype(np.uint8)  # Same foreground rule as supplied code; encoding0/1 instead of0/255.
                if not original["strict_binary_0_255"]:
                    warnings.append(dict(cohort=cohort,case_id=cid,annotator=annotator,reason="Source has intermediate grayscale values; foreground>0 retained",source_unique_values=len(values)))
                prefix=f"{cohort}/masks"+(f"/{annotator}" if cohort=="expert" else "")
                relative=f"{prefix}/{PurePosixPath(original['path_in_archive']).stem}.npy"
                info=save_array(output,relative,binary)
                entry=dict(cohort=cohort,case_id=cid,source_group_id=row["patient_folder"],kind="mask",annotator=annotator,
                           benchmark_eligibility=eligibility,relative_path=relative,source_archive_path=original["path_in_archive"],
                           source_png_sha256=original["sha256"],**info,foreground_pixels=int(binary.sum()),
                           raw_mask_unique_values=" ".join(map(str,values)),source_pixel_roundtrip_exact=True)
                inventory.append(entry)
                arrays[(cohort,cid,annotator)]=entry
                data_bytes+=info["bytes"]
            if position%20==0 or position==len(records):
                print(f"Converted {position}/{len(records)} images and references; {len(inventory)} arrays; {data_bytes/1024**3:.2f} GiB; {time.time()-start:.0f}s",flush=True)
    if len(inventory)!=702 or sum(r["kind"]=="image" for r in inventory)!=338:
        raise ValueError("Incomplete array payload")
    write_csv(output/"inventory.csv",inventory)
    folds=write_manifests(output,args.splits_dir,arrays,registry,experts)
    for p in args.splits_dir.rglob("*"):
        if p.is_file():
            dest=output/"registered_splits"/p.relative_to(args.splits_dir)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,dest)
    metadata_path=args.splits_dir/"benchmark_metadata.json"
    if not metadata_path.exists():
        metadata_path=args.splits_dir.parent/"metadata.json"
    metadata=read_json(metadata_path)
    write_json(output/"registered_splits"/"benchmark_metadata.json",metadata)
    tools=output/"tools"
    shutil.copytree(HERE,tools,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    provenance=dict(created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_archive_name=args.archive.name,
                    source_archive_sha256=assessment["archive_sha256"],source_archive_bytes=args.archive.stat().st_size,
                    source_audit_sha256=digest(args.source_audit) if args.source_audit else None,supplied_scripts={p.name:digest(p) for p in (HERE/"provided").iterdir() if p.is_file()},
                    dataset="Real CSAW-S images and independent calcification masks",image_count=338,mask_count=364,array_count=702,
                    original_development_images=312,registered_development_images=237,extra_development_images=75,
                    expert_images=26,expert_annotators=["annotator_1","annotator_2"],annotator_alias_policy="Original source names retained; no inferred A/B alias",
                    registered_expert_linked_exclusions=15,raw_uint8_images=True,normalization_applied=False,resizing_applied=False,
                    mask_rule="source intensity>0 -> uint8{0,1}",filenames="Exact source stem; only extension changed to.npy; cohorts/annotators separated",
                    source_label_status="unknown; structural validation does not certify dense clinical annotation",
                    cross_pool_filename_collisions=20,exact_cross_pool_source_duplicates=assessment["exact_decoded_image_cross_pool_duplicates"],
                    registered_split_seed=metadata["split_seed"],folds=folds,warnings=warnings,
                    actual_array_bytes=data_bytes,source_roundtrip_verified_arrays=len(inventory),preparation_seconds=time.time()-start)
    write_json(output/"provenance.json",provenance)
    write_json(output/"source_inventory.json",{k:assessment[k] for k in ("archive_sha256","archive_bytes","per_image","exact_decoded_image_cross_pool_duplicates")})
    shutil.copy2(HERE/"DATASET_README.md",output/"README.md")
    print("Prepared all arrays and17 manifests; independent audit is next.",flush=True)
    return provenance


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",required=True,type=Path)
    ap.add_argument("--source-audit",type=Path,help="Optional private inventory from a previous export; otherwise scan the ZIP")
    ap.add_argument("--splits-dir",type=Path,default=HERE.parents[1]/"splits/csaw_s")
    ap.add_argument("--out-root",required=True,type=Path)
    prepare(ap.parse_args())


if __name__=="__main__":
    main()
