"""Finalize a successful private array audit and optionally build a shareable ZIP."""
import argparse
import hashlib
from pathlib import Path
import shutil
import time
import zipfile

from common import digest, read_json, write_json


def finish(root,archive=None):
    root=Path(root).resolve()
    summary=read_json(root/"verification/audit_summary.json")
    if summary["status"]!="passed" or summary["arrays_verified"]!=702:
        raise ValueError("A complete successful array audit is required")
    template=root/"tools/DATASET_README.md"
    shutil.copy2(template,root/"README.md")
    files=[p for p in sorted(root.rglob("*")) if p.is_file() and p.name!="checksums.sha256" and
           not any(x=="__pycache__" for x in p.relative_to(root).parts) and p.suffix!=".pyc"]
    started=time.time()
    checks=[]
    for n,p in enumerate(files,1):
        checks.append((digest(p),p.relative_to(root).as_posix()))
        if n%100==0:
            print(f"Checksummed {n}/{len(files)} delivered files; {time.time()-started:.0f}s",flush=True)
    (root/"checksums.sha256").write_text("".join(h+"  "+name+"\n" for h,name in checks),encoding="utf-8",newline="\n")
    result=dict(data_folder=str(root),files=len(files)+1,array_count=702,total_bytes=sum(p.stat().st_size for p in files)+(root/"checksums.sha256").stat().st_size,
                checksums_sha256=digest(root/"checksums.sha256"),array_audit="passed")
    if archive is not None:
        archive=Path(archive).resolve()
        if archive.is_relative_to(root) or archive.exists():
            raise ValueError("ZIP must be a new file outside the dataset folder")
        temporary=archive.with_name(archive.name+".partial")
        if temporary.exists():
            raise FileExistsError(temporary)
        archive.parent.mkdir(parents=True,exist_ok=True)
        checkmap=dict((name,h) for h,name in checks)
        payload=files+[root/"checksums.sha256"]
        started=time.time()
        with zipfile.ZipFile(temporary,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
            for n,p in enumerate(payload,1):
                rel=p.relative_to(root).as_posix()
                h=hashlib.sha256()
                with p.open("rb") as source,z.open("CSAW-S-prepared/"+rel,"w",force_zip64=True) as destination:
                    for block in iter(lambda:source.read(4*1024**2),b""):
                        h.update(block)
                        destination.write(block)
                expected=checkmap[rel] if rel in checkmap else digest(root/"checksums.sha256")
                if h.hexdigest()!=expected:
                    raise ValueError("File changed during packaging: "+rel)
                if n%100==0:
                    print(f"Packed {n}/{len(payload)} files; {time.time()-started:.0f}s",flush=True)
        print("Checking ZIP entry CRCs...",flush=True)
        with zipfile.ZipFile(temporary) as z:
            if z.testzip() is not None or len(z.namelist())!=len(payload):
                raise ValueError("ZIP verification failed")
        temporary.rename(archive)
        result.update(zip_file=str(archive),zip_bytes=archive.stat().st_size,zip_sha256=digest(archive),zip_entry_crcs="passed",
                      zip_payload_sha256_against_dataset_checksums="passed",packaging_seconds=time.time()-started)
    print(result,flush=True)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root",required=True,type=Path)
    ap.add_argument("--zip",type=Path)
    ap.add_argument("--receipt",type=Path,help="Optional receipt outside dataset and ZIP")
    args=ap.parse_args()
    if args.receipt and args.receipt.resolve().is_relative_to(args.data_root.resolve()):
        raise ValueError("Delivery receipt must be outside checksummed dataset")
    result=finish(args.data_root,args.zip)
    if args.receipt:
        write_json(args.receipt,result)


if __name__=="__main__":
    main()
