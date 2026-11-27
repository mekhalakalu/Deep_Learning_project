"""Verify all prepared dataset files using only the Python standard library."""
import argparse
import hashlib
from pathlib import Path


def verify(root):
    root=Path(root).resolve()
    seen=set()
    for count,line in enumerate((root/"checksums.sha256").read_text(encoding="utf-8").splitlines(),1):
        expected,relative=line.split("  ",1)
        path=(root/relative).resolve()
        if not path.is_relative_to(root) or relative in seen:
            raise ValueError("Unsafe/duplicate checksum path")
        h=hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda:handle.read(4*1024**2),b""):
                h.update(block)
        if h.hexdigest()!=expected:
            raise ValueError("Missing/corrupt file: "+relative)
        seen.add(relative)
        if count%100==0:
            print(f"Verified {count} files",flush=True)
    print(f"PASS: {len(seen)} files match the prepared dataset checksums")
    return len(seen)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root",type=Path,default=Path(__file__).resolve().parents[1])
    verify(ap.parse_args().data_root)
