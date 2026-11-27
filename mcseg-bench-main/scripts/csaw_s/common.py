"""Shared file helpers for the private CSAW-S array export."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIELDS = ("case_id", "group_id", "split", "image", "mask", "label_status", "image_sha256", "mask_sha256")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4*1024**2), b""):
            h.update(block)
    return h.hexdigest()


def pixel_digest(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8", newline="\n")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n", extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def member_module(name):
    spec = importlib.util.spec_from_file_location("provided_"+name, HERE/"provided"/(name+".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def safe_file(root, relative):
    root = Path(root).resolve()
    result = (root/relative).resolve()
    if not result.is_relative_to(root):
        raise ValueError("Path escapes dataset root")
    return result


def save_array(root, relative, array):
    path = safe_file(root, relative)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if array.ndim != 2 or array.dtype != np.uint8:
        raise ValueError("Export requires2D uint8 arrays")
    with path.open("xb") as handle:
        np.save(handle, np.ascontiguousarray(array), allow_pickle=False)
    restored = np.load(path, allow_pickle=False)
    if restored.shape != array.shape or restored.dtype != array.dtype or not np.array_equal(restored, array):
        raise ValueError("Saved array differs from source pixels: "+relative)
    return dict(sha256=digest(path), pixel_sha256=pixel_digest(array), bytes=path.stat().st_size,
                height=array.shape[0], width=array.shape[1], dtype=str(array.dtype))
