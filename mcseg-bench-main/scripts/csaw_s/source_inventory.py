"""Build a private calcification-only inventory directly from the source ZIP."""
from collections import defaultdict
import hashlib
import io
from pathlib import Path, PurePosixPath
import re
import zipfile

import numpy as np

from common import digest, member_module


def scan_archive(archive):
    archive = Path(archive)
    supplied = member_module("prepare_csaw")
    records = []
    by_pixels = defaultdict(list)
    with zipfile.ZipFile(archive) as source:
        names = source.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate ZIP entries")
        index = defaultdict(list)
        images = []
        for name in names:
            if "/CsawS/" not in name or not name.lower().endswith(".png"):
                continue
            suffix = name.split("/CsawS/", 1)[1]
            parts = PurePosixPath(suffix).parts
            if ".." in parts:
                raise ValueError("Unsafe source path")
            namespace = "/".join(parts[:2]) if parts[0] == "test_data" else parts[0]
            index[(namespace, PurePosixPath(name).stem.lower())].append(name)
            if namespace in {"anonymized_dataset", "test_data/anonymized_dataset"} and re.fullmatch(r"\d+_\d+", PurePosixPath(name).stem):
                images.append((namespace, name))

        def unique(namespace, stem):
            hits = index[(namespace, stem.lower())]
            if len(hits) != 1:
                raise ValueError(f"Missing/ambiguous source: {namespace}/{stem}")
            return hits[0]

        for position, (pool, name) in enumerate(sorted(images), 1):
            cid = PurePosixPath(name).stem
            if unique(pool, cid) != name:
                raise ValueError("Ambiguous source image")
            data = source.read(name)
            image = supplied.load_gray(io.BytesIO(data))
            if image.dtype != np.uint8:
                raise ValueError("Expected raw uint8 source images")
            # Match the original source-audit convention used by the converter.
            shape = list(image.shape)
            pixel_hash = hashlib.sha256(str(("L", shape)).encode("ascii") + image.tobytes()).hexdigest()
            record = dict(pool=pool, patient_folder=PurePosixPath(name).parent.name,
                          image_id=cid, image_path_in_archive=name, shape_hw=shape,
                          mode="L", decoded_pixel_sha256=pixel_hash,
                          png_sha256=hashlib.sha256(data).hexdigest(), calcification_masks={})
            annotators = ["training_nonexpert"] if pool == "anonymized_dataset" else ["annotator_1", "annotator_2"]
            for annotator in annotators:
                namespace = pool if annotator == "training_nonexpert" else "test_data/" + annotator
                path = unique(namespace, cid + "_calcifications")
                mask_data = source.read(path)
                mask = supplied.load_gray(io.BytesIO(mask_data))
                if mask.dtype != np.uint8 or mask.shape != image.shape:
                    raise ValueError("Image/reference dtype or geometry mismatch")
                values = np.unique(mask).tolist()
                record["calcification_masks"][annotator] = dict(
                    path_in_archive=path, foreground_pixels=int(np.count_nonzero(mask)),
                    values=values, strict_binary_0_255=set(values).issubset({0, 255}),
                    sha256=hashlib.sha256(mask_data).hexdigest())
            records.append(record)
            by_pixels[pixel_hash].append(dict(pool=pool, image=cid))
            if position % 20 == 0 or position == len(images):
                print(f"Inventoried {position}/{len(images)} source images and calcification masks", flush=True)
    duplicates = [rows for rows in by_pixels.values() if len({r["pool"] for r in rows}) > 1]
    return dict(archive_sha256=digest(archive), archive_bytes=archive.stat().st_size,
                per_image=records, exact_decoded_image_cross_pool_duplicates=duplicates)
