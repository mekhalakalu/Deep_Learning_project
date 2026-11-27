"""Small software fixtures only; no medical arrays are used by these tests."""
import io
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image

from audit_data import validate_rows
from common import HERE, member_module, save_array
from prepare_csaw import preflight
from source_inventory import scan_archive


def png(array):
    buffer=io.BytesIO()
    Image.fromarray(array).save(buffer,format="PNG")
    return buffer.getvalue()


class PreparationTests(unittest.TestCase):
    def test_source_inventory_selects_only_calcification_and_requires_both_experts(self):
        image=np.arange(6,dtype=np.uint8).reshape(2,3)
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            archive=Path(td)/"source.zip"
            files={}
            for pool in ("anonymized_dataset", "test_data/anonymized_dataset"):
                prefix="CSAW-S/CsawS/"+pool+"/009/009_0"
                files[prefix+".png"]=png(image)
                annotators=["training_nonexpert"] if pool=="anonymized_dataset" else ["annotator_1","annotator_2"]
                for annotator in annotators:
                    base=prefix if annotator=="training_nonexpert" else prefix.replace("test_data/anonymized_dataset", "test_data/"+annotator)
                    files[base+"_calcifications.png"]=png((image>3).astype(np.uint8)*255)
                    files[base+"_masses.png"]=png(np.ones_like(image)*255)
            with zipfile.ZipFile(archive,"w") as z:
                for name,value in files.items():
                    z.writestr(name,value)
            result=scan_archive(archive)
            self.assertEqual(len(result["per_image"]),2)
            self.assertEqual(len(result["exact_decoded_image_cross_pool_duplicates"]),1)
            for record in result["per_image"]:
                for mask in record["calcification_masks"].values():
                    self.assertTrue(mask["path_in_archive"].endswith("_calcifications.png"))
                    self.assertEqual(mask["foreground_pixels"],2)
            with zipfile.ZipFile(archive,"w") as z:
                for name,value in files.items():
                    if "annotator_2" not in name:
                        z.writestr(name,value)
            with self.assertRaisesRegex(ValueError,"Missing/ambiguous"):
                scan_archive(archive)

    def test_uses_member_gray_loader_and_preserves_pixels(self):
        source=np.arange(120,dtype=np.uint8).reshape(10,12)
        actual=member_module("prepare_csaw").load_gray(io.BytesIO(png(source)))
        np.testing.assert_array_equal(actual,source)
        self.assertEqual(actual.dtype,np.uint8)

    def test_member_gray_loader_rejects_actual_color(self):
        source=np.zeros((3,4,3),np.uint8)
        source[:,:,1]=7
        with self.assertRaisesRegex(ValueError,"unequal channels"):
            member_module("prepare_csaw").load_gray(io.BytesIO(png(source)))

    def test_npy_roundtrip_and_overwrite_refusal(self):
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            root=Path(td)
            self.assertTrue(root.resolve().is_relative_to(HERE.resolve()))
            source=np.arange(20,dtype=np.uint8).reshape(4,5)
            save_array(root,"development/images/009_0.npy",source)
            np.testing.assert_array_equal(np.load(root/"development/images/009_0.npy",allow_pickle=False),source)
            with self.assertRaises(FileExistsError):
                save_array(root,"development/images/009_0.npy",source)
            with self.assertRaises(ValueError):
                save_array(root,"../escape.npy",source)

    def test_foreground_rule_retains_antialiased_pixels(self):
        source=np.array([[0,1,127,128,255]],np.uint8)
        np.testing.assert_array_equal((source>0).astype(np.uint8),[[0,1,1,1,1]])

    def test_preflight_namespaces_prevent_cross_pool_stem_collision(self):
        names={"anonymized_dataset":"CSAW-S/CsawS/anonymized_dataset/009/009_0.png",
               "test_data/anonymized_dataset":"CSAW-S/CsawS/test_data/anonymized_dataset/009/009_0.png"}
        records=[]
        source={}
        for pool,image in names.items():
            masks={}
            for annotator in (["training_nonexpert"] if pool=="anonymized_dataset" else ["annotator_1","annotator_2"]):
                path=(image.replace(".png","_calcifications.png") if annotator=="training_nonexpert" else
                      image.replace("test_data/anonymized_dataset/","test_data/"+annotator+"/").replace(".png","_calcifications.png"))
                masks[annotator]={"path_in_archive":path}
                source[path]=png(np.zeros((2,3),np.uint8))
            records.append(dict(pool=pool,image_id="009_0",image_path_in_archive=image,calcification_masks=masks))
            source[image]=png(np.zeros((2,3),np.uint8))
        for omit in (False,True):
            buffer=io.BytesIO()
            with zipfile.ZipFile(buffer,"w") as z:
                for name,value in source.items():
                    if not omit or not "annotator_2" in name:
                        z.writestr(name,value)
            buffer.seek(0)
            with zipfile.ZipFile(buffer) as z:
                if omit:
                    with self.assertRaisesRegex(ValueError,"preflight failed"):
                        preflight(z,records,member_module("prepare_csaw"))
                else:
                    preflight(z,records,member_module("prepare_csaw"))

    def test_audit_rejects_missing_mask_and_group_leakage(self):
        a=dict(case_id="a",group_id="same",split="train",image="a.npy",mask="",label_status="unknown",image_sha256="a"*64)
        with self.assertRaisesRegex(ValueError,"Missing reference"):
            validate_rows([a])
        a["mask"]="mask.npy"
        b=dict(a,case_id="b",image="b.npy",split="test",image_sha256="b"*64)
        with self.assertRaisesRegex(ValueError,"leakage"):
            validate_rows([a,b])


if __name__=="__main__":
    unittest.main()
