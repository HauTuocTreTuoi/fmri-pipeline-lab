"""Offline checks for public-cohort source handling and the hosted notebook."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np
from nibabel.cifti2 import cifti2_axes as axes
from lab import public_data as data
from lab.config import validate


class PublicDataTests(unittest.TestCase):
    def test_metadata(self):
        raw = b"ScanDir ID,DX,QC_Rest_1\n0000003,0,1\n0000017,2,1\n0000006,-999,1\n"
        with patch.object(data, "fetch", return_value=raw):
            rows = data.read_metadata(226)
        self.assertEqual({sid: a[0] for sid, a in rows.items()}, {"0000003": 0, "0000017": 1})

    def test_candidate_qc(self):
        key = data.DERIV + "sub-0000017/ses-1/func/scan_task-rest_run-"
        with patch.object(data, "s3_list", return_value=[
            (key+"1_bold.dtseries.nii", "a", 100),
            (key+"2_bold.dtseries.nii", "b", 200),
        ]):
            item = data.candidate("0000017", (1, {"qc_rest_1": "0", "qc_rest_2": "1"}))
        self.assertEqual(item[2], key+"2_bold.dtseries.nii")

    def test_fsaverage5_vertex_alignment(self):
        rng = np.random.default_rng(9)
        masks = [np.zeros(10242, bool) for _ in range(2)]
        for mask in masks:
            mask[::2] = True
        left = axes.BrainModelAxis.from_mask(masks[0], name="CortexLeft")
        right = axes.BrainModelAxis.from_mask(masks[1], name="CortexRight")
        brain = left + right
        # Use noncontiguous vertex indices and both hemispheres.
        lookup = {left.name[0]: np.tile(np.arange(1,51), 205)[:10242],
                  right.name[0]: np.tile(np.arange(51,101), 205)[:10242]}
        # Make all labels available on the even-valued vertices.
        for offset, ax in ((0,left),(50,right)):
            a = lookup[ax.name[0]]
            a[ax.vertex] = np.arange(len(ax.vertex)) % 50 + offset + 1
        header = nib.cifti2.Cifti2Header.from_axes((axes.SeriesAxis(0, 2, 40), brain))
        values = rng.normal(size=(40,len(brain))).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"test.dtseries.nii"
            nib.save(nib.Cifti2Image(values,header=header),p)
            series = data.parcel_series(p,lookup)
        self.assertEqual(series.shape,(40,100))
        np.testing.assert_allclose(series.mean(axis=0),0,atol=1e-6)
        np.testing.assert_allclose(series.std(axis=0),1,atol=1e-6)

    def test_config_and_notebook(self):
        for n in (40,226):
            self.assertEqual(validate({"cohort":n,"mode":"public"})["mode"],"public")
        notebook = json.loads((Path(__file__).resolve().parents[1]/"Run_fMRI_Lab.ipynb").read_text(encoding="utf-8"))
        for i, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"notebook-cell-{i}", "exec")


if __name__ == "__main__":
    unittest.main()
