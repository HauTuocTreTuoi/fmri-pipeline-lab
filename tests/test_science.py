import tempfile
from pathlib import Path
import unittest
from zipfile import ZipFile
import numpy as np
from lab.run import run, read
from lab.model import lowpass
from lab.evaluate import classify


class Science(unittest.TestCase):
    def test_demo(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            r = run(out, {"mode": "demo", "selection": "within"}, lambda *args: None)
            self.assertEqual(len(r["coefficients"]), 40)
            self.assertEqual(len(r["foldSizes"]), 5)
            self.assertEqual(len(read(out / "views/0.json")["tile"]), 32)
            for branch in r["branches"].values():
                self.assertEqual(np.sum(branch["matrix"]), 40)
            with ZipFile(out / "results.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertIn("predictions.csv", z.namelist())

    def test_nyu_shape(self):
        from lab.config import validate
        rng = np.random.default_rng(0)
        c = validate(dict(cohort=226, repeats=2, shuffle=True, selection="benchmark"))
        out = classify(rng.normal(size=(226, 210)), rng.normal(size=(226, 6)),
                       np.arange(226) % 2, c, lambda *a: None)
        self.assertGreater(len(out["chosen"]), 0)
        self.assertEqual(len(out["branches"]["selected"]["scores"]), 2)

    def test_fft(self):
        for n in (40, 226):
            x = np.full((151, 20), 7.)
            np.testing.assert_allclose(lowpass(x, dict(cohort=n, cutoff=.11)), x)
