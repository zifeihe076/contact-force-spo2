# test_merge_recent.py
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import merge_recent as mr
import audit_cf as ac

ERRORS = (ValueError, AssertionError, RuntimeError)


class TestMergeRecent(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ref = pd.DataFrame(dict(
            row_id=np.arange(6),
            subject=np.repeat([1, 2, 3], 2),
            y=np.full(6, 95.)))
        self.paths = {
            k: self.root/k for k in ("fcn", "dct", "gpr", "controls")}
        for path in self.paths.values():
            path.mkdir()
        self.write_fixtures()

    def predictions(self, model, seed, error):
        d = self.ref.copy()
        d["model"] = model
        d["split"] = "test"
        d["y_hat_raw"] = d["y"]+error
        d["y_hat"] = np.clip(d["y_hat_raw"], 90., 100.)
        if seed is not None:
            d["seed"] = seed
        return d

    def write_fixtures(self):
        for key, model in (("fcn", "FCN"), ("dct", "DCT"),
                           ("controls", "branch_full")):
            d = pd.concat([
                self.predictions(model, seed, error)
                for seed, error in zip((2026, 2027, 2028), (-2., 0., 2.))])
            d.to_csv(self.paths[key]/"predictions.csv", index=False)

        self.predictions("GPR_2023", None, 1.).to_csv(
            self.paths["gpr"]/"predictions.csv", index=False)

    def merge(self):
        return mr.merge_predictions(**self.paths)

    def test_seed_preservation(self):
        d = self.merge()
        expected = {2026, 2027, 2028}

        for model in ("FCN", "DCT", "branch_full"):
            g = d[d["model"].eq(model)]
            self.assertEqual(set(g["seed"]), expected)
            self.assertEqual(len(g), 18)

        g = d[d["model"].eq("GPR_2023")]
        self.assertEqual(set(g["seed"]), {"deterministic"})
        self.assertEqual(len(g), 6)

        self.assertEqual(len(d), 60)
        self.assertFalse(d.duplicated(["model", "seed", "row_id"]).any())

        tables = ac.audit(d, self.ref)
        counts = tables["seed_averaged_subject_metrics"]
        for model, g in counts.groupby("model"):
            expected_n = 1 if model == "GPR_2023" else 3
            self.assertTrue(g["n_seeds"].eq(expected_n).all())

    def test_duplicate_rows_rejected(self):
        d = self.merge()
        bad = pd.concat([d, d.iloc[[0]]], ignore_index=True)

        with self.assertRaises(ERRORS):
            ac.audit(bad, self.ref)

    def test_wrong_labels_rejected(self):
        d = self.merge()
        d.loc[0, "y"] = float(np.nextafter(
            np.float32(d.loc[0, "y"]), np.float32(np.inf)))

        with self.assertRaises(ERRORS):
            ac.audit(d, self.ref)

    def test_wrong_subject_rejected(self):
        d = self.merge()
        d.loc[0, "subject"] = 999

        with self.assertRaises(ERRORS):
            ac.audit(d, self.ref)

    def test_missing_neural_seed_rejected(self):
        path = self.paths["fcn"]/"predictions.csv"
        d = mr.read_csv(path)
        d[d["seed"].ne(2028)].to_csv(path, index=False)

        with self.assertRaises(ERRORS):
            self.merge()

    def test_missing_seed_row_rejected(self):
        d = self.merge()
        bad = d.drop(index=d.index[0])

        with self.assertRaises(ERRORS):
            ac.audit(bad, self.ref)

    def test_seed_averaged_errors_not_ensemble(self):
        d = self.merge()
        tables = ac.audit(d, self.ref)
        person = tables["seed_averaged_subject_metrics"]

        for model in ("FCN", "DCT", "branch_full"):
            with self.subTest(model=model):
                g = person[person["model"].eq(model)]

                np.testing.assert_allclose(g["MAE"], 4./3.)
                np.testing.assert_allclose(g["RMSE"], 4./3.)
                np.testing.assert_allclose(g["bias"], 0.)

                ensemble = d[d["model"].eq(model)].groupby(
                    "row_id")["y_hat"].mean()
                error = ensemble.to_numpy()-self.ref["y"].to_numpy()
                self.assertAlmostEqual(np.mean(np.abs(error)), 0.)
                self.assertAlmostEqual(np.sqrt(np.mean(error**2)), 0.)
                self.assertTrue((g["MAE"] > 0).all())
                self.assertTrue((g["RMSE"] > 0).all())

    def test_pooled_seed_aggregation(self):
        pooled = ac.audit(self.merge(), self.ref)["pooled_metrics"]
        pooled = pooled.set_index("model")

        for model in ("FCN", "DCT", "branch_full"):
            self.assertAlmostEqual(pooled.loc[model, "MAE"], 4./3.)
            self.assertAlmostEqual(pooled.loc[model, "RMSE"], 4./3.)
            self.assertAlmostEqual(pooled.loc[model, "MSE"], 8./3.)

        self.assertAlmostEqual(pooled.loc["GPR_2023", "MAE"], 1.)
        self.assertAlmostEqual(pooled.loc["GPR_2023", "RMSE"], 1.)
        self.assertEqual(pooled.loc["GPR_2023", "n_seeds"], 1)

    def test_inconsistent_control_raw_rejected(self):
        path = self.paths["controls"]/"predictions.csv"
        original = mr.read_csv(path)
        original.loc[0, "y_hat_raw"] = 105.
        original.to_csv(path, index=False)

        d = mr.load_predictions(self.paths["controls"], "control")

        self.assertEqual(int(d["raw_rejected"].sum()), 1)
        self.assertTrue(d.loc[0, "raw_rejected"])
        self.assertTrue(np.isnan(d.loc[0, "y_raw"]))
        self.assertEqual(d.loc[0, "raw_rejected_value"], 105.)

        np.testing.assert_array_equal(d["y_hat"], original["y_hat"])
        np.testing.assert_array_equal(d["y_hat_raw"], original["y_hat_raw"])
        np.testing.assert_array_equal(
            d["y_raw"].iloc[1:], original["y_hat_raw"].iloc[1:])

        ac.audit(self.merge(), self.ref)

    def test_inconsistent_literature_raw_not_sanitized(self):
        path = self.paths["fcn"]/"predictions.csv"
        original = mr.read_csv(path)
        original.loc[0, "y_hat_raw"] = 105.
        original.to_csv(path, index=False)

        d = mr.load_predictions(self.paths["fcn"], "literature", "FCN")

        self.assertFalse(d["raw_rejected"].any())
        self.assertEqual(d.loc[0, "y_raw"], 105.)
        np.testing.assert_array_equal(d["y_hat"], original["y_hat"])

        with self.assertRaisesRegex(ValueError, "clipping replay mismatch"):
            ac.audit(self.merge(), self.ref)


if __name__ == "__main__":
    unittest.main(verbosity=2)
