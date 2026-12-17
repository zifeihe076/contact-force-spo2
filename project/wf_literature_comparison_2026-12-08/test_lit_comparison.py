# test_lit_comparison.py
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import compare_lit as cl
import audit_compare as ac

ERRORS = (ValueError, AssertionError, RuntimeError)


class TestCompareLit(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.subjects = [1, 2, 3]
        self.d = pd.DataFrame(dict(
            model=["branch_full"]*3+["OLS_R_linear"]*3,
            subject=self.subjects*2,
            MAE=[1., 2., 3., 2., 3., 4.],
            RMSE=[2., 3., 4., 4., 5., 6.]))

    def test_paired_gain_and_CI_signs(self):
        boot, gains = cl.paired_bootstrap(self.d, self.subjects)
        boot = boot.set_index("metric")

        for metric, expected in (("MAE", -1.), ("RMSE", -2.)):
            row = boot.loc[metric]
            self.assertAlmostEqual(row["gain"], expected)
            self.assertAlmostEqual(row["CI95_low"], expected)
            self.assertAlmostEqual(row["CI95_high"], expected)

            # Plot convention: comparator minus Full.
            self.assertAlmostEqual(-row["gain"], -expected)
            self.assertAlmostEqual(-row["CI95_high"], -expected)
            self.assertAlmostEqual(-row["CI95_low"], -expected)

            g = gains[gains["metric"].eq(metric)]
            np.testing.assert_allclose(g["gain"], expected)

    def test_nonconstant_paired_CI(self):
        d = self.d.copy()
        d.loc[d["model"].eq("OLS_R_linear"), "MAE"] = [1., 3., 6.]
        boot, _ = cl.paired_bootstrap(d, self.subjects)
        row = boot[boot["metric"].eq("MAE")].iloc[0]

        draws = cl.bootstrap_indices(3)
        expected = np.array([0., 1., 3.])[draws].mean(axis=1)
        lo, hi = np.quantile(expected, [.025, .975])

        self.assertAlmostEqual(-row["gain"], 4./3.)
        self.assertAlmostEqual(-row["CI95_high"], lo)
        self.assertAlmostEqual(-row["CI95_low"], hi)
        self.assertLessEqual(lo, hi)

    def test_mismatched_subjects_rejected(self):
        runs, controls = self.root/"runs", self.root/"controls"
        runs.mkdir()
        controls.mkdir()

        lit = self.d[self.d["model"].eq("OLS_R_linear")].copy()
        ctrl = self.d[self.d["model"].eq("branch_full")].copy()

        lit.to_csv(runs/"test_person_metrics.csv", index=False)
        ctrl.to_csv(controls/"seed_averaged_subject_metrics.csv", index=False)

        _, subjects = cl.combine_metrics(runs, controls)
        self.assertEqual(subjects, self.subjects)

        lit.loc[lit["subject"].eq(3), "subject"] = 99
        lit.to_csv(runs/"test_person_metrics.csv", index=False)

        with self.assertRaises(ERRORS):
            cl.combine_metrics(runs, controls)

class TestAuditCompare(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

        self.y = np.array([97.123456, 96.234567, 95.345678], np.float32)
        path = self.root/"reference.npz"

        np.savez(path, row_id=[10, 11, 12],
                 Sub=[1, 1, 2], SpO2_mean=self.y)

        self.ref = ac.load_reference(path)
        self.pred = self.ref.copy()
        self.pred["model"] = "OLS_R_linear"
        self.pred["seed"] = "deterministic"
        self.pred["source"] = "literature"
        self.pred["y_raw"] = [103., 82., 96.]
        self.pred["y_hat"] = [100., 85., 96.]

    def test_exact_float32_label_parity(self):
        d = self.pred.copy()
        d["y"] = self.y
        path = self.root/"predictions.csv"
        d.to_csv(path, index=False)
        restored = ac.read_csv(path)

        # Decimal CSV values differ from expanded float32 values.
        self.assertTrue(np.any(restored["y"] != self.ref["y"]))
        ac.verify_predictions(restored, self.ref)

        # A single float32 ULP change must fail.
        bad = restored.copy()
        bad.loc[0, "y"] = float(np.nextafter(
            self.y[0], np.float32(np.inf)))

        with self.assertRaises(ERRORS):
            ac.verify_predictions(bad, self.ref)

    def test_row_and_subject_parity(self):
        ac.verify_predictions(self.pred, self.ref)

        for column in ("row_id", "subject"):
            with self.subTest(column=column):
                bad = self.pred.copy()
                bad.loc[0, column] = 999

                with self.assertRaises(ERRORS):
                    ac.verify_predictions(bad, self.ref)

        with self.assertRaises(ERRORS):
            ac.verify_predictions(self.pred.iloc[:-1], self.ref)

    def test_output_clipping(self):
        result = ac.clipping_metrics(self.pred)

        self.assertTrue(result["clipping_replay_verified"])
        self.assertEqual(result["n_raw_below"], 1)
        self.assertEqual(result["n_raw_above"], 1)
        self.assertEqual(result["n_changed"], 2)
        self.assertEqual(result["n_output_below"], 0)
        self.assertEqual(result["n_output_above"], 0)
        self.assertAlmostEqual(result["clipping_fraction"], 2./3.)

        bad = self.pred.copy()
        bad.loc[0, "y_hat"] = 103.

        with self.assertRaises(ERRORS):
            ac.clipping_metrics(bad)

    def test_control_raw_column_and_test_split(self):
        runs, controls = self.root/"runs", self.root/"controls"
        runs.mkdir()
        controls.mkdir()

        self.pred.to_csv(runs/"predictions.csv", index=False)
        ctrl = self.pred.rename(columns={"y_raw": "y_hat_raw"}).copy()
        ctrl["model"], ctrl["seed"], ctrl["split"] = "branch_full", 2026, "test"
        ctrl["y_raw"] = -999.

        train = ctrl.assign(split="train", y_hat_raw=-100.)
        pd.concat([ctrl, train]).to_csv(
            controls/"predictions.csv", index=False)

        d = ac.load_predictions(runs, controls)
        g = d[d["source"].eq("control")]

        self.assertEqual(len(g), 3)
        np.testing.assert_array_equal(g["y_raw"], ctrl["y_hat_raw"])
        ac.verify_predictions(d, self.ref)

    def test_MSE_bias_centered_decomposition(self):
        y = np.array([95., 96., 97.])
        prediction = y+np.array([-1., 2., 5.])
        result = ac.error_metrics(y, prediction)

        self.assertAlmostEqual(result["bias"], 2.)
        self.assertAlmostEqual(result["MAE"], 8./3.)
        self.assertAlmostEqual(result["MSE"], 10.)
        self.assertAlmostEqual(result["centered_MSE"], 6.)
        self.assertAlmostEqual(result["RMSE"], np.sqrt(10.))
        self.assertAlmostEqual(result["centered_RMSE"], np.sqrt(6.))
        self.assertAlmostEqual(
            result["MSE"],
            result["bias"]**2+result["centered_MSE"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
