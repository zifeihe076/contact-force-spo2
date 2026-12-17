# test_train_lit.py
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import train_lit as tl

ERRORS = (ValueError, AssertionError, RuntimeError)


def synthetic_data():
    rng = np.random.default_rng(42)
    subject = np.repeat(np.arange(7), [40, 45, 50, 55, 60, 65, 70])
    n = len(subject)
    r = rng.uniform(.3, 1.5, n)
    lit = np.column_stack([r, rng.uniform(.2, .8, n)])
    acdc = rng.uniform(1., 100., (n, 4))
    valid = np.ones(n, dtype=bool)

    return dict(
        ids=np.arange(n), subject=subject, y=100.-5.*r,
        X=dict(SVR_ACDC=acdc, kNN_FFT_RMS=lit, OLS_FFT_RMS=lit,
               OLS_R_linear=r[:, None],
               OLS_R_quadratic=np.column_stack([r, r**2])),
        common=valid, valid_acdc=valid.copy(), valid_lit=valid.copy())

def synthetic_splits(data):
    subjects = data["subject"]
    rows = []

    def add(fold, inner, role, mask):
        for i in np.flatnonzero(mask):
            rows.append(dict(
                Fold=fold, inner_fold=inner, role=role,
                row_id=data["ids"][i], subject=subjects[i]))

    for fold, held in enumerate(np.unique(subjects)):
        train = subjects != held
        add(fold, -1, "outer_train", train)
        add(fold, -1, "outer_test", ~train)

        groups = np.array_split(np.unique(subjects[train]), 3)

        for inner, group in enumerate(groups):
            val = np.isin(subjects, group)
            add(fold, inner, "inner_train", train & ~val)
            add(fold, inner, "inner_val", val)

    return pd.DataFrame(rows)

class TestTrainLit(unittest.TestCase):

    def setUp(self):
        self.data = synthetic_data()
        self.splits = synthetic_splits(self.data)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = self.root/"splits.csv"
        self.splits.to_csv(self.path, index=False)

        self.outer, _ = tl.load_splits(self.path, self.data)
        self.fold = tl.prepare_fold(self.data, self.outer[0])
        self.tr, self.te = self.fold["train"], self.fold["test"]

    def test_frozen_disjoint_splits(self):
        self.assertEqual(len(self.outer), 7)

        for fold in self.outer:
            self.assertEqual(len(fold["inner"]), 3)
            tr, te = fold["train"], fold["test"]
            s = self.data["subject"]

            self.assertFalse(set(s[tr]) & set(s[te]))
            val = np.concatenate([p["val"] for p in fold["inner"]])
            np.testing.assert_array_equal(np.sort(val), np.sort(tr))

            for part in fold["inner"]:
                self.assertFalse(set(s[part["train"]]) & set(s[part["val"]]))

    def test_overlapping_inner_validation_rejected(self):
        d = self.splits.copy()
        mask = d["Fold"].eq(0) & d["inner_fold"].eq(0)
        replacement = d.loc[mask].copy()
        replacement["inner_fold"] = 1

        # Duplicate a complete validation partition under another fold.
        remove = d["Fold"].eq(0) & d["inner_fold"].eq(1)
        d = pd.concat([d.loc[~remove], replacement], ignore_index=True)
        d.to_csv(self.path, index=False)

        with self.assertRaises(ERRORS):
            tl.load_splits(self.path, self.data)

    def test_train_only_scaling(self):
        model = "OLS_FFT_RMS"
        X = self.data["X"][model]
        X[self.te] += 1e6

        fitted = tl.fit_partition(self.data, model, {}, self.tr)
        scaler = fitted.named_steps["scaler"]

        np.testing.assert_allclose(scaler.mean_, X[self.tr].mean(0))
        np.testing.assert_allclose(scaler.var_, X[self.tr].var(0))
        self.assertFalse(np.allclose(scaler.mean_, X.mean(0)))
        self.assertEqual(scaler.n_samples_seen_, len(self.tr))

    def test_equal_subject_weights(self):
        models = ("SVR_ACDC", "OLS_FFT_RMS",
                  "OLS_R_linear", "OLS_R_quadratic")

        for model in models:
            with self.subTest(model=model):
                params = {"C": 1., "gamma": "scale"} if model == "SVR_ACDC" else {}
                pipeline = tl.make_model(model, params)

                with patch.object(tl, "make_model", return_value=pipeline):
                    with patch.object(pipeline, "fit", wraps=pipeline.fit) as fit:
                        tl.fit_partition(self.data, model, params, self.tr)

                weights = fit.call_args.kwargs["regressor__sample_weight"]
                subjects = self.data["subject"][self.tr]
                totals = [weights[subjects == s].sum()
                          for s in np.unique(subjects)]

                np.testing.assert_allclose(weights.mean(), 1.)
                np.testing.assert_allclose(totals, len(self.tr)/len(totals))

    def test_bounded_and_raw_predictions(self):
        model = "OLS_R_linear"
        r = self.data["X"][model][:, 0]
        self.data["y"] = 110.-20.*r
        r[self.te[:2]] = [.1, 2.]

        fitted = tl.fit_partition(self.data, model, {}, self.tr)
        raw = tl.predict_partition(fitted, self.data, model, self.te, raw=True)
        clipped = tl.predict_partition(fitted, self.data, model, self.te)

        self.assertGreater(raw[0], 100.)
        self.assertLess(raw[1], 85.)
        np.testing.assert_array_equal(clipped, np.clip(raw, 85., 100.))

        rows = tl.prediction_rows(
            self.data, self.te, self.te, clipped,
            self.fold, model, "outer_test", raw)

        np.testing.assert_array_equal(rows["y_raw"], raw)
        np.testing.assert_array_equal(rows["y_hat"], clipped)

    def test_model_serialization_replay(self):
        for model in tl.MODELS:
            with self.subTest(model=model):
                params = tl.parameter_grid(model)[0]
                fitted = tl.fit_partition(self.data, model, params, self.tr)
                path = self.root/f"{model}.joblib"

                digest = tl.save_model(
                    fitted, path, self.data, model, self.tr, self.te)

                self.assertEqual(digest, tl.sha256(path))
                restored = tl.joblib.load(path)

                for idx in (self.tr, self.te):
                    for raw in (False, True):
                        a = tl.predict_partition(
                            fitted, self.data, model, idx, raw=raw)
                        b = tl.predict_partition(
                            restored, self.data, model, idx, raw=raw)
                        np.testing.assert_array_equal(a, b)

    def test_selection_independent_of_test_labels(self):
        for model in tl.MODELS:
            with self.subTest(model=model):
                original = self.data["y"].copy()

                try:
                    first = tl.select_candidate(self.data, self.fold, model)

                    # Poison held-out labels: selection must not read them.
                    self.data["y"][self.te] = np.nan
                    second = tl.select_candidate(self.data, self.fold, model)

                    self.assertEqual(first[0], second[0])

                    for i in (1, 2, 3):
                        pd.testing.assert_frame_equal(
                            pd.DataFrame([first[i]] if i == 1 else first[i]),
                            pd.DataFrame([second[i]] if i == 1 else second[i]))
                finally:
                    self.data["y"][:] = original

    def test_validation_person_weighted_aggregation(self):
        # Unequal validation-person counts: 1, 2, 3.
        subjects = self.data["subject"]
        groups = np.split(np.unique(subjects[self.tr]), [1, 3])
        fold = dict(self.fold, inner=[])

        for j, group in enumerate(groups):
            mask = np.isin(subjects[self.tr], group)
            fold["inner"].append(dict(
                inner_fold=j, train=self.tr[~mask], val=self.tr[mask]))

        model = "OLS_R_linear"
        result, diagnostics = tl.evaluate_candidate(
            self.data, fold, model, {}, 0)

        d = pd.DataFrame(diagnostics)
        w = d["n_val_subjects"].to_numpy()
        np.testing.assert_array_equal(w, [1, 2, 3])

        for metric in ("val_MAE", "val_RMSE"):
            self.assertAlmostEqual(result[metric], np.average(d[metric], weights=w))

        self.assertAlmostEqual(
            result["val_score"], result["val_MAE"]+result["val_RMSE"])

if __name__ == "__main__":
    unittest.main(verbosity=2)

# Run:
# python -m unittest test_train_lit -v
#
# Synthetic data only; temporary split CSVs and model files.
# Requires both train_lit.py patches.
#
# Tests cover:
# - Frozen LOSO and three disjoint inner validation partitions.
# - Rejection of overlapping validation subjects.
# - Train-only scaler statistics despite extreme test features.
# - Equal total regression weight per training subject.
# - Raw predictions and clipping to [85, 100].
# - Exact raw/clipped model serialization replay.
# - Candidate selection with poisoned outer-test labels.
# - Validation-person-weighted inner metric aggregation.
#
# The weighting test checks actual sample_weight arguments.
# The test-label test checks selection invariance, not a formal
# proof of the absence of every possible leakage mechanism.
# Not execution-tested against the patched local trainer.
