# test_recent.py
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.fft import dct

import recent_models as rm
import recent_fit as rf
import recent_run as rr

torch.set_num_threads(1)


class TestModels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)
        self.x = torch.randn(4, 2, 150)

    def test_dct_time_axis(self):
        model = rm.DCT().eval()
        captured = []

        hook = model.net.register_forward_pre_hook(
            lambda _, args: captured.append(args[0].detach().numpy()))

        try:
            with torch.no_grad():
                model(self.x)
        finally:
            hook.remove()

        x = self.x.numpy()
        z = (x-x.mean(axis=-1, keepdims=True))/x.std(axis=-1, keepdims=True)
        expected = dct(z, type=2, norm="ortho", axis=-1)[..., 3:100]

        self.assertEqual(captured[0].shape, (4, 2, 97))
        np.testing.assert_allclose(captured[0], expected, atol=1e-5, rtol=0.)

    def test_affine_invariance(self):
        scale = torch.tensor([2., .5]).reshape(1, 2, 1)
        offset = torch.tensor([10., -5.]).reshape(1, 2, 1)

        for cls in (rm.FCN, rm.DCT):
            with self.subTest(model=cls.__name__), torch.no_grad():
                model = cls().eval()
                original = model(self.x)
                transformed = model(self.x*scale+offset)
                torch.testing.assert_close(
                    original, transformed, atol=1e-5, rtol=0.)

    def test_constant_channels(self):
        x = torch.ones(4, 2, 150)
        x[:, 0] *= 100.
        x[:, 1] *= -50.

        for cls in (rm.FCN, rm.DCT):
            with self.subTest(model=cls.__name__):
                model = cls().eval()
                y = model(x)
                self.assertEqual(y.shape, (4,))
                self.assertTrue(torch.isfinite(y).all().item())
                torch.testing.assert_close(y, model(torch.zeros_like(x)))

class TestFit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026)
        self.X = rng.normal(size=(24, 2, 150)).astype(np.float32)
        self.y = np.linspace(90., 100., 24)
        self.s = np.repeat(np.arange(4), 6)
        self.tr = np.arange(12)
        self.va = np.arange(12, 18)
        self.te = np.arange(18, 24)
        self.p = dict(model="FCN", lr=.001,
                      weight_decay=.001, batch_size=128)

    def fit(self, y=None, epochs=2, va=None):
        return rf.fit(
            self.X, self.y if y is None else y,
            self.s, self.tr, va, self.p, seed=2026, epochs=epochs)

    def assert_same_state(self, a, b):
        self.assertEqual(set(a.state_dict()), set(b.state_dict()))
        for key, value in a.state_dict().items():
            torch.testing.assert_close(
                value, b.state_dict()[key], atol=0., rtol=0.)

    def test_subject_leakage_rejected(self):
        tr = np.array([0, 1, 6, 7])
        va = np.array([2, 3, 12, 13])

        with self.assertRaisesRegex(ValueError, "Subject leakage"):
            rf.fit(self.X, self.y, self.s, tr, va, self.p, 2026)

    def test_row_leakage_rejected(self):
        with self.assertRaisesRegex(ValueError, "Row leakage"):
            rf.fit(self.X, self.y, self.s,
                   self.tr, self.tr[:2], self.p, 2026)

    def test_train_only_target_scale(self):
        y = self.y.copy()
        y[self.va] = 10000.
        y[self.te] = -10000.
        model, _ = self.fit(y=y)

        self.assertAlmostEqual(
            model.y_mean.item(), y[self.tr].mean(), places=5)
        self.assertAlmostEqual(
            model.y_std.item(), y[self.tr].std(), places=5)

    def test_poisoned_test_labels(self):
        poisoned = self.y.copy()
        poisoned[self.te] = np.nan

        for name in ("FCN", "DCT"):
            with self.subTest(model=name):
                self.p["model"] = name

                with patch.multiple(rf, MAX_EPOCHS=4, WARM=1, PATIENCE=2):
                    a, ea = self.fit(epochs=None, va=self.va)
                    b, eb = self.fit(y=poisoned, epochs=None, va=self.va)

                self.assertEqual(ea, eb)
                self.assert_same_state(a, b)
                np.testing.assert_array_equal(
                    rf.predict(a, self.X, self.te, raw=True),
                    rf.predict(b, self.X, self.te, raw=True))

    def test_fixed_refit(self):
        for name in ("FCN", "DCT"):
            with self.subTest(model=name):
                self.p["model"] = name

                with patch.object(rf, "train_epoch",
                                  wraps=rf.train_epoch) as train, \
                     patch.object(rf, "predict",
                                  side_effect=AssertionError("Validation used")):
                    model, epoch = self.fit(epochs=3)

                self.assertEqual(epoch, 3)
                self.assertEqual(train.call_count, 3)
                self.assertFalse(model.training)

    def test_fixed_refit_rejects_validation(self):
        with self.assertRaisesRegex(ValueError, "must not use validation"):
            self.fit(epochs=2, va=self.va)

    def test_epoch_selection_requires_validation(self):
        with self.assertRaisesRegex(ValueError, "Validation required"):
            self.fit(epochs=None)

    def test_validation_starts_after_warmup(self):
        with patch.multiple(rf, MAX_EPOCHS=32, WARM=30), \
             patch.object(rf, "train_epoch") as train, \
             patch.object(rf, "person_rmse", return_value=1.) as score:

            model, epoch = self.fit(epochs=None, va=self.va)

        self.assertEqual(train.call_count, 32)
        self.assertEqual(score.call_count, 2)
        self.assertEqual(epoch, 31)

    def test_save_reload_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("FCN", "DCT"):
                with self.subTest(model=name):
                    self.p["model"] = name
                    model, epoch = self.fit()
                    path = Path(tmp)/f"{name}.pt"

                    restored = rr.save_model(
                        model, self.p, epoch, 2026, 0,
                        self.tr, self.te, path)

                    self.assertTrue(path.is_file())
                    self.assert_same_state(model, restored)
                    self.assertFalse(restored.training)

                    for idx in (self.tr, self.te):
                        raw, clipped, audit = rr.replay_partition(
                            model, restored, self.X, idx)

                        self.assertTrue(audit["replay_verified"])
                        self.assertLessEqual(audit["max_raw_error"], 1e-5)
                        self.assertLessEqual(audit["max_clipped_error"], 1e-5)
                        np.testing.assert_array_equal(
                            clipped, np.clip(raw, 90., 100.))

                    _, ckpt = rr.restore(path)
                    self.assertEqual(ckpt["params"], self.p)
                    self.assertEqual(ckpt["epoch"], epoch)
                    self.assertEqual(ckpt["seed"], 2026)
                    np.testing.assert_array_equal(
                        ckpt["train_indices"].numpy(), self.tr)
                    np.testing.assert_array_equal(
                        ckpt["test_indices"].numpy(), self.te)


if __name__ == "__main__":
    unittest.main(verbosity=2)
