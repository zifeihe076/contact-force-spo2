# test_lit_features.py
import unittest

import numpy as np
import lit_features as lf


def synthetic_signals(fs=250., duration=20., frequency=1.2):
    t = np.arange(int(fs*duration), dtype=np.float64)/fs
    pulse = np.sin(2.*np.pi*frequency*t)

    red = 80.+4.*pulse
    ir = 100.+10.*pulse

    return t, red, ir


class TestLitFeatures(unittest.TestCase):

    def test_known_fft_R_and_rms_ratio(self):
        t, red, ir = synthetic_signals()
        r_fft, ratio = lf.features(t, red, ir)

        self.assertAlmostEqual(r_fft, .5, delta=.005)
        self.assertAlmostEqual(ratio, .4, delta=1e-6)

    def test_identical_channels(self):
        t, _, ir = synthetic_signals()
        r_fft, ratio = lf.features(t, ir, ir)

        self.assertAlmostEqual(r_fft, 1., places=10)
        self.assertAlmostEqual(ratio, 1., places=10)

    def test_channel_swap_reciprocity(self):
        t, red, ir = synthetic_signals()

        a, b = lf.features(t, red, ir)
        c, d = lf.features(t, ir, red)

        self.assertAlmostEqual(a*c, 1., places=8)
        self.assertAlmostEqual(b*d, 1., places=8)

    def test_channel_gain_invariance_of_R(self):
        t, red, ir = synthetic_signals()

        r1, q1 = lf.features(t, red, ir)
        r2, q2 = lf.features(t, 3.*red, 2.*ir)

        self.assertAlmostEqual(r1, r2, places=8)
        self.assertAlmostEqual(q2, 1.5*q1, places=8)

    def test_dc_offset_changes_R_not_rms_ratio(self):
        t, red, ir = synthetic_signals()

        r1, q1 = lf.features(t, red, ir)
        r2, q2 = lf.features(t, red+80., ir)

        self.assertAlmostEqual(r2, .5*r1, delta=.005)
        self.assertAlmostEqual(q1, q2, places=8)

    def test_ac_filter_rejects_out_of_band_components(self):
        t = np.arange(10000)/250.
        signal = (
            100.
            + 5.*np.sin(2.*np.pi*1.2*t)
            + 10.*np.sin(2.*np.pi*.1*t)
            + 10.*np.sin(2.*np.pi*20.*t))

        ac, _ = lf.filter_components(signal, 250.)
        interior = (t >= 5.) & (t < 35.)
        expected = 5.*np.sin(2.*np.pi*1.2*t[interior])

        self.assertLess(lf.rms(ac[interior]-expected), .15)

    def test_dc_filter_rejects_cardiac_component(self):
        t, _, ir = synthetic_signals()
        _, dc = lf.filter_components(ir, 250.)

        self.assertLess(lf.rms(dc[1250:-1250]-100.), .05)

    def test_fft_amplitude_recovery(self):
        t = np.arange(5000)/250.
        signal = 5.*np.sin(2.*np.pi*1.2*t)

        f, a = lf.fft_amplitude(signal, 250.)
        index = np.argmax(a)

        self.assertAlmostEqual(f[index], 1.2, places=10)
        self.assertAlmostEqual(a[index], 5., places=10)

    def test_nonuniform_timestamps_rejected(self):
        t, red, ir = synthetic_signals()
        t[100] += .001

        with self.assertRaises(ValueError):
            lf.features(t, red, ir)

    def test_duplicate_timestamp_rejected(self):
        t, red, ir = synthetic_signals()
        t[100] = t[99]

        with self.assertRaises(ValueError):
            lf.features(t, red, ir)

    def test_nonfinite_signal_rejected(self):
        t, red, ir = synthetic_signals()
        red[100] = np.nan

        with self.assertRaises(ValueError):
            lf.features(t, red, ir)

    def test_shape_mismatch_rejected(self):
        t, red, ir = synthetic_signals()

        with self.assertRaises(ValueError):
            lf.features(t, red[:-1], ir)

    def test_insufficient_sampling_frequency_rejected(self):
        t, red, ir = synthetic_signals(fs=8.)

        with self.assertRaises(ValueError):
            lf.features(t, red, ir)

    def test_constant_channel_rejected(self):
        t, red, ir = synthetic_signals()

        for signals in ((np.ones_like(red), ir),
                        (red, np.ones_like(ir))):
            with self.subTest():
                with self.assertRaises(ValueError):
                    lf.features(t, *signals)

    def test_insufficient_filter_length_rejected(self):
        t, red, ir = synthetic_signals()

        with self.assertRaises(ValueError):
            lf.features(t[:10], red[:10], ir[:10])

    def test_degenerate_denominator_rejected(self):
        with self.assertRaises(ValueError):
            lf.positive_ratio(1., 0., "test")

    def test_inputs_unchanged(self):
        t, red, ir = synthetic_signals()
        originals = [x.copy() for x in (t, red, ir)]

        lf.features(t, red, ir)

        for actual, expected in zip((t, red, ir), originals):
            np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
