# lit_features.py
import numpy as np
from scipy.signal import butter, sosfiltfilt

AC_LOW = .67
AC_HIGH = 4.5
AC_ORDER = 4
DC_CUTOFF = .67
DC_ORDER = 6
EPS = 1e-12
UNIFORM_RTOL = 1e-5


def require(condition, message):
    if not condition:
        raise ValueError(message)

def validate_inputs(t, red, ir):
    t, red, ir = [
        np.asarray(x, dtype=np.float64) for x in (t, red, ir)]

    require(t.ndim == 1 and len(t) >= 3, "Invalid timestamps")
    require(red.shape == ir.shape == t.shape, "Shape mismatch")
    require(all(np.isfinite(x).all() for x in (t, red, ir)),
            "Nonfinite input")

    dt = np.diff(t)
    require(np.all(dt > 0.), "Nonincreasing timestamps")

    step = float(np.median(dt))
    require(np.allclose(dt, step, atol=0., rtol=UNIFORM_RTOL),
            "Nonuniform timestamps")

    fs = 1./step
    require(np.isfinite(fs) and fs/2. > AC_HIGH,
            "Insufficient sampling frequency")

    return t, red, ir, fs

def filter_components(signal, fs):
    ac_sos = butter(
        AC_ORDER, [AC_LOW, AC_HIGH],
        btype="bandpass", fs=fs, output="sos")

    dc_sos = butter(
        DC_ORDER, DC_CUTOFF,
        btype="lowpass", fs=fs, output="sos")

    ac = sosfiltfilt(ac_sos, signal)
    dc = sosfiltfilt(dc_sos, signal)

    require(ac.shape == dc.shape == signal.shape,
            "Filtered shape mismatch")
    require(np.isfinite(ac).all() and np.isfinite(dc).all(),
            "Nonfinite filtered components")

    return ac, dc

def rms(x):
    x = np.asarray(x, dtype=np.float64)
    require(x.size > 0 and np.isfinite(x).all(), "Invalid RMS input")

    value = float(np.sqrt(np.mean(np.square(x))))
    require(np.isfinite(value), "Nonfinite RMS")

    return value


def positive_ratio(numerator, denominator, name):
    require(np.isfinite([numerator, denominator]).all(),
            f"Nonfinite {name} components")
    require(numerator > EPS and denominator > EPS,
            f"Degenerate {name} components")

    value = float(numerator/denominator)
    require(np.isfinite(value) and value > 0., f"Invalid {name}")

    return value

def fft_amplitude(signal, fs):
    signal = np.asarray(signal, dtype=np.float64)
    n = len(signal)

    frequencies = np.fft.rfftfreq(n, d=1./fs)
    amplitude = np.abs(np.fft.rfft(signal-np.mean(signal)))/n

    # Convert to a one-sided amplitude spectrum.
    amplitude[1:] *= 2.
    if n % 2 == 0:
        amplitude[-1] *= .5

    mask = (frequencies >= AC_LOW) & (frequencies <= AC_HIGH)

    require(mask.any(), "No FFT bins in cardiac band")
    require(np.isfinite(amplitude).all(), "Nonfinite FFT spectrum")

    return frequencies[mask], amplitude[mask]

def fft_R(red_ac, ir_ac, red_dc, ir_dc, fs):
    fr, ar = fft_amplitude(red_ac, fs)
    fi, ai = fft_amplitude(ir_ac, fs)

    np.testing.assert_array_equal(fr, fi)

    # Use the same cardiac frequency for both channels.
    index = int(np.argmax(ai))

    red_amp = float(ar[index])
    ir_amp = float(ai[index])

    red_baseline = abs(float(np.mean(red_dc)))
    ir_baseline = abs(float(np.mean(ir_dc)))

    red_pi = positive_ratio(red_amp, red_baseline, "red FFT PI")
    ir_pi = positive_ratio(ir_amp, ir_baseline, "IR FFT PI")

    return positive_ratio(red_pi, ir_pi, "FFT R")

def features(t, red, ir):
    t, red, ir, fs = validate_inputs(t, red, ir)

    require(np.ptp(red) > EPS, "Constant red signal")
    require(np.ptp(ir) > EPS, "Constant IR signal")

    red_ac, red_dc = filter_components(red, fs)
    ir_ac, ir_dc = filter_components(ir, fs)

    r_fft = fft_R(red_ac, ir_ac, red_dc, ir_dc, fs)

    ac_rms_ratio = positive_ratio(
        rms(red_ac), rms(ir_ac), "AC RMS red/IR ratio")

    return r_fft, ac_rms_ratio


# Returns:
#   FFT R = (FFT_ACred / DCred) / (FFT_ACir / DCir)
#   AC RMS ratio = RMS(ACred) / RMS(ACir)
