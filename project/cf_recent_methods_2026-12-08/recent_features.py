# recent_features.py
import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.stats import skew, kurtosis

EPS = 1e-12
CARDIAC_LOW, CARDIAC_HIGH = .67, 4.5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def moments(x):
    sd = np.std(x)
    return dict(
        mean=np.mean(x), std=sd,
        min=np.min(x), max=np.max(x),
        median=np.median(x), ptp=np.ptp(x),
        rms=np.sqrt(np.mean(x**2)),
        iqr=np.percentile(x, 75)-np.percentile(x, 25),
        skew=skew(x) if sd > EPS else 0.,
        kurtosis=kurtosis(x) if sd > EPS else 0.)

def derivative_features(x, fs):
    result = {}

    for order in (1, 2):
        d = np.diff(x, n=order)*fs**order
        prefix = f"d{order}_"

        result.update({
            prefix+"mean": np.mean(d),
            prefix+"std": np.std(d),
            prefix+"rms": np.sqrt(np.mean(d**2)),
            prefix+"min": np.min(d),
            prefix+"max": np.max(d),
            prefix+"abs_mean": np.mean(np.abs(d)),
            prefix+"zero_crossing": np.mean(d[:-1]*d[1:] < 0),
        })

    return result

def spectrum_features(x, fs):
    z = (x-np.mean(x))*np.hanning(len(x))
    f = np.fft.rfftfreq(len(x), d=1/fs)
    power = np.abs(np.fft.rfft(z))**2
    power[0] = 0.

    band = (f >= CARDIAC_LOW) & (f <= CARDIAC_HIGH)
    p, freq = power[band], f[band]
    total = p.sum()
    q = p/(total+EPS)
    centroid = np.sum(freq*q)

    return dict(
        cardiac_power=total,
        cardiac_fraction=total/(power.sum()+EPS),
        dominant_hz=freq[np.argmax(p)] if total > EPS else 0.,
        spectral_centroid=centroid,
        spectral_bandwidth=np.sqrt(np.sum(q*(freq-centroid)**2)),
        spectral_entropy=-np.sum(q*np.log(q+EPS))/np.log(len(q)),
        dominant_fraction=p.max()/(total+EPS))

def peak_features(x, fs, sos):
    ac = sosfiltfilt(sos, x)
    prominence = max(.25*np.std(ac), EPS)
    distance = max(1, int(np.ceil(fs/CARDIAC_HIGH)))

    peaks, props = find_peaks(
        ac, distance=distance, prominence=prominence)
    valleys, _ = find_peaks(
        -ac, distance=distance, prominence=prominence)

    ibi = np.diff(peaks)/fs
    result = dict(
        n_peaks=len(peaks), n_valleys=len(valleys),
        peak_rate_hz=len(peaks)/(len(x)/fs),
        ibi_available=float(len(ibi) > 0),
        ibi_mean=np.mean(ibi) if len(ibi) else 0.,
        ibi_std=np.std(ibi) if len(ibi) else 0.,
        ibi_cv=np.std(ibi)/(np.mean(ibi)+EPS) if len(ibi) else 0.,
        ibi_rmssd=np.sqrt(np.mean(np.diff(ibi)**2)) if len(ibi)>1 else 0.,
        prominence_mean=np.mean(props["prominences"]) if len(peaks) else 0.,
        prominence_std=np.std(props["prominences"]) if len(peaks) else 0.)

    return result

def channel_features(x, fs, sos):
    result = moments(x)
    result.update(derivative_features(x, fs))
    result.update(spectrum_features(x, fs))
    result.update(peak_features(x, fs, sos))
    return result


def row_features(row, fs, sos):
    result = {}

    for channel, x in zip(("red", "ir"), row):
        features = channel_features(x, fs, sos)
        result.update({f"{channel}_{k}": v for k, v in features.items()})

    return result

def extract(raw, fs=30):
    raw = np.asarray(raw, dtype=np.float64)
    require(raw.ndim == 3 and raw.shape[1:] == (2, 150),
            "Expected raw shape (N,2,150)")
    require(len(raw) > 0, "Empty input")
    require(fs == 30, "Expected 30 Hz")
    require(np.isfinite(raw).all(), "Nonfinite waveform")

    sos = butter(3, [CARDIAC_LOW, CARDIAC_HIGH],
                 btype="bandpass", fs=fs, output="sos")

    records = [row_features(row, fs, sos) for row in raw]
    names = list(records[0])
    X = np.asarray([[r[k] for k in names] for r in records],
                   dtype=np.float64)

    require(X.shape == (len(raw), len(names)), "Feature shape mismatch")
    require(len(names) == len(set(names)), "Duplicate feature names")
    require(np.isfinite(X).all(), "Nonfinite extracted features")

    return X, names
