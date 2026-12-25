
import numpy as np
from scipy.signal import butter, sosfiltfilt


def bandpass_filter(signal, sampling_rate=250,
                    lowcut=0.5, highcut=40.0, order=4):
    """
    Apply Butterworth bandpass filter to ECG signal.
    """
    signal = np.asarray(signal, dtype=np.float32)

    if signal.ndim != 1:
        raise ValueError("ECG signal must be one-dimensional.")

    sos = butter(
        order,
        [lowcut, highcut],
        btype="bandpass",
        fs=sampling_rate,
        output="sos"
    )

    return sosfiltfilt(sos, signal)


def segment_heartbeats(signal, r_peaks,
                       sampling_rate=250,
                       before_ms=200,
                       after_ms=400):
    """
    Extract heartbeat segments around R-peaks.

    Each segment contains:
    - 200 ms before the R-peak
    - 400 ms after the R-peak
    """
    signal = np.asarray(signal, dtype=np.float32)
    r_peaks = np.asarray(r_peaks, dtype=int)

    before = int(sampling_rate * before_ms / 1000)
    after = int(sampling_rate * after_ms / 1000)

    segments = []

    for peak in r_peaks:
        start = peak - before
        end = peak + after

        if start < 0 or end > len(signal):
            continue

        segment = signal[start:end]

        if len(segment) == before + after:
            segments.append(segment)

    if not segments:
        return np.empty((0, before + after), dtype=np.float32)

    return np.asarray(segments, dtype=np.float32)


def normalize_segments(segments, epsilon=1e-8):
    """
    Z-score normalization for each heartbeat segment.
    """
    segments = np.asarray(segments, dtype=np.float32)

    mean = np.mean(segments, axis=1, keepdims=True)
    std = np.std(segments, axis=1, keepdims=True)

    return (segments - mean) / (std + epsilon)
