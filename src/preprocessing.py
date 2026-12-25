
import numpy as np
from scipy.signal import butter, sosfiltfilt


def bandpass_filter(
    signal,
    sampling_rate=250,
    lowcut=0.5,
    highcut=40.0,
    order=4
):
    """
    Apply Butterworth bandpass filtering to a 1D ECG signal.
    """

    signal = np.asarray(signal, dtype=np.float32)

    if signal.ndim != 1:
        raise ValueError("ECG signal must be one-dimensional.")

    if not 0 < lowcut < highcut < sampling_rate / 2:
        raise ValueError("Invalid filter frequency settings.")

    sos = butter(
        order,
        [lowcut, highcut],
        btype="bandpass",
        fs=sampling_rate,
        output="sos"
    )

    return sosfiltfilt(sos, signal).astype(np.float32)


def segment_heartbeats(
    signal,
    r_peaks,
    sampling_rate=250,
    before_ms=200,
    after_ms=400
):
    """
    Extract heartbeat segments around detected R-peaks.

    Default segment:
        200 ms before R-peak
        400 ms after R-peak
        Total: 150 samples at 250 Hz

    Returns:
        Array with shape (number_of_beats, 150, 1)
    """

    signal = np.asarray(signal, dtype=np.float32)
    r_peaks = np.asarray(r_peaks, dtype=int)

    if signal.ndim != 1:
        raise ValueError("ECG signal must be one-dimensional.")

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
        return np.empty(
            (0, before + after, 1),
            dtype=np.float32
        )

    return np.asarray(segments, dtype=np.float32)[..., np.newaxis]


def normalize_segments(segments, epsilon=1e-8):
    """
    Apply per-segment Z-score normalization.

    Use this function only if it matches the normalization
    procedure used during model training.
    """

    segments = np.asarray(segments, dtype=np.float32)

    mean = np.mean(segments, axis=1, keepdims=True)
    std = np.std(segments, axis=1, keepdims=True)

    return (segments - mean) / (std + epsilon)
