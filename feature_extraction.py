"""Window-level signal features for exploratory RF measurement datasets."""
import numpy as np
from scipy.stats import kurtosis, skew
from analysis.psd import estimate_psd

def extract_features(iq, sample_rate, center_frequency_hz=0.0):
    iq = np.asarray(iq)
    if iq.ndim != 1 or iq.size < 16:
        raise ValueError("Each IQ window must be a 1-D array with >= 16 samples")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be > 0")

    amp = np.abs(iq).astype(np.float64)
    power = amp ** 2
    mean_power = float(np.mean(power))
    rms = float(np.sqrt(mean_power))
    f, pxx = estimate_psd(iq, sample_rate, nperseg=min(4096, iq.size),
                          center_frequency_hz=center_frequency_hz)
    p = np.maximum(pxx, 0)
    p_sum = float(np.sum(p))
    prob = p / p_sum if p_sum > 0 else np.full_like(p, 1 / len(p))
    positive = prob[prob > 0]
    spectral_entropy = float(-np.sum(positive * np.log2(positive)))

    # The strongest FFT/PSD bin is a descriptive feature, not source attribution.
    peak_idx = int(np.argmax(pxx))
    return {
        "mean_i": float(np.mean(iq.real)),
        "mean_q": float(np.mean(iq.imag)),
        "std_i": float(np.std(iq.real)),
        "std_q": float(np.std(iq.imag)),
        "mean_power": mean_power,
        "rms_amplitude": rms,
        "peak_amplitude": float(np.max(amp)),
        "std_amplitude": float(np.std(amp)),
        "crest_factor": float(np.max(amp) / (rms + 1e-15)),
        "amplitude_skewness": float(skew(amp, bias=False)) if amp.size > 2 else 0.0,
        "amplitude_excess_kurtosis": float(kurtosis(amp, fisher=True, bias=False)) if amp.size > 3 else 0.0,
        "spectral_entropy_bits": spectral_entropy,
        "peak_frequency_hz": float(f[peak_idx]),
        "peak_psd_linear_per_hz": float(pxx[peak_idx]),
        "spectral_mean_frequency_hz": float(np.sum(f * prob)),
        "spectral_bandwidth_hz": float(np.sqrt(np.sum(((f - np.sum(f * prob)) ** 2) * prob))),
    }
