"""Basic descriptive statistics for complex IQ recordings."""
import numpy as np

def calculate_statistics(iq):
    iq = np.asarray(iq)
    if iq.ndim != 1 or iq.size == 0:
        raise ValueError("iq must be a non-empty 1-D array")
    amplitude = np.abs(iq)
    power = amplitude ** 2
    return {
        "sample_count": int(iq.size),
        "mean_i": float(np.mean(iq.real)),
        "mean_q": float(np.mean(iq.imag)),
        "std_i": float(np.std(iq.real)),
        "std_q": float(np.std(iq.imag)),
        "mean_power": float(np.mean(power)),
        "rms_amplitude": float(np.sqrt(np.mean(power))),
        "peak_amplitude": float(np.max(amplitude)),
        "std_amplitude": float(np.std(amplitude)),
        "crest_factor": float(np.max(amplitude) / (np.sqrt(np.mean(power)) + 1e-15)),
    }
