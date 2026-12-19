"""Welch PSD estimation for complex IQ recordings."""
import numpy as np
from scipy import signal

def estimate_psd(iq, sample_rate, nperseg=4096, noverlap=None,
                 window="hann", center_frequency_hz=0.0):
    """Return absolute frequency (Hz) and PSD (linear power/Hz).

    PSD is referenced to the numeric scale of the IQ samples. It is not dBm
    unless the receiver chain has been calibrated.
    """
    iq = np.asarray(iq)
    if iq.ndim != 1 or iq.size == 0:
        raise ValueError("iq must be a non-empty 1-D array")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be > 0")
    nperseg = min(int(nperseg), iq.size)
    if nperseg < 2:
        raise ValueError("At least two samples are required")
    if noverlap is None:
        noverlap = nperseg // 2
    noverlap = min(int(noverlap), nperseg - 1)

    f, pxx = signal.welch(
        iq, fs=sample_rate, window=window, nperseg=nperseg,
        noverlap=noverlap, return_onesided=False, scaling="density",
        detrend=False
    )
    f = np.fft.fftshift(f) + float(center_frequency_hz)
    pxx = np.fft.fftshift(pxx)
    return f, pxx

def plot_psd(iq, sample_rate, output_path=None, nperseg=4096,
             center_frequency_hz=0.0, show=True):
    import matplotlib.pyplot as plt
    f, pxx = estimate_psd(iq, sample_rate, nperseg=nperseg,
                          center_frequency_hz=center_frequency_hz)
    pxx_db = 10 * np.log10(np.maximum(pxx, np.finfo(float).tiny))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(f / 1e6, pxx_db)
    ax.set(xlabel="Frequency (MHz)", ylabel="PSD (dB relative to full-scale²/Hz)",
           title="IQ recording — Welch power spectral density")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=180)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return f, pxx
