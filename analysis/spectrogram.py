"""Spectrogram generation for complex IQ recordings."""
import numpy as np
from scipy import signal

def calculate_spectrogram(iq, sample_rate, nperseg=2048, noverlap=1536,
                          center_frequency_hz=0.0):
    """Return time (s), absolute frequency (Hz), and PSD (linear/Hz)."""
    iq = np.asarray(iq)
    if iq.ndim != 1 or iq.size == 0:
        raise ValueError("iq must be a non-empty 1-D array")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be > 0")
    nperseg = min(int(nperseg), iq.size)
    if nperseg < 2:
        raise ValueError("At least two samples are required")
    noverlap = min(int(noverlap), nperseg - 1)
    f, t, sxx = signal.spectrogram(
        iq, fs=sample_rate, window="hann", nperseg=nperseg,
        noverlap=noverlap, return_onesided=False, mode="psd",
        scaling="density", detrend=False
    )
    return t, np.fft.fftshift(f) + float(center_frequency_hz), np.fft.fftshift(sxx, axes=0)

def plot_spectrogram(iq, sample_rate, output_path=None, nperseg=2048,
                     noverlap=1536, center_frequency_hz=0.0, show=True):
    import matplotlib.pyplot as plt
    t, f, sxx = calculate_spectrogram(
        iq, sample_rate, nperseg, noverlap, center_frequency_hz
    )
    sxx_db = 10 * np.log10(np.maximum(sxx, np.finfo(float).tiny))
    fig, ax = plt.subplots(figsize=(12, 6))
    mesh = ax.pcolormesh(t, f / 1e6, sxx_db, shading="auto")
    ax.set(xlabel="Time (seconds)", ylabel="Frequency (MHz)",
           title="IQ recording — spectrogram")
    fig.colorbar(mesh, ax=ax, label="PSD (dB relative to full-scale²/Hz)")
    fig.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=180)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return t, f, sxx
