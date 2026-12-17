"""Measure frequency averaging on the 2 mm development data, without labels."""

from collections import defaultdict
from contextlib import closing
from pathlib import Path
import sqlite3

import matplotlib.pyplot as plt
import numpy as np

from waterfall_dataset import load_power_db


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "captures" / "waterfall-dataset"


def plot_example(spectrum, coarse, center_hz):
    frequency = (center_hz + (np.arange(4096) - 2048) * 500) / 1e6
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    fig.subplots_adjust(left=.075, right=.975, top=.72, bottom=.2, wspace=.22)
    fig.suptitle("What survives 16-bin averaging?", x=.075, y=.97,
                 ha="left", fontsize=15, weight="bold")
    for ax, target in zip(axes, [221.254, 221.927]):
        view = np.abs(frequency - target) < .026
        ax.plot(frequency[view], spectrum[view], color="#006775", lw=1.6,
                label="Native 500 Hz bins")
        ax.step(frequency[view], coarse[view], where="mid", color="#c44b14",
                lw=2, label="8 kHz block means")
        ax.set_title(f"Near {target:.3f} MHz", loc="left", fontsize=11)
        ax.set_xlabel("Frequency (MHz)")
        ax.ticklabel_format(useOffset=False)
        ax.tick_params(labelsize=9, length=0)
        ax.set_xticks(target + np.arange(-2, 3) * .01)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dfe6e9")
    axes[0].set_ylabel("Time average (relative dB)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right",
               ncol=2, frameon=False, bbox_to_anchor=(.98, .99))
    fig.savefig(ROOT / "analysis" / "Waterfall_Resolution.png", dpi=180)
    plt.close(fig)


def main():
    uri = (DATA / "dataset.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        rows = db.execute("""
            SELECT center_hz, file_path FROM training_waterfalls
            WHERE height_mm = 2 AND capture_day = '2026-12-16'
              AND position = 'keyboard-right' AND orientation = 'horizontal'
              AND fft_size = 4096 AND bin_spacing_hz = 500
            ORDER BY center_hz, set_id, trial_number
        """).fetchall()
    if not rows:
        raise SystemExit("No matching development recordings.")
    index = np.arange(4096)
    valid = (index >= 448) & (index < 3648) & (abs(index - 2048) >= 32)
    drops = defaultdict(list)
    for hz, path in rows:
        spectrum = load_power_db(DATA / path).mean(axis=0, dtype=np.float64)
        coarse = spectrum.reshape(256, 16).mean(axis=1).repeat(16)
        peak = np.where(valid, spectrum, -np.inf).argmax()
        if hz == 221_677_000 and not drops[hz]:
            plot_example(spectrum, coarse, hz)
        drops[hz].append(spectrum[peak] - coarse[peak])
    for hz, values in drops.items():
        print(f"{hz} Hz, n={len(values)}, median drop {np.median(values):.2f} dB")
    print(f"All {len(rows)} files, median drop {np.median(np.concatenate(list(drops.values()))):.2f} dB")


if __name__ == "__main__":
    main()
