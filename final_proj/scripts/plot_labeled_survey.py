"""Plot the collected spectra, paired contrasts and classifier scores."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from analyze_labeled_survey import (
    REFERENCE_FAR,
    contrast_features,
    decision_scores,
    read_session,
    select_bands,
)


INK = "#172B3B"
MUTED = "#526674"
GRID = "#DCE5EB"
DISCOVERY = "#3564A5"
VALIDATION = "#B55126"
COMPUTE = "#0B7080"
MEMORY = "#984963"


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "figure.dpi": 120,
        "savefig.dpi": 180,
    })


def save(fig, directory, name):
    path = directory / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white", pad_inches=0.25)
    plt.close(fig)
    print(path)


def plot_spectrum(freq, discovery, validation, centers, directory):
    display_width = round(500_000 / np.median(np.diff(freq)))
    keep = freq.size // display_width * display_width
    frequencies = freq[:keep].reshape(-1, display_width).mean(axis=-1) / 1e6
    coarse = [
        np.median(power[..., :keep].reshape(*power.shape[:-1], -1, display_width), axis=-1)
        for power in (discovery, validation)
    ]
    combined = np.concatenate(coarse).reshape(-1, len(frequencies))
    low, median, high = np.percentile(combined, [10, 50, 90], axis=0)
    fig, (spectrum, contrast) = plt.subplots(2, 1, sharex=True, figsize=(11, 6.4))
    fig.subplots_adjust(top=0.86, bottom=0.12, left=0.105, right=0.98, hspace=0.38)
    fig.text(0.105, 0.955, "The 1–301 MHz workload survey", fontsize=19, weight="bold")
    fig.text(0.105, 0.907, "56 labeled sweeps · roughly 0.5 MHz display bins", color=MUTED)

    spectrum.set_title("Recorded spectrum across all sweeps", fontsize=12)
    spectrum.fill_between(frequencies, low, high, color=DISCOVERY, alpha=0.18, label="10th–90th percentiles")
    spectrum.plot(frequencies, median, color=DISCOVERY, linewidth=1.2, label="Median sweep")
    spectrum.set_ylabel("Relative RF level (dB)")
    spectrum.legend(frameon=False, loc="upper right", ncol=2, fontsize=9)

    contrast.set_title("Raw power difference within matched workload pairs", fontsize=12)
    contrast.axhline(0, color=MUTED, linewidth=0.9, zorder=0)
    for levels, name, color in zip(coarse, ("Discovery", "Validation"), (DISCOVERY, VALIDATION)):
        paired = levels[:, :, 1] - levels[:, :, 0]
        contrast.plot(frequencies, paired.mean(axis=(0, 1)), color=color, lw=1.0, alpha=0.9, label=name)
    contrast.set(
        xlim=(1, 301), xlabel="Frequency (MHz)", ylabel="Memory − compute (dB)",
    )
    contrast.legend(frameon=False, loc="upper right", ncol=2, fontsize=9)

    for ax in (spectrum, contrast):
        ax.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.7)
        ax.set_axisbelow(True)
        for center in centers / 1e6:
            ax.axvline(center, color=MUTED, lw=0.85, alpha=0.40, linestyle="--", zorder=0)
    fig.text(0.105, 0.025, "Dashed guides mark the six discovery band centers.", color=MUTED, fontsize=9)
    save(fig, directory, "sdr-labeled-sweep-spectrum")


def plot_band_effects(train, test, centers, worker_counts, directory):
    paired = [data[:, :, 1] - data[:, :, 0] for data in (train, test)]
    rows = np.arange(centers.size)
    stayed_same = (np.sign(paired[0].mean(axis=0)) == np.sign(paired[1].mean(axis=0))).all(axis=0)
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(11, 5.8))
    fig.subplots_adjust(top=0.73, bottom=0.18, left=0.175, right=0.97, wspace=0.10)
    fig.text(0.07, 0.95, "Workload contrasts by selected band", fontsize=18, weight="bold")
    fig.text(0.07, 0.895, "Paired local contrast changes at the six bands in discovery rank order", color=MUTED)
    for level, ax in enumerate(axes):
        ax.set_title(f"{worker_counts[level]} workers", fontsize=12, pad=9)
        for row in rows[stayed_same]:
            ax.axhspan(row - 0.43, row + 0.43, color="#F3F6F9", zorder=0)
        ax.axvline(0, color=MUTED, linestyle="--", linewidth=0.9, zorder=1)
        for differences, offset, color in zip(paired, (-0.16, 0.16), (DISCOVERY, VALIDATION)):
            values = differences[:, level]
            jitter = np.linspace(-0.055, 0.055, values.shape[0])[:, None]
            positions = np.broadcast_to(rows + offset + jitter, values.shape)
            ax.scatter(values, positions, color=color, s=15, alpha=0.25, linewidths=0, zorder=2)
            ax.scatter(values.mean(axis=0), rows + offset, color=color, s=62, edgecolors="white", zorder=3)
        ax.grid(axis="x", color=GRID, linewidth=0.7, alpha=0.7)
        ax.set_axisbelow(True)
        ax.set_ylim(centers.size - 0.48, -0.48)
    axes[0].set_yticks(rows, [f"{hz / 1e6:.3f}" for hz in centers])
    axes[0].set_ylabel("Band center (MHz)")
    fig.supxlabel("Memory − compute in local band contrast (dB)", fontsize=11, y=0.087)
    fig.legend(
        handles=[
            Line2D([], [], color=color, marker="o", linestyle="none", markeredgecolor="none", label=label)
            for label, color in (("Discovery", DISCOVERY), ("Validation", VALIDATION))
        ],
        loc="upper left", bbox_to_anchor=(0.064, 0.867), frameon=False, ncol=2, fontsize=10,
    )
    note = "Small dots show pairs. Large dots show means."
    if stayed_same.any():
        note += " Shading marks bands that kept the same direction at both worker counts."
    fig.text(0.07, 0.025, note, fontsize=9, color=MUTED)
    save(fig, directory, "sdr-labeled-sweep-band-effects")


def plot_decisions(train, test, directory):
    scores = [decision_scores(train, features) for features in (train, test)]
    outcomes = [score >= 0 for score in scores]
    valid_correct = outcomes[1] == np.array([False, True])
    extent = 1.13 * max(np.max(np.abs(score)) for score in scores)
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(11, 4.8))
    fig.subplots_adjust(top=0.70, bottom=0.23, left=0.14, right=0.97, wspace=0.12)
    fig.text(0.065, 0.95, "Learned classifier scores by workload", fontsize=18, weight="bold")
    fig.text(
        0.065, 0.878, f"Six-band model · {valid_correct.sum()}/{valid_correct.size} correct on validation",
        color=MUTED,
    )
    for ax, score, name in zip(axes, scores, ("Discovery · used for fitting", "Validation · held out")):
        ax.set_title(name, fontsize=12, pad=9)
        ax.axvspan(-extent, 0, color=COMPUTE, alpha=0.08, zorder=0)
        ax.axvspan(0, extent, color=MEMORY, alpha=0.08, zorder=0)
        ax.axvline(0, color=INK, linestyle="--", lw=1.0, zorder=1)
        for label, color in enumerate((COMPUTE, MEMORY)):
            for level, (marker, offset) in enumerate((("o", -0.095), ("D", 0.095))):
                values = score[:, level, label]
                positions = label + offset + np.linspace(-0.055, 0.055, values.size)
                ax.scatter(values, positions, color=color, marker=marker, s=45,
                           edgecolors="white", linewidths=0.65, alpha=0.88, zorder=2)
        for x, caption, color in ((0.25, "Predict compute", COMPUTE), (0.75, "Predict memory", MEMORY)):
            ax.text(x, 0.08, caption, color=color, transform=ax.transAxes, ha="center", fontsize=9)
        ax.set(xlim=(-extent, extent), ylim=(1.55, -0.44), xlabel="Model score")
    axes[0].set_yticks([0, 1], ["Compute", "Memory"])
    axes[0].set_ylabel("Actual workload")
    fig.legend(
        handles=[
            Line2D([], [], color=MUTED, marker=marker, linestyle="none", label=label)
            for label, marker in (("2 workers", "o"), ("4 workers", "D"))
        ],
        loc="upper left", bbox_to_anchor=(0.059, 0.845), frameon=False, ncol=2, fontsize=10,
    )
    fig.text(0.065, 0.045, "Each dot is one sweep. The dashed line is the decision cutoff at zero.", color=MUTED, fontsize=9)
    save(fig, directory, "sdr-labeled-sweep-decision-scores")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("discovery")
    parser.add_argument("validation")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    discovery = read_session(args.discovery, "discovery")
    validation = read_session(args.validation, "validation")
    freq = discovery["freq_hz"]
    for name in ("freq_hz", "worker_counts"):
        if not np.array_equal(discovery[name], validation[name]):
            raise ValueError(f"{name} differs between discovery and validation")
    bins = np.arange(REFERENCE_FAR, len(freq) - REFERENCE_FAR)
    train = contrast_features(discovery["power_db"], bins)
    centers = np.tile(freq[bins], train.shape[-1] // bins.size)
    selected, _, _ = select_bands(train, centers)
    test = contrast_features(validation["power_db"], bins)[..., selected]
    style()
    plot_spectrum(freq, discovery["power_db"], validation["power_db"], centers[selected], args.output_dir)
    plot_band_effects(train[..., selected], test, centers[selected], discovery["worker_counts"], args.output_dir)
    plot_decisions(train[..., selected], test, args.output_dir)


if __name__ == "__main__":
    main()
