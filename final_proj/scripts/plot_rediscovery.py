"""Plot exploratory keyboard-center rediscovery results from screen.json."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "analysis" / "rediscovery" / "screen.json"
DEST = ROOT / "analysis" / "rediscovery" / "screen.png"


def main():
    data = json.loads(SOURCE.read_text())
    bands = data["bands"]
    modes = ("intact", "masked", "comb")
    colors = {"intact": "#426A8C", "masked": "#B46B3B", "comb": "#168178"}
    navy, muted, grid = "#172B3B", "#526674", "#DCE5EB"
    labels = [f"{b['hz'] / 1e6:.3f}" for b in bands]
    x = np.arange(len(bands))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": navy,
            "axes.labelcolor": navy,
            "xtick.color": muted,
            "ytick.color": muted,
        }
    )
    fig, (score, patches) = plt.subplots(
        1, 2, figsize=(12, 5.8), gridspec_kw={"width_ratios": [1, 1.25]}
    )
    fig.subplots_adjust(left=0.085, right=0.98, top=0.78, bottom=0.30, wspace=0.32)
    fig.suptitle(
        "Keyboard-center frequency rediscovery",
        x=0.09,
        ha="left",
        fontsize=18,
        weight="bold",
        color=navy,
    )
    fig.text(
        0.09,
        0.89,
        "Exploratory results across the four original tunings",
        color=muted,
        fontsize=11,
    )

    width = 0.23
    for j, mode in enumerate(modes):
        vals = [b["modes"][mode]["active"] for b in bands]
        score.bar(x + (j - 1) * width, vals, width, color=colors[mode], label=mode)
    score.axhline(1 / 3, color=navy, linestyle="--", linewidth=1, label="1/3 reference")
    score.set_title("Discovery active recall", loc="left", weight="bold")
    score.set_ylabel("Recall across active classes")
    score.set_ylim(0, 1)
    score.yaxis.set_major_formatter(PercentFormatter(1))
    score.set_xticks(x, labels)
    score.set_xlabel("Tuner center (MHz)")
    score.legend(frameon=False, fontsize=9, ncol=2)

    offsets = (np.array(bands[0]["patch_centers_hz"]) - bands[0]["hz"]) / 1e6
    matrix = np.asarray([b["patch_r"] for b in bands], dtype=float)
    if matrix.shape != (len(bands), 12):
        raise ValueError("Each band must contain 12 patch_r values")
    image = patches.imshow(
        matrix, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest"
    )
    patches.set_title(
        "Compute–memory contrast reproducibility", loc="left", weight="bold"
    )
    patches.set_yticks(x, labels)
    patches.set_ylabel("Tuner center (MHz)")
    patches.set_xticks(
        np.arange(12), [f"{v:+.3f}" for v in offsets], rotation=45, ha="right"
    )
    patches.set_xlabel("Patch offset from tuner center (MHz)")
    cb = fig.colorbar(image, ax=patches, fraction=0.045, pad=0.03)
    cb.set_label("Correlation r")

    for ax in (score, patches):
        ax.spines[["top", "right"]].set_visible(False)
        if ax is score:
            ax.grid(axis="y", color=grid, linewidth=0.7, alpha=0.8)
        ax.set_axisbelow(True)
    chosen = data.get("chosen")
    if chosen:
        fig.text(
            0.09,
            0.11,
            f"Selected {chosen['hz'] / 1e6:.3f} MHz / {chosen['mode']}",
            weight="bold",
            color=navy,
        )
    fig.text(
        0.09,
        0.055,
        "Each block held out once across 24 active trials. Each 128 kHz patch compares compute minus memory in the first and last two blocks.",
        color=muted,
        fontsize=9,
    )
    DEST.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(DEST, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(DEST)


if __name__ == "__main__":
    main()
