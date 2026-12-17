"""Show the preselected spectral region and the trial-level streaming errors."""

import argparse
import json
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from rediscover import OUT, TEST, INDEX, split_contrast


def plot(run):
    result = json.loads((OUT / f"{run}_results.json").read_text())
    trials = result["trials"]
    col = int(result["preselected"]["patch"])
    sl = slice(256 * col, 256 * (col + 1))
    hz = result["center_hz"] + (INDEX[sl] - 2048) * 500
    x = hz / 1e6
    discovery = np.load(OUT / "discovery_contrast.npy")[sl]
    d = {k: np.array([r[k] for r in trials]) for k in ("group", "n", "y")}
    means = np.stack(
        [np.load(TEST / run / r["file"]).mean(0, dtype=float)[INDEX] for r in trials]
    )
    live = split_contrast(means - np.median(means, axis=1, keepdims=True), d)[0][sl]
    r = np.corrcoef(discovery, live)[0, 1]
    assert np.isclose(r, result["replication"]["selected_patch_r"])
    navy, green, orange = "#132F45", "#006E69", "#AD4A18"
    plt.rcParams.update(
        {
            "text.color": navy,
            "axes.labelcolor": navy,
            "axes.titlecolor": navy,
            "xtick.color": navy,
            "ytick.color": navy,
            "font.size": 10,
        }
    )
    fig = plt.figure(figsize=(12, 5.5))
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=(1.95, 1),
        left=0.08,
        right=0.976,
        bottom=0.23,
        top=0.76,
        wspace=0.33,
        hspace=0.15,
    )
    fig.text(
        0.05,
        0.905,
        "Keyboard center   /   Continuous test at 69.5 MHz",
        weight="bold",
        fontsize=18,
    )
    fig.text(
        0.05,
        0.839,
        "The selected 128 kHz region repeated in the average spectrum. Mixed workloads remained difficult to classify.",
        fontsize=11,
    )
    axes = [fig.add_subplot(gs[i, 0]) for i in range(2)]
    limit = max(0.2, 1.08 * max(abs(np.r_[discovery, live])))
    for ax, y, name, c in zip(
        axes, [discovery, live], ["Discovery", "Fresh stream"], [navy, green]
    ):
        ax.axhline(0, color="#b2bfca", lw=0.8)
        ax.plot(x, y, c=c, lw=1.15)
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(-limit, limit)
        ax.text(0.018, 0.83, name, color=c, weight="bold", transform=ax.transAxes)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#e6e9ed")
        ax.tick_params(length=0)
    axes[0].set_title(
        f"Mean compute minus memory (dB)    /    r = {r:.3f}",
        loc="left",
        weight="bold",
        pad=10,
    )
    axes[0].tick_params(labelbottom=False)
    axes[1].set_xlabel("Radio frequency (MHz)", labelpad=7)
    cm = fig.add_subplot(gs[:, 1])
    counts = np.array(result["results"]["selected"]["cm"])
    rates = counts / counts.sum(axis=1, keepdims=True)
    cm.imshow(
        rates,
        cmap=LinearSegmentedColormap.from_list("teal", ["#edf4f6", green]),
        vmin=0,
        vmax=1,
    )
    for (i, j), v in np.ndenumerate(counts):
        cm.text(
            j,
            i,
            str(v),
            ha="center",
            va="center",
            fontsize=16,
            weight="bold" if i == j else "normal",
            color="white" if rates[i, j] > 0.54 else navy,
        )
    cm.set_xticks(range(4), result["labels"])
    cm.set_yticks(range(4), result["labels"])
    cm.set_title("Fresh stream   /   28 trials", pad=10, weight="bold")
    cm.set_xlabel("Predicted workload", labelpad=7)
    cm.set_ylabel("Actual workload")
    cm.spines[:].set_visible(False)
    cm.tick_params(length=0)
    fig.text(
        0.05,
        0.055,
        "Left shows all 256 bins in the selected patch. The classifier uses grid bins across 1.536 MHz. Cell shading gives the fraction within each row.",
        fontsize=9.5,
    )
    fig.savefig(OUT / f"{run}_test.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    plot(p.parse_args().run)
