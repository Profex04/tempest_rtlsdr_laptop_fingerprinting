"""Plot trial-level scores of a prospective center validation and its primary errors."""

import argparse
import json
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
from stream_features import DEST


def plot(run):
    log = json.loads((DEST / f"{run}_scores.json").read_text())
    results = log["results"]
    primary = log["primary"]
    items = {
        "local_comb": "Grid contrast",
        "local_masked": "Contrast off grid",
        "local_intact": "Contrast, all bins",
        "local_dynamic": "Dynamics off grid",
        "local_cnn": "CNN with local head",
        "local_level": "Median level",
        "cnn": "Right-side CNN",
        "comb": "Right-side kernel",
    }
    navy, teal, gold, light = "#132F45", "#006F73", "#B34B16", "#EAF1F2"
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": navy,
            "axes.labelcolor": navy,
            "xtick.color": navy,
            "ytick.color": navy,
        }
    )
    fig, (ax, cm) = plt.subplots(
        1, 2, figsize=(12, 5.6), gridspec_kw=dict(width_ratios=[1.25, 1])
    )
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.19, top=0.76, wspace=0.42)
    fig.text(
        0.035,
        0.91,
        "Keyboard center   /   Independent workload test",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.035,
        0.851,
        "2 mm horizontal   •   69.5 MHz   •   4 randomized blocks   •   One settled decision per trial",
    )
    y = np.arange(len(items))
    for metric, label, offset, color in [
        ("ba", "Balanced accuracy", -0.17, teal),
        ("active", "Active recall", 0.17, gold),
    ]:
        values = [results[k][metric] for k in items]
        bars = ax.barh(y + offset, values, height=0.29, color=color, label=label)
        ax.bar_label(bars, labels=[f"{x:.1%}" for x in values], padding=4, fontsize=9)
    ax.axvline(0.25, ls="--", color=navy, alpha=0.6, lw=1)
    ax.set_yticks(y, items.values())
    ax.get_yticklabels()[0].set_weight("bold")
    ax.set_xlim(0, 1.13)
    ax.set_xticks(np.arange(5) * 0.25)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.invert_yaxis()
    ax.legend(
        loc="lower left", bbox_to_anchor=(-0.03, 1), frameon=False, ncol=2, fontsize=10
    )
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=light)
    counts = np.array(results[primary]["cm"])
    frac = counts / counts.sum(axis=1, keepdims=True)
    cm.imshow(
        frac,
        cmap=LinearSegmentedColormap.from_list("scores", [light, teal]),
        vmin=0,
        vmax=1,
    )
    for (i, j), n in np.ndenumerate(counts):
        cm.text(
            j,
            i,
            str(n),
            ha="center",
            va="center",
            fontsize=16,
            color="white" if frac[i, j] > 0.58 else navy,
            weight="bold" if i == j else "normal",
        )
    cm.set_title("Grid contrast  /  Trial counts", pad=12, weight="bold", color=navy)
    cm.set_xticks(range(4), log["labels"])
    cm.set_yticks(range(4), log["labels"])
    cm.set_xlabel("Predicted", labelpad=8)
    cm.set_ylabel("Actual")
    for a in [ax, cm]:
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=6)
    fig.text(
        0.035,
        0.05,
        "Dashed line marks four-class chance. Active recall averages compute, memory and mixed. Shading shows the fraction within each row.",
        fontsize=10,
    )
    fig.savefig(DEST / f"{run}.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run")
    plot(ap.parse_args().run)
