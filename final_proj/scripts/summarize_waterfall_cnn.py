"""Create figures and set-level diagnostics from the saved CPU-readable predictions."""

from pathlib import Path
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from stream_models import randomization

OUT = Path(__file__).resolve().parents[1] / "analysis/cnn"
LABELS = ["Idle", "Compute", "Memory", "Mixed"]
MODELS = {
    "four": "Four tunings",
    "single": "One tuning",
    "shuffled": "One tuning, shuffled",
}
COLORS = ["#116A77", "#AE5012", "#665198"]


def unpack():
    trials = json.loads((OUT / "trials.json").read_text())
    y = np.array([r["label"] for r in trials])
    d = dict(
        y=y[56:],
        n=np.array([r["workers"] for r in trials[56:]]),
        group=np.array([r["set_id"] for r in trials[56:]]),
    )
    stats = {}
    curves = {}
    pred = {}
    details = []
    for name in MODELS:
        r = json.loads((OUT / name / "results.json").read_text())
        curves[name] = r
        with np.load(OUT / name / "predictions.npz") as a:
            assert np.array_equal(a["truth"], y)
            p = np.concatenate([a["dev"].mean(0), a["transfer"].mean(0)])
        assert np.allclose(p.sum(-1), 1, atol=1e-5)
        pred[name] = p.argmax(1)
        for i, row in enumerate(trials):
            details.append(
                dict(
                    variant=name,
                    split="development" if i < 56 else "transfer",
                    **row,
                    truth=LABELS[row["label"]],
                    prediction=LABELS[pred[name][i]],
                    **dict(zip(LABELS, p[i])),
                )
            )
    with (OUT / "trial_scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(details[0]))
        w.writeheader()
        w.writerows(details)
    controls = json.loads((OUT / "controls.json").read_text())
    for name, r in controls.items():
        pred[name] = np.array(r["predictions"])
    draws = np.random.default_rng(371).integers(0, 8, size=(20000, 8))
    # Every seven-trial set contains one idle plus two of each other class.
    for name, p in pred.items():
        correct = p == y
        per_set = ((1 + (y == 0).astype(int)) * correct).reshape(16, 7).sum(1) / 8
        st = dict(
            dev_ba=per_set[:8].mean(),
            transfer_ba=per_set[8:].mean(),
            per_set=per_set.tolist(),
        )
        st["transfer_interval"] = np.percentile(
            per_set[8:][draws].mean(1), [2.5, 97.5]
        ).tolist()
        st["transfer_correct"] = int(correct[56:].sum())
        st["transfer_by_workers"] = {
            str(n): float(correct[56:][d["n"] == n].mean()) for n in (2, 4)
        }
        st["transfer_p"] = randomization(d, p[56:])
        if name in MODELS:
            assert abs(st["transfer_ba"] - curves[name]["transfer"]["ba"]) < 1e-7
            st["transfer_seed_ba"] = [r["ba"] for r in curves[name]["transfer_seeds"]]
        stats[name] = st
    deltas = {}
    for a, b in [
        ("single", "shuffled"),
        ("four", "four_stats"),
        ("single", "single_static"),
        ("four", "single"),
    ]:
        diff = np.array(stats[a]["per_set"]) - stats[b]["per_set"]
        deltas[a + " minus " + b] = dict(
            dev=diff[:8].mean(),
            dev_fold_wins=int((diff[:8].reshape(4, 2).mean(1) > 0).sum()),
            transfer=diff[8:].mean(),
            interval=np.percentile(diff[8:][draws].mean(1), [2.5, 97.5]).tolist(),
        )
    (OUT / "diagnostics.json").write_text(
        json.dumps(dict(scores=stats, deltas=deltas), indent=2) + "\n"
    )
    return curves, stats


def figure(curves, stats):
    fig = plt.figure(figsize=(12, 7.9), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(0.86, 1.15), hspace=0.13, wspace=0.045)
    fig.suptitle(
        "Waterfall CNN   /   Cross-height evaluation",
        x=0.012,
        ha="left",
        weight="bold",
        fontsize=16,
    )
    for j, (key, title) in enumerate(MODELS.items()):
        r = curves[key]
        ax = fig.add_subplot(grid[0, j])
        x = np.arange(1, 61)
        ax.plot(x, r["mean_train_loss"], c="#8698A4", label="Train", lw=1.7)
        ax.plot(x, r["mean_val_loss"], c=COLORS[j], label="Validation", lw=2)
        ax.scatter(
            r["epochs"],
            r["mean_val_loss"][r["epochs"] - 1],
            s=42,
            c=COLORS[j],
            edgecolors="white",
            zorder=5,
        )
        ax.axvline(r["epochs"], ls=":", c=COLORS[j], lw=1)
        ax.set_title(title, loc="left", weight="bold", fontsize=12)
        ax.set_xlabel(f"Epoch · selected {r['epochs']}")
        ax.set_ylim(
            0,
            max(max(a["mean_val_loss"] + a["mean_train_loss"]) for a in curves.values())
            * 1.05,
        )
        ax.set_xlim(0, 61)
        ax.grid(axis="y", color="#e3eaed")
        ax.spines[:].set_visible(False)
        if j == 0:
            ax.legend(ncol=2, loc="lower left", frameon=False, fontsize=9)
            ax.set_ylabel("Class-balanced log loss")
        ax = fig.add_subplot(grid[1, j])
        cm = np.array(r["transfer"]["cm"])
        frac = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
        for row in range(4):
            for col in range(4):
                ax.text(
                    col,
                    row,
                    str(cm[row, col]),
                    ha="center",
                    va="center",
                    size=14,
                    color="white" if frac[row, col] > 0.57 else "#132e40",
                    weight="bold" if row == col else "normal",
                )
        ax.set_xticks(range(4), LABELS, fontsize=9)
        ax.set_yticks(range(4), LABELS, fontsize=9)
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Predicted label")
        if j == 0:
            ax.set_ylabel("Recorded label")
        ax.set_title(
            f"10 mm   ·   {100 * stats[key]['transfer_ba']:.1f}% balanced accuracy",
            size=11,
            pad=10,
        )
    fig.supxlabel(
        "Loss curves average four 2 mm folds and three seeds. Each matrix shows 56 transfer trials, shaded by within-class recall.",
        size=10,
    )
    fig.savefig(OUT / "training.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    figure(*unpack())
