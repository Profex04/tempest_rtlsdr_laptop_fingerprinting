"""Exploratory analyses after the transfer test, separate from live scoring."""

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from stream_band_analysis import (
    contrast,
    FEATURES,
    BANDS,
    DATA,
    INDEX,
    OUT,
    load,
    records,
)
from waterfall_dataset import load_power_db
from stream_models import KINDS, fit, score, predict, design
from stream_live import live_features


def grouped(d, x, k=0, reg=0.1):
    p = np.empty_like(d["y"])
    for g in np.unique(d["group"]):
        mask = d["group"] == g
        p[mask] = predict(fit(x[~mask], d["y"][~mask], k, reg), x[mask])
    return score(d, p)


def diagnostic(cache):
    table = json.loads((OUT / "stream_selection.json").read_text())
    result = {}
    for b in BANDS:
        a, d = [load(cache, h, b) for h in (2, 10)]
        result[b] = {}
        for kind in KINDS:
            r = next(r for r in table if r["band"] == b and r["kind"] == kind)
            x, z = design(a, kind), design(d, kind)
            p = predict(fit(x, a["y"], r["k"], r["reg"]), z)
            result[b][kind] = dict(
                dev=r["ba"],
                transfer=score(d, p),
                within10=grouped(d, z, r["k"], r["reg"]),
            )
    a, d = [load(cache, h, BANDS[0]) for h in (2, 10)]
    contrasts = {}
    for key in FEATURES:
        x, z = [contrast(u, key).mean(0) for u in (a, d)]
        contrasts[key] = dict(
            corr=np.corrcoef(x, z)[0, 1],
            rms2=float(np.sqrt(np.mean(x * x))),
            rms10=float(np.sqrt(np.mean(z * z))),
        )
    windows = {k: [] for k in ("1s", "2s", "4s", "8s", "8s shuffled")}
    rng = np.random.default_rng(289)
    for r in records(10):
        if r["center_hz"] != BANDS[0]:
            continue
        x = np.ascontiguousarray(load_power_db(DATA / r["file_path"])[:, INDEX])
        for t in (1, 2, 4, 8):
            windows[f"{t}s"].append(live_features(x[-125 * t :])[0][0])
        windows["8s shuffled"].append(live_features(x[rng.permutation(len(x))])[0][0])
    assert np.allclose(windows["8s"], design(d, "mean_envelope"))
    durations = {key: grouped(d, np.stack(val)) for key, val in windows.items()}
    # Same ridge penalty, same 10 mm split. Average columns only in the coarse control.
    for bins in (1, 8, 16):
        x = d["mean"].reshape(len(d["y"]), -1, bins).mean(2)
        durations[f"static {bins} bins"] = grouped(d, x)
    print(
        "within 10 mm",
        [
            (k, round(v["ba"] * 100, 1), round(v["active"] * 100, 1))
            for k, v in durations.items()
        ],
    )
    split = {}
    for height, u in [(2, a), (10, d)]:
        delta = contrast(u, "mean")
        early, late = delta[:4].mean(0), delta[4:].mean(0)
        per_bin = {}
        for target in (68935497, 68999497, 69391497):
            i = np.argmin(abs(BANDS[0] + (INDEX - 2048) * 500 - target))
            per_bin[target] = delta[:, i].tolist()
        split[height] = dict(
            half_correlation=np.corrcoef(early, late)[0, 1], by_set_db=per_bin
        )
    comb = {}
    for key, delta in [
        ("2mm", contrast(a, "mean")),
        ("10mm_first2", contrast(d, "mean")[:2]),
        ("10mm_last6", contrast(d, "mean")[2:]),
    ]:
        strongest = np.argsort(-abs(delta.mean(0)))[:50]
        comb[key] = np.bincount(INDEX[strongest] % 16, minlength=16).tolist()
    report = dict(
        band_checks=result,
        contrast=contrasts,
        windows=durations,
        split=split,
        top50_by_bin_modulo16=comb,
    )
    (OUT / "stream_diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")
    make_plot(a, d, durations)


def make_plot(a, d, durations):
    fig, ax = plt.subplots(
        2, 1, figsize=(10, 6.4), gridspec_kw={"height_ratios": [1.25, 1]}
    )
    fig.subplots_adjust(left=0.094, right=0.97, top=0.89, bottom=0.10, hspace=0.57)
    fig.suptitle(
        "One continuous tuning at 69.5 MHz",
        x=0.094,
        y=0.986,
        ha="left",
        weight="bold",
        size=16,
    )
    for h, color, u in [(2, "#0C6380", a), (10, "#C35A20", d)]:
        y = contrast(u, "mean").mean(0)
        freq = (BANDS[0] + (INDEX - 2048) * 500) * 1e-6
        for i in (0, 1536):
            ax[0].plot(
                freq[i : i + 1536],
                y[i : i + 1536],
                lw=0.8,
                color=color,
                label=f"{h} mm" if not i else None,
            )
    ax[0].set(
        xlim=(68.72, 70.28), xlabel="Frequency (MHz)", ylabel="Memory − compute (dB)"
    )
    ax[0].axvspan(69.492, 69.508, color="#9FA5A8", alpha=0.3)
    ax[0].legend(ncol=2, loc="lower right", frameon=False)
    ax[0].set_title(
        "Workload contrast at 500 Hz spacing, averaged across eight sets per height",
        loc="left",
        size=11,
    )
    keys = list(durations)[:5]
    for j, (key, color, label) in enumerate(
        [("ba", "#0C6380", "Four classes"), ("active", "#C35A20", "Active trials only")]
    ):
        vals = [durations[k][key] * 100 for k in keys]
        bars = ax[1].bar(
            np.arange(len(keys)) + 0.18 * (2 * j - 1),
            vals,
            width=0.34,
            color=color,
            label=label,
        )
        ax[1].bar_label(bars, fmt="%.1f", fontsize=9, padding=2)
    ax[1].set_xticks(np.arange(len(keys)), keys)
    ax[1].set_ylim(0, 85)
    ax[1].set_ylabel("Mean recall (%)")
    ax[1].legend(ncol=2, loc="upper left", frameon=False)
    ax[1].set_title(
        "Fixed 10 mm placement  ·  exploratory leave-one-set-out results, 56 archived trials",
        loc="left",
        size=11,
    )
    for axis in ax:
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    fig.savefig(OUT / "Stream_Diagnostics.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    diagnostic(parser.parse_args().cache)
