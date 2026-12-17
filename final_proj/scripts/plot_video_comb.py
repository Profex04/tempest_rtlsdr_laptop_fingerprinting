"""Summarize cable-control measurements and compare with the archived 2 mm spectra."""

import csv
import json
import matplotlib.pyplot as plt
import numpy as np
from video_comb import ROOT, CENTER, coarse, PHASES
from waterfall_dataset import load_power_db
from stream_band_analysis import records, DATA, OUT, INDEX

LABEL = {
    "unplugged": "No video",
    "hdmi": "HDMI only",
    "usbc": "USB-C only",
    "both": "Both",
    "far": "Away",
    "open": "Input open",
    "terminated": "50 Ω load",
}
COLORS = {"idle": "#17668a", "memory": "#bb501f", "compute": "#446740"}


def inspect(run):
    logs = json.loads((run / "run.json").read_text())
    if len(logs) != 4:
        return []
    output = []
    for i, rec in enumerate(logs, 1):
        fname = run / f"{i}_{rec['workload']}.npz"
        with np.load(fname) as f:
            x = f["tooth_grid_db"]
        assert x.shape == (192, 1000) and np.isfinite(x).all()
        db = load_power_db(fname)
        blocks = db.mean(0, dtype=float)[INDEX].reshape(-1, 16)
        assert db.shape == (1000, 4096) and np.isfinite(db).all()
        assert abs(coarse(db.mean(0, dtype=float))[0].mean() - rec["excess_db"]) < 0.005
        profile = x.mean(0)
        k = int(np.argmax(profile))
        # Sub-bin interpolation on strong peaks, fitted versus harmonic index.
        ids = np.arange(len(x))
        center = np.clip(k, 4, x.shape[1] - 5)
        j = x[:, center - 3 : center + 4].argmax(1) + center - 3
        peak = x[ids, j]
        left, right = x[ids, j - 1], x[ids, j + 1]
        offset = (
            j + 0.5 * (right - left) / np.maximum(2 * peak - left - right, 0.001) - 500
        ) * 8 - 3
        keep = (peak > 6) & (abs(j - k) <= 1)
        harm = (CENTER + 3 + (INDEX[8::16] - 2048) * 500) / 8000
        spacing = (
            8000 + np.polyfit(harm[keep], offset[keep], 1)[0]
            if keep.sum() >= 20 and k == center
            else None
        )
        # Estimate each half's comb offset using only the other half's data.
        a, b = [z.mean(0) for z in np.split(x, 2)]
        check = 0.5 * (a[b.argmax()] + b[a.argmax()])
        output.append(
            dict(
                run=run.name,
                condition=rec["condition"],
                height_mm=rec["height_mm"],
                start=rec["start"],
                workload=rec["workload"],
                external_displays=rec["displays_before"]["external_display_count"],
                ac=rec["on_ac_power"],
                background_db=blocks[:, PHASES].mean(),
                line_bins_db=blocks[:, 7:9].mean(),
                brightness_pct=rec["displays_before"].get("screen_brightness_pct"),
                fitted_spacing_hz=spacing,
                coarse_db=rec["excess_db"],
                offset_hz=rec["fine_peak_offset_hz"],
                peak_db=float(profile[k]),
                n_over_6db=int((x[:, k] > 6).sum()),
                check_db=float(check),
                expected_peak_db=float(profile[437:488].max()),
                control_db=float(profile[(k + 250) % 1000]),
                rail_fraction=rec["rail_fraction"],
            )
        )
    return output


def main():
    groups = [
        g
        for d in sorted(ROOT.iterdir())
        if (d / "run.json").exists() and (g := inspect(d))
    ]
    with (OUT / "video_comb.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=groups[0][0])
        writer.writeheader()
        for g in groups:
            writer.writerows(g)
    for g in groups:
        print(
            g[0]["run"],
            g[0]["ac"],
            {
                k: round(float(np.mean([r[k] for r in g])), 3)
                for k in [
                    "peak_db",
                    "check_db",
                    "control_db",
                    "coarse_db",
                    "n_over_6db",
                ]
            },
        )
    old = [
        coarse(load_power_db(DATA / r["file_path"]).mean(axis=0, dtype=float))[0].mean()
        for r in records(2)
        if r["center_hz"] == CENTER and r["n"] == 0
    ]
    print("Archived idle coarse", np.round(old, 3))
    plot(groups)


def plot(groups):
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(11.5, 6.8), height_ratios=(1, 1))
    fig.subplots_adjust(left=0.09, bottom=0.12, right=0.97, top=0.86, hspace=0.54)
    fig.suptitle(
        "8 kHz line pattern", x=0.09, y=0.975, ha="left", weight="bold", size=16
    )
    labels = []
    for i, g in enumerate(groups):
        pos = "2 mm · " if g[0]["height_mm"] == 2 else ""
        labels.append(
            LABEL[g[0]["condition"]] + "\n" + pos + ("AC" if g[0]["ac"] else "Battery")
        )
        x = i + np.linspace(-0.21, 0.21, 4)
        y = [r["peak_db"] for r in g]
        ax.hlines(np.mean(y), i - 0.32, i + 0.32, lw=1.5, color="0.50", zorder=1)
        for j, r in enumerate(g):
            ax.scatter(
                x[j],
                y[j],
                s=56,
                color=COLORS[r["workload"]],
                edgecolor="white",
                zorder=2,
                label=r["workload"].capitalize() if i == 0 and j < 3 else None,
            )
        ax.scatter(
            i,
            np.mean([r["control_db"] for r in g]),
            marker="x",
            color="#493a59",
            s=44,
            label="2 kHz offset" if i == 0 else None,
        )
    ax.set_xticks(range(len(groups)), labels)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylim(-1, max(10, max(r["peak_db"] for g in groups for r in g) + 1))
    ax.legend(
        loc="upper right", bbox_to_anchor=(1, 1.52), ncol=4, frameon=False, fontsize=9
    )
    ax.set_title(
        "Peak above local background, averaged across 192 teeth", size=11, loc="left"
    )
    ax.set_ylabel("Excess (dB)")
    data = np.load(ROOT / groups[0][0]["run"] / "1_idle.npz")["tooth_grid_db"]
    x = np.arange(-500, 500) * 8 - 3
    idx = np.arange(43, 51)
    f = CENTER + (np.arange(496, 2032, 16)[idx] + 8 - 2048) * 500 + 3
    grid = (f[:, None] + x).ravel() / 1e6
    bx.plot(grid, data[idx].ravel(), color="#17668a", lw=0.8, label="Antenna at 2 mm")
    for group in groups:
        if group[0]["condition"] == "open":
            reference = np.load(ROOT / group[0]["run"] / "1_idle.npz")["tooth_grid_db"]
            bx.plot(
                grid,
                reference[idx].ravel(),
                color="#b44800",
                alpha=0.8,
                lw=0.55,
                label="Input open",
            )
            break
    bx.legend(loc="upper right", frameon=False, ncol=2, fontsize=9)
    bx.set_xticks(f / 1e6, [f"{v / 1e6:.3f}" for v in f])
    bx.set_xlim((f[0] - 4000) / 1e6, (f[-1] + 4000) / 1e6)
    bx.set_title(
        "Idle with video disconnected  ·  tick spacing 8 kHz",
        size=11,
        loc="left",
    )
    bx.set_ylabel("Excess (dB)")
    bx.set_xlabel("Frequency (MHz)")
    for a in (ax, bx):
        a.spines[:].set_visible(False)
        a.tick_params(length=0)
        a.set_axisbelow(True)
        a.grid(axis="y", color="#dee6ea")
    fig.savefig(OUT / "video_comb.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
