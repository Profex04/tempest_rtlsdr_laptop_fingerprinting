"""Single-tuning feasibility study. Run profile before any model selection."""

import argparse
import json
from contextlib import closing
from pathlib import Path
import sqlite3

import numpy as np
from waterfall_dataset import load_power_db

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "captures/waterfall-dataset"
OUT = ROOT / "analysis" / "diagnostics"
BANDS = (69499997, 154600000, 177400000, 221677000)
NAMES = ("idle", "compute", "memory", "mixed")
# Two 768 kHz strips. Keep physical spacing across the central guard.
INDEX = np.r_[496:2032, 2064:3600]
FEATURES = (
    "mean",
    "sd",
    "lag1",
    "lag8",
    "envelope_sd",
    "envelope_lag1",
    "envelope_lag8",
)


def records(height, data=DATA):
    with closing(
        sqlite3.connect((data / "dataset.sqlite3").as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.row_factory = sqlite3.Row
        return db.execute(
            """SELECT set_id, trial_number, workload, compute_workers+memory_workers AS n,
                     file_path,center_hz FROM training_waterfalls
                     WHERE height_mm=? AND position='keyboard-right' AND orientation='horizontal'
                     AND single_day=1 AND capture_day='2026-12-16'
                     AND row_period_s=.008 AND bin_spacing_hz=500
                     ORDER BY center_hz,set_id,trial_number""",
            (height,),
        ).fetchall()


def dynamics(x):
    v = (x * x).mean(axis=0)
    return [
        np.sqrt(v),
        *((x[lag:] * x[:-lag]).mean(axis=0) / np.maximum(v, 1e-7) for lag in (1, 8)),
    ]


def features(power):
    x = np.ascontiguousarray(power[:, INDEX])
    mean = x.mean(axis=0, dtype=np.float64).astype("f")
    level = np.median(mean)
    x -= mean
    # Preserve 8 ms samples both per bin and in local 16 kHz envelopes.
    envelope = x.reshape(len(x), -1, 32).mean(axis=2)
    return [np.array([level]), mean - level, *dynamics(x), *dynamics(envelope)]


def extract(height, cache):
    rs = records(height)
    assert len(rs) == 224
    for band in BANDS:
        sub = [r for r in rs if r["center_hz"] == band]
        assert len(sub) == 56
        values = [features(load_power_db(DATA / r["file_path"])) for r in sub]
        np.savez(
            cache / f"{height}_{band}.npz",
            group=[r["set_id"] for r in sub],
            trial=[r["trial_number"] for r in sub],
            y=[NAMES.index(r["workload"]) for r in sub],
            n=[r["n"] for r in sub],
            **dict(zip(("level", *FEATURES), map(np.stack, zip(*values)))),
        )


def load(cache, h, b):
    with np.load(cache / f"{h}_{b}.npz", allow_pickle=False) as z:
        return dict(z)


def contrast(d, key):
    # Matched by set and by intensity. Each row summarizes one set.
    a = d[key]
    return np.stack(
        [
            np.mean(a[(d["group"] == g) & (d["y"] == 2)], 0)
            - np.mean(a[(d["group"] == g) & (d["y"] == 1)], 0)
            for g in np.unique(d["group"])
        ]
    )


def profile(cache):
    extract(2, cache)
    result = {}
    for b in BANDS:
        d = load(cache, 2, b)
        result[b] = {}
        for key in FEATURES:
            a = contrast(d, key).astype(float)
            left, right = a[:4].mean(0), a[4:].mean(0)
            i = np.argmax(abs(left))
            bins = INDEX if len(left) == len(INDEX) else INDEX.reshape(-1, 32).mean(1)
            result[b][key] = dict(
                hz=float(b + 500 * (bins[i] - 2048)),
                first=left[i],
                second=right[i],
                split_correlation=np.corrcoef(left, right)[0, 1],
                median=float(np.median(d[key])),
            )
        print(
            b,
            " | ".join(
                f"{k} {v['split_correlation']:+.3f}" for k, v in result[b].items()
            ),
        )
        for key in ("mean", "sd", "lag1", "envelope_sd"):
            z = result[b][key]
            print(
                f"  {key}: {z['hz'] / 1e6:.6f} MHz, {z['first']:+.4f} -> {z['second']:+.4f}, median={z['median']:.4f}"
            )
    (OUT / "stream_profile.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["profile"])
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    profile(args.cache)
