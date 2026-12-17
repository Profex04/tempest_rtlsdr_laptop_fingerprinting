"""Descriptive replication of class-mean spectrum differences between two sessions."""

import argparse
import json
import numpy as np
from keyboard_stream import VALIDATION
from stream_features import DEST, INDEX


def differences(run):
    path = VALIDATION / run
    log = json.loads((path / "validation.json").read_text())
    trials = log["trials"]
    y = np.array([r["y"] for r in trials])
    x = np.stack(
        [np.load(path / r["file"]).mean(0, dtype=float)[INDEX] for r in trials]
    )
    levels = np.median(x, axis=1)
    ranges = {
        name: [float(z.min()), float(z.max())]
        for name, z in [("idle", levels[y == 0]), ("active", levels[y != 0])]
    }
    x -= levels[:, None]
    return ranges, dict(
        idle_active=x[y == 0].mean(0) - x[y != 0].mean(0),
        compute_memory=x[y == 1].mean(0) - x[y == 2].mean(0),
        mixed_others=x[y == 3].mean(0) - x[(y == 1) | (y == 2)].mean(0),
    )


def compare(reference, test):
    ar, a = differences(reference)
    br, b = differences(test)
    grid = np.isin(INDEX % 16, [6, 7, 8, 9])
    masks = dict(all=np.ones_like(grid), comb=grid, masked=~grid)
    correlations = {
        k: {
            name: float(np.corrcoef(a[k][i], b[k][i])[0, 1])
            for name, i in masks.items()
        }
        for k in a
    }
    out = dict(level_ranges_db={reference: ar, test: br}, correlations=correlations)
    (DEST / f"{test}_contrasts.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference")
    ap.add_argument("test")
    args = ap.parse_args()
    compare(args.reference, args.test)
