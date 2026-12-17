"""Matched linear baselines on exactly the CNN crops, classes, and folds."""

import argparse
import json
from pathlib import Path
import numpy as np
from cnn_data import CACHE, OUT
from stream_models import fit, predict, score


def compare(x, meta):
    d = {
        k: np.array([r[key] for r in meta])
        for k, key in [("n", "workers"), ("y", "label")]
    }
    dev, test = np.arange(56), np.arange(56, 112)

    def evaluate(idx, pred):
        return score({k: v[idx] for k, v in d.items()}, pred)

    candidates = []
    for reg in (0.1, 1.0, 10.0):
        preds = np.empty(56, dtype=int)
        for v in np.split(dev, 4):
            t = np.setdiff1d(dev, v)
            preds[v] = predict(fit(x[t], d["y"][t], 0, reg), x[v])
        candidates.append((evaluate(dev, preds), reg, preds))
    best, reg, p = max(candidates, key=lambda item: item[0]["ba"])
    q = predict(fit(x[dev], d["y"][dev], 0, reg), x[test])
    return dict(
        dev=best, reg=reg, transfer=evaluate(test, q), predictions=np.r_[p, q].tolist()
    )


def main(cache):
    meta = json.loads((cache / "trials.json").read_text())
    results = {}
    for kind in ("four", "single"):
        x = np.load(cache / f"{kind}.npy", mmap_mode="r")
        levels = np.load(cache / "levels.npy")
        means = []
        temps = []
        for i in range(len(x)):
            a = x[i, :, 0]
            m = a.mean(axis=1, dtype=float).astype("f")
            c = a - m[:, None, :]
            var = (c * c).mean(1)
            means.append(m.ravel())
            temps.append(
                np.stack(
                    [
                        np.sqrt(var),
                        (c[:, 1:] * c[:, :-1]).mean(1) / np.maximum(var, 1e-7),
                    ]
                ).ravel()
            )
        for mode, xx in [
            ("level", levels if kind == "four" else levels[:, :1]),
            ("static", np.array(means)),
            ("stats", np.column_stack([means, temps])),
        ]:
            zz = xx[:, np.any(xx[:56] != 0, axis=0)]
            r = compare(zz, meta)
            print(
                kind,
                mode,
                r["reg"],
                r["dev"]["ba"],
                r["transfer"]["ba"],
                r["transfer"]["active"],
            )
            results[f"{kind}_{mode}"] = r
    (OUT / "controls.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=CACHE)
    main(ap.parse_args().cache)
