"""Causal-window feature models, including the original 69.499997 MHz screen."""

import json
import numpy as np

from stream_band_analysis import INDEX, DATA, BANDS, ROOT, records
from stream_models import score, fit
from waterfall_dataset import load_power_db

DEST = ROOT / "analysis" / "streaming"
CENTER = BANDS[0]
BLOCKS = INDEX.reshape(-1, 16)
# Absolute FFT columns 7 and 8 modulo 16 carried the previous day's comb.
MASKED = np.delete(BLOCKS, [6, 7, 8, 9], axis=1)
MODES = ("intact", "masked", "comb")
WINDOWS = (250, 500, 1000)


def select_bins(p, mode):
    indices = {"intact": BLOCKS, "masked": MASKED, "comb": BLOCKS[:, 6:10]}[mode]
    return np.ascontiguousarray(p[:, indices.ravel()])


def row_features(p, mode):
    # Retain peak contrast separately from the mean of each 8 kHz group.
    x = select_bins(p, mode).reshape(len(p), len(BLOCKS), -1)
    m = x.mean(-1)
    return np.stack((m, x.max(-1) - m), axis=2)


def aggregate(rows):
    x = rows[:, :, 0]
    mean = x.mean(0)
    r = x - mean
    v = (r * r).mean(0).clip(1e-7)
    features = [mean - np.median(mean), rows[:, :, 1].mean(0), np.sqrt(v)]
    for lag in (1, 8):
        features.append((r[lag:] * r[:-lag]).mean(0) / v)
    return np.concatenate(features)


def encode(p, mode, kind):
    return row_features(p, mode) if kind == "dynamic" else select_bins(p, mode)


def summarize(rows, kind):
    if kind == "dynamic":
        return aggregate(rows)
    spectrum = rows.mean(axis=0, dtype=np.float64)
    if kind == "level":
        return np.array([np.median(spectrum)])
    if kind == "contrast":
        # 4 adjacent groups per 32 kHz patch, never cross the DC guard.
        return spectrum.reshape(48, -1).std(axis=1)
    raise ValueError(kind)


def kernel(x, z):
    dist = np.square(x).sum(1)[:, None] + np.square(z).sum(1)[None, :] - 2 * x @ z.T
    return np.exp(-dist.clip(0) / (2 * x.shape[1]))


def train(x, y, arch):
    if arch == "ridge":
        m = fit(x, y, 0, 1.0)
        return dict(center=m["center"], scale=m["scale"], beta=m["beta"])
    x = x.astype(float)
    center = x.mean(0)
    scale = x.std(0).clip(1e-6)
    z = (x - center) / scale
    gram = kernel(z, z)
    penalty = 0.1 * np.bincount(y)[y] / (len(y) / 4)
    beta = np.linalg.solve(gram + np.diag(penalty), np.eye(4)[y] - 0.25)
    return dict(center=center, scale=scale, anchors=z, beta=beta)


def classify(m, x):
    z = (x - m["center"]) / m["scale"]
    if "anchors" in m:
        z = kernel(z, m["anchors"])
    return (z @ m["beta"]).argmax(1)


def load_model(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


class Live:
    def __init__(self, path):
        from collections import deque

        self.model = load_model(path)
        self.mode = str(self.model["mode"])
        self.hz = int(self.model.get("hz", CENTER))
        self.length = int(self.model["length"])
        self.kind = str(self.model.get("kind", "dynamic"))
        if self.kind == "rediscovery":
            from rediscover_features import indices

            self.bins = indices(self.hz, self.mode)
        self.buf = deque(maxlen=self.length)

    def append(self, waterfall):
        self.buf.extend(
            waterfall
            if self.kind == "rediscovery"
            else encode(waterfall, self.mode, self.kind)
        )
        if len(self.buf) < self.length:
            return None
        if self.kind == "rediscovery":
            from rediscover_features import extract

            x = extract(np.stack(self.buf), self.bins)
        else:
            x = summarize(np.stack(self.buf), self.kind)
        return int(classify(self.model, x[None])[0])


def sweep():
    rs = [r for h in (2, 10) for r in records(h) if r["center_hz"] == CENTER]
    assert len(rs) == 112
    groups = np.array([r["set_id"] for r in rs])
    labels = ["idle", "compute", "memory", "mixed"]
    d = dict(
        y=np.array([labels.index(r["workload"]) for r in rs]),
        n=np.array([r["n"] for r in rs]),
    )
    assert len(set(groups)) == 16 and all(
        len(set(groups[i : i + 7])) == 1 for i in range(0, 112, 7)
    )
    feat = {(mode, n): [] for mode in MODES for n in WINDOWS}
    for rec in rs:
        power = load_power_db(DATA / rec["file_path"])
        for mode in MODES:
            rows = row_features(power, mode)
            for n in WINDOWS:
                feat[mode, n].append(aggregate(rows[-n:]))
    DEST.mkdir(exist_ok=True)
    results = []
    levels = []
    for h in (0, 56):
        levels.append(np.arange(h, h + 56))
    folds = [np.r_[v, v + 56] for v in np.split(levels[0], 4)]
    for (mode, n), vals in feat.items():
        x = np.stack(vals)
        for arch in ("ridge", "rbf"):
            row = dict(mode=mode, length=n, arch=arch)
            for key, splits in [("paired", folds), ("height", levels)]:
                p = np.full(len(rs), -1)
                for test in splits:
                    tr = np.setdiff1d(np.arange(len(rs)), test)
                    assert set(groups[test]).isdisjoint(groups[tr])
                    m = train(x[tr], d["y"][tr], arch)
                    p[test] = classify(m, x[test])
                assert np.all(p >= 0)
                row[key] = dict(**score(d, p), predictions=p.tolist())
            row["criterion"] = float(
                np.mean(
                    [row[k][m] for k in ("paired", "height") for m in ("ba", "active")]
                )
            )
            results.append(row)
    results.sort(key=lambda r: (-r["criterion"], r["length"], r["arch"] == "rbf"))
    print("Mode, seconds, family, mixed-height CV, held-height CV, active held-height")
    for r in results:
        print(
            r["mode"],
            r["length"] / 125,
            r["arch"],
            *[
                round(float(v), 3)
                for v in (r["paired"]["ba"], r["height"]["ba"], r["height"]["active"])
            ],
        )
    for name, best in [
        ("selected", results[0]),
        ("unmasked", next(r for r in results if r["mode"] == "intact")),
    ]:
        for mode in MODES if name == "selected" else ("intact",):
            x = np.stack(feat[mode, best["length"]])
            m = train(x, d["y"], best["arch"])
            np.savez(
                DEST / f"{name}_{mode}.npz",
                **m,
                length=best["length"],
                mode=mode,
                arch=best["arch"],
            )
    (DEST / "screen.json").write_text(json.dumps(results, indent=1) + "\n")
    (DEST / "choice.json").write_text(
        json.dumps({k: results[0][k] for k in ("mode", "length", "arch")}, indent=1)
        + "\n"
    )


if __name__ == "__main__":
    sweep()
