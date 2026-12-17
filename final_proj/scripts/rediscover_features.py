"""RF-aligned native spectra and 8 kHz group dynamics, used offline and live."""

import numpy as np
from stream_band_analysis import INDEX, dynamics


def indices(hz, mode):
    # Four 500 Hz bins near each RF multiple minus 250 Hz. The 69.5 MHz
    # tuning is 3 Hz below its nominal center. Keep original bin indices.
    blocks = INDEX.reshape(-1, 16)
    f = hz + (blocks - 2048) * 500
    grid = abs((f + 250 + 4000) % 8000 - 4000) < 1000
    if mode == "intact":
        return blocks
    if mode not in ("masked", "comb"):
        raise ValueError(mode)
    return blocks[grid if mode == "comb" else ~grid].reshape(len(blocks), -1)


def extract(power, bins):
    x = np.ascontiguousarray(power[:, bins.ravel()]).reshape(len(power), *bins.shape)
    mean = x.mean(0, dtype=np.float64).ravel()
    level = np.median(mean)
    envelope = x.mean(-1)
    peak = (x.max(-1) - envelope).mean(0)
    envelope -= envelope.mean(0)
    return np.concatenate([mean - level, peak, *dynamics(envelope)])


def normalize(x, y):
    # Inverse class counts are unchanged by within-worker active-label shuffles.
    w = 1 / np.bincount(y)[y]
    w /= w.sum()
    mu = w @ x
    scale = np.sqrt(w @ (x - mu) ** 2).clip(1e-6)
    if x.shape[1] > 1:
        d = len(INDEX) // 16 * 4
        n = x.shape[1] - d
        scale[:n] *= np.sqrt(2 * n / (n + d))
        scale[n:] *= np.sqrt(2 * d / (n + d))
    return mu, scale, np.sqrt(w)


def projection(x, y):
    mu, scale, sw = normalize(x, y)
    z = ((x - mu) / scale) * sw[:, None]
    penalty = x.shape[1] / len(y)
    coef = z.T @ np.linalg.solve(z @ z.T + penalty * np.eye(len(y)), np.diag(sw))
    return mu, scale, coef


def fit(x, y):
    mu, scale, coef = projection(x, y)
    return dict(center=mu, scale=scale, beta=coef @ (np.eye(4)[y] - 0.25))


def cross_map(x, d):
    # Each held-out prediction is a linear combination of training label
    # vectors. Fold weights are reusable across the constrained permutations.
    out = np.zeros((len(x), len(x)))
    for g in np.unique(d["group"]):
        test = np.flatnonzero(d["group"] == g)
        train = np.flatnonzero(d["group"] != g)
        mu, scale, coef = projection(x[train], d["y"][train])
        out[np.ix_(test, train)] = ((x[test] - mu) / scale) @ coef
    return out
