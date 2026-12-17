"""Train on 2 mm only. Freeze one classifier before scoring 10 mm."""

import argparse
import json
from pathlib import Path
import numpy as np
from stream_band_analysis import BANDS, OUT, FEATURES, extract, load, features

KINDS = {
    "level": ("level",),
    "mean": ("mean",),
    "coarse": ("coarse",),
    "envelope": FEATURES[4:],
    "temporal": FEATURES[1:4],
    "combined": FEATURES,
    "mean_envelope": ("mean", *FEATURES[4:]),
}


def design(d, kind):
    if kind == "coarse":
        return d["mean"].reshape(len(d["mean"]), -1, 16).mean(2)
    return np.concatenate([d[k] for k in KINDS[kind]], axis=1)


def fit(x, y, k, reg):
    x = x.astype(float)
    w = 1 / np.bincount(y)[y]
    w /= w.sum()
    mu = w @ x
    sd = np.sqrt(w @ (x - mu) ** 2).clip(1e-6)
    x = (x - mu) / sd
    labels = np.eye(4)[y]
    strength = ((labels.T @ (w[:, None] * x)) ** 2).sum(0)
    keep = np.argsort(-strength)[:k] if k else np.arange(x.shape[1])
    a = x[:, keep] * np.sqrt(w[:, None])
    b = (labels - 0.25) * np.sqrt(w[:, None])
    penalty = reg * len(keep) / len(x)
    beta = a.T @ np.linalg.solve(a @ a.T + penalty * np.eye(len(y)), b)
    return dict(keep=keep, center=mu[keep], scale=sd[keep], beta=beta)


def predict(model, x):
    return (
        ((x[:, model["keep"]] - model["center"]) / model["scale"]) @ model["beta"]
    ).argmax(1)


def score(d, p):
    y = d["y"]
    cm = np.bincount(4 * y + p, minlength=16).reshape(4, 4)
    recall = cm.diagonal() / cm.sum(1)
    return dict(
        ba=recall.mean(),
        active=recall[1:].mean(),
        cm=cm.tolist(),
        matched={
            str(n): float((p[d["n"] == n] == y[d["n"] == n]).mean()) for n in (2, 4)
        },
    )


def randomization(d, p):
    y = d["y"]
    rng = np.random.default_rng(729)
    groups = np.unique(d["group"])
    out = {}
    for kind in ("ba", "active"):
        null = np.zeros(19999)
        observed = 0
        for g in groups:
            for n in [2, 4] if kind == "active" else [None]:
                mask = d["group"] == g
                if n:
                    mask &= d["n"] == n
                a = y[mask]
                perm = a[np.argsort(rng.random((len(null), len(a))), axis=1)]
                null += ((perm == p[mask]) * (1 + (perm == 0).astype(int))).sum(1)
                observed += int(((a == p[mask]) * (1 + (a == 0).astype(int))).sum())
        out[kind] = (1 + int((null >= observed).sum())) / (1 + len(null))
    return out


def train(cache):
    table = []
    for b in BANDS:
        d = load(cache, 2, b)
        for kind in KINDS:
            x = design(d, kind)
            for k in [0, 64] if x.shape[1] > 64 else [0]:
                for reg in (0.1, 1, 10):
                    p = np.empty_like(d["y"])
                    for g in np.unique(d["group"]):
                        test = d["group"] == g
                        m = fit(x[~test], d["y"][~test], k, reg)
                        p[test] = predict(m, x[test])
                    table.append(
                        dict(
                            band=b,
                            kind=kind,
                            k=k,
                            reg=reg,
                            size=k or x.shape[1],
                            **score(d, p),
                        )
                    )
    table.sort(key=lambda r: (-r["ba"], -r["active"], r["size"]))
    for b in BANDS:
        print(
            b,
            [
                (
                    kind,
                    round(
                        max(
                            r["ba"]
                            for r in table
                            if r["kind"] == kind and r["band"] == b
                        ),
                        3,
                    ),
                )
                for kind in KINDS
            ],
        )
    for name, level in [("primary", False), ("control", True)]:
        r = next(r for r in table if (r["kind"] == "level") == level)
        print(name, r)
        d = load(cache, 2, r["band"])
        model = fit(design(d, r["kind"]), d["y"], r["k"], r["reg"])
        np.savez(OUT / f"stream_{name}.npz", band=r["band"], kind=r["kind"], **model)
    (OUT / "stream_selection.json").write_text(json.dumps(table, indent=1) + "\n")


def frozen(name):
    with np.load(OUT / f"stream_{name}.npz", allow_pickle=False) as f:
        return dict(f)


def test(cache):
    extract(10, cache)
    results = {}
    for name in ("primary", "control"):
        m = frozen(name)
        d = load(cache, 10, int(m["band"]))
        p = predict(m, design(d, str(m["kind"])))
        results[name] = dict(
            **score(d, p),
            p=randomization(d, p),
            predictions=p.tolist(),
            truth=d["y"].tolist(),
            sets=np.unique(d["group"]).tolist(),
        )
        print(
            name,
            {
                k: v
                for k, v in results[name].items()
                if k not in ("truth", "predictions", "sets")
            },
        )
    a = results["primary"]
    results["pass"] = bool(
        a["ba"] >= 0.4
        and a["ba"] > results["control"]["ba"]
        and a["active"] >= 0.45
        and np.min(np.diag(a["cm"])[1:]) > 0
        and max(a["p"].values()) <= 0.05
    )
    print("capture gate", results["pass"])
    (OUT / "stream_transfer.json").write_text(json.dumps(results, indent=2) + "\n")


def windows(power, kind):
    return design(
        dict(zip(("level", *FEATURES), [x[None] for x in features(power)])), kind
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=["train", "test"])
    a.add_argument("--cache", type=Path, required=True)
    args = a.parse_args()
    (train if args.stage == "train" else test)(args.cache)
