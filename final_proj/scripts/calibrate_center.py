"""Fit compact local ridge models on a completed keyboard_stream validation."""

import argparse
import json
import numpy as np
from keyboard_stream import VALIDATION
from stream_band_analysis import NAMES
from stream_features import CENTER, DEST, MODES, encode, summarize, train, classify
from stream_models import score


def calibrate(run):
    folder = VALIDATION / run
    log = json.loads((folder / "validation.json").read_text())
    if (
        not log["timing_ok"]
        or log["center_hz"] != CENTER
        or tuple(log["labels"]) != NAMES
    ):
        raise ValueError("Incompatible validation or receiver timing")
    d = {k: np.array([t[k] for t in log["trials"]]) for k in ("group", "n", "y")}
    groups = np.unique(d["group"])
    if len(groups) < 2 or any(
        sorted(d["y"][d["group"] == g]) != [0, 1, 1, 2, 2, 3, 3] for g in groups
    ):
        raise ValueError("Need at least two complete blocks")
    configs = {f"local_{mode}": (mode, "contrast") for mode in MODES}
    configs.update(local_dynamic=("masked", "dynamic"), local_level=("intact", "level"))
    features = {k: [] for k in configs}
    for t in log["trials"]:
        a = np.load(folder / t["file"], allow_pickle=False)
        if a.shape != (1000, 4096) or not np.isfinite(a).all():
            raise ValueError(t["file"])
        for k, (mode, kind) in configs.items():
            features[k].append(summarize(encode(a, mode, kind), kind))
    out = DEST / run
    out.mkdir(exist_ok=True, parents=True)
    report = dict(source=run, primary="local_comb", models={})
    for k, (mode, kind) in configs.items():
        x = np.stack(features[k])
        p = np.full(len(x), -1)
        for g in groups:
            i = d["group"] == g
            p[i] = classify(train(x[~i], d["y"][~i], "ridge"), x[i])
        metrics = score(d, p)
        report["models"][k] = dict(mode=mode, kind=kind, cv=metrics)
        print(k, metrics)
        np.savez(
            out / f"{k}.npz",
            **train(x, d["y"], "ridge"),
            length=1000,
            mode=mode,
            kind=kind,
            arch="ridge",
            source=run,
        )
    (out / "calibration.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run")
    calibrate(ap.parse_args().run)
