"""Select one center tuning and perform a separate continuous prospective test."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import sqlite3
from types import SimpleNamespace

import numpy as np

from capture_waterfall_dataset import play_completion_sound
from keyboard_stream import run_validation, evaluate
from rediscover_capture import BASE, SEED, PLACEMENT, ROOT
from rediscover_features import cross_map, fit, extract, indices
from rediscover_qc import summarize
from stream_band_analysis import BANDS, INDEX, NAMES
from stream_features import MODES, Live, classify, load_model
from stream_models import score
from waterfall_dataset import load_power_db

OUT = ROOT / "analysis" / "rediscovery"
TEST = BASE / str(SEED) / "prospective"
P = OUT / "selected.npz"
CONTROL = OUT / "level.npz"


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_discovery():
    root = BASE / str(SEED)
    db = root / "dataset.sqlite3"
    qc = summarize(db, SEED)
    write(OUT / "qc.json", qc)
    if not qc["counterbalance_verified"] or any(
        f["flag"] != "telemetry_missing" for f in qc["quality_flags"]
    ):
        raise ValueError("Inspect qc.json before using this survey")
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as c:
        c.row_factory = sqlite3.Row
        records = c.execute("""SELECT * FROM training_waterfalls
            WHERE position='keyboard-center' AND height_mm=2 AND orientation='horizontal'
            AND sample_rate_hz=2048000 AND gain_db=20.7 AND fft_size=4096
            AND time_rows=1000 AND fft_per_row=4
            ORDER BY set_id, trial_number, center_hz""").fetchall()
    if len(records) != 112:
        raise ValueError("Missing or incompatible data")
    keys = [(r["set_id"], r["trial_number"]) for r in records[::4]]
    for b in BANDS:
        if [
            (r["set_id"], r["trial_number"]) for r in records if r["center_hz"] == b
        ] != keys:
            raise ValueError("Trial alignment")
    d = dict(
        group=np.array([k[0] for k in keys]),
        n=np.array([r["compute_workers"] + r["memory_workers"] for r in records[::4]]),
        y=np.array([NAMES.index(r["workload"]) for r in records[::4]]),
    )
    return d, records


def split_contrast(means, d):
    groups = np.unique(d["group"])

    def difference(g):
        loc = d["group"] == g
        return means[loc & (d["y"] == 1)].mean(0) - means[loc & (d["y"] == 2)].mean(0)

    by_group = np.stack([difference(g) for g in groups])
    a, b = np.split(by_group, 2)
    return by_group.mean(0), a.mean(0), b.mean(0)


def correlations(a, b):
    return [
        float(np.corrcoef(x, y)[0, 1])
        for x, y in zip(a.reshape(12, -1), b.reshape(12, -1))
    ]


def search_test(d, maps, observed, draws=9999):
    rng = np.random.default_rng(61537)
    y = np.tile(d["y"], (draws, 1))
    for g in np.unique(d["group"]):
        for n in (2, 4):
            ix = np.flatnonzero((d["group"] == g) & (d["n"] == n))
            if sorted(d["y"][ix]) != [1, 2, 3]:
                raise ValueError("Incomplete comparison")
            y[:, ix] = d["y"][ix][rng.random((draws, 3)).argsort(1)]
    target = np.eye(4)[y] - 0.25
    best = np.zeros(draws, int)
    for h in maps:
        p = (h @ target).argmax(-1)
        best = np.maximum(best, ((p == y) & (y != 0)).sum(1))
    return dict(
        draws=draws,
        observed_hits=observed,
        p=(1 + int((best >= observed).sum())) / (draws + 1),
        null_median=float(np.median(best)),
        null_95=float(np.percentile(best, 95)),
    )


def cv(x, d):
    h = cross_map(x, d)
    p = (h @ (np.eye(4)[d["y"]] - 0.25)).argmax(1)
    return (
        dict(
            **score(d, p),
            predictions=p.tolist(),
            hits=int(((p == d["y"]) & (d["y"] != 0)).sum()),
        ),
        h,
    )


def screen():
    OUT.mkdir(exist_ok=True)
    d, records = read_discovery()
    results = dict(
        seed=SEED, labels=NAMES, trials={k: v.tolist() for k, v in d.items()}, bands=[]
    )
    candidates = []
    maps = []
    for hz in BANDS:
        rows = {m: [] for m in MODES}
        spectra = []
        for r in records:
            if r["center_hz"] != hz:
                continue
            a = load_power_db(BASE / str(SEED) / r["file_path"])
            spectra.append(a.mean(0, dtype=float)[INDEX])
            for m in MODES:
                rows[m].append(extract(a, indices(hz, m)))
        levels = np.median(spectra, axis=1, keepdims=True)
        mean, a, b = split_contrast(np.stack(spectra) - levels, d)
        patch = correlations(a, b)
        result = dict(
            hz=hz,
            modes={},
            level=cv(levels, d)[0],
            patch_r=patch,
            full_r=float(np.corrcoef(a, b)[0, 1]),
            patch_centers_hz=(
                hz + (INDEX.reshape(12, -1).mean(1) - 2048) * 500
            ).tolist(),
            comb_columns=(indices(hz, "comb")[0] % 16).tolist(),
        )
        for mode in MODES:
            x = np.stack(rows[mode])
            stats, h = cv(x, d)
            result["modes"][mode] = stats
            maps.append(h)
            rank = (stats["hits"], min(stats["matched"].values()), stats["ba"])
            candidates.append((rank, hz, mode, x, levels, mean, int(np.argmax(patch))))
        results["bands"].append(result)
        print(hz, {k: v["hits"] for k, v in result["modes"].items()}, flush=True)
    rank, hz, mode, x, levels, contrast, patch = max(candidates, key=lambda row: row[0])
    selected = dict(hz=hz, mode=mode, length=1000, kind="rediscovery", arch="ridge")
    np.savez(P, **fit(x, d["y"]), **selected)
    np.savez(
        CONTROL,
        **fit(levels, d["y"]),
        hz=hz,
        length=1000,
        kind="level",
        mode="intact",
        arch="ridge",
    )
    np.save(OUT / "discovery_contrast.npy", contrast)
    results["chosen"] = dict(
        **selected, patch=patch, weights_sha256=digest(P), level_sha256=digest(CONTROL)
    )
    results["search_test"] = search_test(d, maps, rank[0])
    write(OUT / "screen.json", results)
    print(results["chosen"], results["search_test"])


def verify_frozen():
    chosen = json.loads((OUT / "screen.json").read_text())["chosen"]
    if (
        digest(P) != chosen["weights_sha256"]
        or digest(CONTROL) != chosen["level_sha256"]
    ):
        raise ValueError("Weights have changed")
    return chosen


def prospective(seed):
    chosen = verify_frozen()
    args = SimpleNamespace(**PLACEMENT, seed=seed, blocks=4, calibration=str(SEED))
    folder = run_validation(args, {"selected": Live(P)}, TEST, "selected", chosen)
    replay(folder)
    play_completion_sound()


def replay(folder):
    log = json.loads((folder / "validation.json").read_text())
    chosen = verify_frozen()
    if (
        log["preselected"] != chosen
        or log["center_hz"] != chosen["hz"]
        or not log["timing_ok"]
    ):
        raise ValueError("Model, tuning, or timing mismatch")
    trials = log["trials"]
    if len(trials) != 28:
        raise ValueError("Incomplete run")
    primary = load_model(P)
    control = load_model(CONTROL)
    spectra = []
    for trial in trials:
        a = np.load(folder / trial["file"], allow_pickle=False)
        if a.shape != (1000, 4096) or not np.isfinite(a).all():
            raise ValueError(trial["file"])
        x = extract(a, indices(chosen["hz"], chosen["mode"]))
        if int(classify(primary, x[None])[0]) != trial["final"]["selected"]:
            raise ValueError("Replay mismatch")
        spectrum = a.mean(0, dtype=float)[INDEX]
        spectra.append(spectrum - np.median(spectrum))
        trial["final"]["level"] = int(
            classify(control, np.array([[np.median(spectrum)]]))[0]
        )
        del trial["predictions"]
    d = {k: np.array([t[k] for t in trials]) for k in ("group", "y", "n")}
    test, _, _ = split_contrast(np.stack(spectra), d)
    discovery = np.load(OUT / "discovery_contrast.npy", allow_pickle=False)
    patch = correlations(discovery, test)
    log["replication"] = dict(
        patch_r=patch,
        selected_patch_r=patch[chosen["patch"]],
        full_r=float(np.corrcoef(discovery, test)[0, 1]),
    )
    scores = evaluate(trials)
    a = scores["selected"]
    log["results"] = scores
    log["passed"] = bool(
        a["ba"] >= 0.4
        and a["ba"] > scores["level"]["ba"]
        and a["active"] >= 0.45
        and np.min(np.diag(a["cm"])) > 0
        and max(a["p"].values()) <= 0.05
    )
    log["run"] = folder.name
    write(OUT / f"{folder.name}_results.json", log)
    print("Test", folder.name, scores, "passed", log["passed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="task", required=True)
    sub.add_parser("screen")
    sub.add_parser("validate").add_argument("--seed", type=int, default=872631)
    sub.add_parser("replay").add_argument("run")
    args = p.parse_args()
    if args.task == "screen":
        screen()
    elif args.task == "validate":
        prospective(args.seed)
    else:
        replay(TEST / args.run)
