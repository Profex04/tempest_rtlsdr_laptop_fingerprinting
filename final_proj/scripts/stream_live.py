"""Prospective 10 mm validation. Retain decision logs only, never write to the dataset."""

import argparse
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import selectors
import subprocess
import tempfile
import time

import numpy as np
from capture_waterfall_dataset import (
    CONDITIONS,
    FFT,
    FFT_PER_ROW,
    GAIN,
    RATE,
    RTL,
    waterfall,
    workers_running,
    worker_cpu,
)
from stream_models import design, fit, predict, randomization, score
from stream_band_analysis import BANDS, NAMES, OUT, load, INDEX, dynamics

CENTER = BANDS[0]
HOP = 32
BYTES = HOP * FFT * FFT_PER_ROW * 2
PERIOD = BYTES / (2 * RATE)
STEPS = 44


def calibrate(cache):
    d = load(cache, 10, CENTER)
    for kind in ("mean_envelope", "level"):
        model = fit(design(d, kind), d["y"], 0, 0.1)
        np.savez(OUT / f"stream_fixed_{kind}.npz", band=CENTER, kind=kind, **model)


def live_features(x):
    # x is the retained 1,000 rows by 3,072 bins, never a future row.
    mean = x.mean(axis=0, dtype=np.float64).astype("f")
    level = np.median(mean)
    env = (x - mean).reshape(len(x), -1, 32).mean(axis=2)
    return np.concatenate([mean - level, *dynamics(env)])[None, :], np.array([[level]])


def read_exact(stream, selector):
    buf = bytearray()
    while len(buf) < BYTES:
        if not selector.select(4):
            raise TimeoutError("No IQ samples for four seconds")
        chunk = stream.read(BYTES - len(buf))
        if not chunk:
            raise RuntimeError("Unexpected receiver EOF")
        buf.extend(chunk)
    return buf


def evaluate(trials):
    d = {k: np.array([t[k] for t in trials]) for k in ("y", "group", "n")}
    results = {}
    for name in ("primary", "control"):
        p = np.array([t[name] for t in trials])
        results[name] = dict(**score(d, p), p=randomization(d, p))
    a = results["primary"]
    results["pass"] = bool(
        a["ba"] >= 0.40
        and a["ba"] > results["control"]["ba"]
        and a["active"] >= 0.45
        and np.min(np.diag(a["cm"])) > 0
        and max(a["p"].values()) <= 0.05
    )
    return results


def now():
    return datetime.now(timezone.utc).isoformat()


def run(args):
    from stream_models import frozen

    primary, control = [frozen("fixed_" + k) for k in ("mean_envelope", "level")]
    assert int(primary["band"]) == CENTER == int(control["band"])
    rng = random.Random(args.seed)
    log = dict(
        center_hz=CENTER,
        rate=RATE,
        gain_db=GAIN,
        fft=FFT,
        fft_per_row=FFT_PER_ROW,
        labels=NAMES,
        height_mm=10,
        position="above keyboard",
        seed=args.seed,
        start=now(),
        period=PERIOD,
        trials=[],
    )
    path = OUT / (
        "live_validation_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json"
    )
    print(path, flush=True)
    ring = deque(maxlen=32)
    elapsed = []
    previous = None
    gaps = []
    with tempfile.TemporaryFile() as err, selectors.DefaultSelector() as sel:
        command = [str(RTL), "-f", str(CENTER), "-s", str(RATE), "-g", str(GAIN), "-"]
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=err, bufsize=0)
        try:
            sel.register(proc.stdout, selectors.EVENT_READ)
            for _ in range(8):
                read_exact(proc.stdout, sel)
            for g in range(4):
                for label, c, m in rng.sample(CONDITIONS, len(CONDITIONS)):
                    t = dict(
                        group=g,
                        y=NAMES.index(label),
                        n=c + m,
                        compute=c,
                        memory=m,
                        start=now(),
                        decisions=[],
                    )
                    with workers_running(c, m) as processes:
                        for step in range(STEPS):
                            buf = read_exact(proc.stdout, sel)
                            start = time.perf_counter()
                            if previous is not None:
                                gaps.append(start - previous)
                            previous = start
                            power, rails = waterfall(buf)
                            ring.append(np.ascontiguousarray(power[:, INDEX]))
                            t["max_rail_fraction"] = max(
                                t.get("max_rail_fraction", 0), rails
                            )
                            if len(ring) == 32:
                                x, level = live_features(np.concatenate(ring)[-1000:])
                                t["primary"] = int(predict(primary, x)[0])
                                t["control"] = int(predict(control, level)[0])
                                t["decisions"].append(t["primary"])
                                elapsed.append(time.perf_counter() - start)
                        t["end"] = now()
                        t["workers_pct"] = worker_cpu(processes) if processes else None
                    log["trials"].append(t)
                    print(f"Trial {len(log['trials'])}/28 finished", flush=True)
        finally:
            proc.terminate()
            proc.stdout.close()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            err.seek(0)
            messages = err.read().decode(errors="replace").lower()
            log["warnings"] = [
                s
                for s in (
                    "warning: failed",
                    "tuner gain set to automatic",
                    "pll not locked",
                    "lost at least",
                    "samples lost",
                    "usb error",
                    "library error",
                    "no supported devices",
                )
                if s in messages
            ]
            if log["warnings"]:
                print("Receiver warnings", log["warnings"])
    log["end"] = now()
    log["processing_ms"] = list(np.percentile(elapsed, [50, 95, 100]) * 1000)
    log["max_gap_s"] = max(gaps)
    log["overruns"] = sum(t > PERIOD for t in elapsed)
    log["results"] = evaluate(log["trials"])
    if log["warnings"] or max(gaps) > 2 * PERIOD or log["overruns"]:
        log["results"]["pass"] = False
    path.write_text(json.dumps(log, indent=2) + "\n")
    print(log["results"], log["processing_ms"], max(gaps))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibrate", type=Path)
    parser.add_argument("--seed", type=int, default=271828)
    args = parser.parse_args()
    if args.calibrate:
        calibrate(args.calibrate)
    else:
        run(args)
