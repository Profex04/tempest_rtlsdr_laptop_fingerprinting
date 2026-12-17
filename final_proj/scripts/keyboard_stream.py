"""Continuous workload monitor and separate randomized, single-tuning validation mode."""

import argparse
from collections import deque
from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import random
import selectors
import subprocess
import tempfile
import time

import numpy as np
from capture_waterfall_dataset import (
    mac_telemetry,
    worker_cpu,
    workers_running,
    CONDITIONS,
    waterfall,
    GAIN,
    RATE,
    RTL,
)
from stream_live import read_exact, now, HOP, PERIOD, STEPS
from stream_features import CENTER, DEST, MODES, Live
from stream_band_analysis import NAMES
from stream_models import score, randomization

VALIDATION = Path(__file__).resolve().parents[1] / "captures" / "center-validation"
REFERENCE = "20261217-110609"


@contextmanager
def stream(receiver_log=None, center=CENTER):
    with tempfile.TemporaryFile() as err, selectors.DefaultSelector() as sel:
        cmd = [str(RTL), "-f", str(center), "-s", str(RATE), "-g", str(GAIN), "-"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=0)
        try:
            sel.register(proc.stdout, selectors.EVENT_READ)

            def read():
                return read_exact(proc.stdout, sel)

            for _ in range(8):
                read()
            yield read
        finally:
            proc.terminate()
            # Drain pending stdout on shutdown so the last USB write can complete.
            try:
                proc.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
            err.seek(0)
            detail = err.read().decode(errors="replace")
            if receiver_log:
                receiver_log.write_text(detail)
            messages = detail.lower()
            bad = [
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
            if bad:
                raise RuntimeError(f"Receiver reported errors: {bad}")


def evaluate(trials):
    d = {k: np.array([t[k] for t in trials]) for k in ("group", "n", "y")}
    result = {}
    for name in trials[0]["final"]:
        p = np.array([t["final"][name] for t in trials])
        result[name] = dict(
            **score(d, p), p=randomization(d, p), correct=int((p == d["y"]).sum())
        )
    return result


def validation_models(calibration=None):
    models = {name: Live(DEST / f"selected_{name}.npz") for name in MODES}
    models["fast"] = Live(DEST / "unmasked_intact.npz")
    if calibration:
        path = DEST / calibration
        cfg = json.loads((path / "calibration.json").read_text())
        for name in cfg["models"]:
            models[name] = Live(path / f"{name}.npz")
    return models


def validate(args):
    models = validation_models(args.calibration)
    if args.calibration:
        models = {"local_comb": models["local_comb"]}
    return run_validation(
        args,
        models,
        VALIDATION,
        "local_comb" if args.calibration else "comb",
        json.loads((DEST / "choice.json").read_text()),
    )


def run_validation(args, models, root, primary, preselected):
    center = models[primary].hz
    if any(m.hz != center for m in models.values()):
        raise ValueError("All live models must share a single tuning")
    rng = random.Random(args.seed)
    folder = root / datetime.now().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(exist_ok=False, parents=True)
    log = dict(
        position=args.position,
        height_mm=args.height_mm,
        orientation=args.orientation,
        center_hz=center,
        rate=RATE,
        gain_db=GAIN,
        labels=NAMES,
        start=now(),
        seed=args.seed,
        calibration=args.calibration,
        primary=primary,
        trial_steps=STEPS,
        hop_rows=HOP,
        period=PERIOD,
        trials=[],
        preselected=preselected,
        setup={**mac_telemetry.displays(), **mac_telemetry.basic_power()},
    )
    print(folder, log["setup"], flush=True)
    ring = deque(maxlen=32)
    elapsed = []
    gaps = []
    previous = None
    with stream(folder / "receiver.log", center) as read:
        for g in range(args.blocks):
            for label, c, m in rng.sample(CONDITIONS, len(CONDITIONS)):
                t = dict(
                    group=g,
                    y=NAMES.index(label),
                    n=c + m,
                    compute=c,
                    memory=m,
                    start=now(),
                    predictions={k: [] for k in models},
                    max_rail_fraction=0.0,
                )
                with workers_running(c, m) as processes:
                    before = mac_telemetry.cpu_ticks()
                    for _ in range(STEPS):
                        buf = read()
                        start = time.perf_counter()
                        if previous is not None:
                            gaps.append(start - previous)
                        previous = start
                        power, rails = waterfall(buf)
                        ring.append(power)
                        t["max_rail_fraction"] = max(t["max_rail_fraction"], rails)
                        for name, model in models.items():
                            t["predictions"][name].append(model.append(power))
                        elapsed.append(time.perf_counter() - start)
                    t["end"] = now()
                    t["system_cpu_pct"] = mac_telemetry.cpu_busy_pct(
                        before, mac_telemetry.cpu_ticks()
                    )
                    t["workers_pct"] = worker_cpu(processes) if processes else None
                t["final"] = {k: p[-1] for k, p in t["predictions"].items()}
                t["file"] = f"trial_{len(log['trials']) + 1:03d}.npy"
                # Preserve the exact model input to compare against frozen offline CNNs.
                np.save(
                    folder / t["file"], np.concatenate(ring)[-1000:], allow_pickle=False
                )
                log["trials"].append(t)
                (folder / "progress.json").write_text(json.dumps(log))
                print(
                    f"Trial {len(log['trials'])}/{7 * args.blocks} complete", flush=True
                )
    log.update(
        end=now(),
        after={**mac_telemetry.displays(), **mac_telemetry.basic_power()},
        latency_ms=list(np.percentile(elapsed, [50, 95, 100]) * 1000),
        max_gap_s=max(gaps),
        overruns=sum(t > PERIOD for t in elapsed),
        results=evaluate(log["trials"]),
    )
    log["timing_ok"] = bool(not log["overruns"] and log["max_gap_s"] < 2 * PERIOD)
    path = folder / "validation.json"
    (folder / "progress.json").write_text(json.dumps(log, indent=1) + "\n")
    (folder / "progress.json").replace(path)
    print(log["results"], log["latency_ms"], log["max_gap_s"], flush=True)
    return folder


def monitor(args):
    calibration = args.calibration or REFERENCE
    filename = "local_level.npz" if args.activity else "local_comb.npz"
    path = args.model or DEST / calibration / filename
    model = Live(path)
    print(
        f"Experimental monitor · {path.name} · {model.hz / 1e6:.3f} MHz · rolling "
        f"{model.length / 125:g} s · {model.mode} · stop with Ctrl-C",
        flush=True,
    )
    with stream(center=model.hz) as read:
        start = time.monotonic()
        while not args.seconds or time.monotonic() - start < args.seconds:
            x, rails = waterfall(read())
            y = model.append(x)
            if y is not None:
                print(
                    datetime.now().strftime("%H:%M:%S.%f")[:-3],
                    ("active" if y else "idle") if args.activity else NAMES[y],
                    "ADC rails" if rails else "",
                    flush=True,
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--validate",
        action="store_true",
        help="Generate controlled workloads and save separate validation data",
    )
    ap.add_argument("--position", default="keyboard-center")
    ap.add_argument("--orientation", default="horizontal")
    ap.add_argument("--height-mm", type=float, default=2)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--seed", type=int, default=457913)
    ap.add_argument(
        "--activity",
        action="store_true",
        help="Show idle/active with the position-sensitive median-level control",
    )
    choice = ap.add_mutually_exclusive_group()
    choice.add_argument(
        "--calibration", help="Use models fitted on this reference run ID"
    )
    choice.add_argument(
        "--model", type=Path, help="Override monitor feature model (.npz)"
    )
    ap.add_argument(
        "--seconds",
        type=float,
        default=0,
        help="Monitor duration after settling. Zero runs until Ctrl-C.",
    )
    args = ap.parse_args()
    if args.blocks < 1 or args.seconds < 0:
        ap.error("Invalid duration or block count")
    if args.validate and (args.model or args.seconds or args.activity):
        ap.error("--model, --activity and --seconds are for passive monitoring only")
    if args.activity and args.model:
        ap.error("--activity uses the local median-level control, omit --model")
    try:
        if args.validate:
            validate(args)
        else:
            monitor(args)
    except KeyboardInterrupt:
        print("Stopped.")
