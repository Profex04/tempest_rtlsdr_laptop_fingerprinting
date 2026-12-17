"""Collect randomized compute and memory sweeps for band discovery and validation."""

import argparse
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np

from capture_workload_stress import WORKERS
from survey_macbook import sweep


CLASSES = ("compute", "memory")
INTENSITIES = (2, 4)
SWEEP_RANGE = "1M:301M:8k"


@contextmanager
def running_workload(label, workers):
    processes = []
    try:
        for _ in range(workers):
            processes.append(subprocess.Popen([sys.executable, "-c", WORKERS[label]]))
        yield processes
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            process.wait()


def worker_cpu(processes):
    if any(process.poll() is not None for process in processes):
        raise RuntimeError("A workload worker exited before the sweep ended")
    pids = ",".join(str(process.pid) for process in processes)
    output = subprocess.check_output(["ps", "-o", "%cpu=", "-p", pids], text=True)
    return sum(map(float, output.split()))


def save_capture(path, **fields):
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        np.savez_compressed(temporary_path, **fields)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def capture_session(args, role, blocks, seed, path):
    rng = np.random.default_rng(seed)
    shape = (blocks, len(INTENSITIES), len(CLASSES))
    ranks = np.empty(shape, dtype=int)
    for block in range(blocks):
        for index, level in enumerate(rng.permutation(len(INTENSITIES))):
            ranks[block, level, rng.permutation(len(CLASSES))] = np.arange(
                index * len(CLASSES), (index + 1) * len(CLASSES)
            )
    rf = None
    axis = None
    started = np.full(shape, np.nan)
    ended = np.full(shape, np.nan)
    cpu = np.full(shape, np.nan)
    print(f"{role.title()} file: {path}", flush=True)
    for block in range(blocks):
        for trial in range(ranks[block].size):
            level, kind = np.argwhere(ranks[block] == trial)[0]
            label = CLASSES[kind]
            workers = INTENSITIES[level]
            print(f"{role} {block + 1}/{blocks} | {label} × {workers}", flush=True)
            with running_workload(label, workers) as processes:
                time.sleep(args.settle)
                sweep_started = time.time()
                freq, power = sweep(SWEEP_RANGE, args.seconds)
                sweep_ended = time.time()
                observed_cpu = worker_cpu(processes)

            if (freq.size < 50_000 or not np.all(np.diff(freq) > 0)
                    or not np.isfinite(power).all()):
                raise RuntimeError("Sweep has missing, overlapping or nonfinite bins")
            if rf is None:
                axis = freq
                rf = np.full((*shape, len(freq)), np.nan, dtype=np.float32)
            if not np.array_equal(freq, axis):
                raise RuntimeError("Tuner frequency grid changed during a session")
            rf[block, level, kind] = power
            started[block, level, kind] = sweep_started
            ended[block, level, kind] = sweep_ended
            cpu[block, level, kind] = observed_cpu
            save_capture(
                path, power_db=rf, freq_hz=axis, order=ranks, labels=CLASSES,
                worker_counts=INTENSITIES, worker_cpu_pct=cpu, started=started, ended=ended,
                role=role, seed=seed, position=args.position, range=SWEEP_RANGE,
                dwell_seconds=args.seconds, settle_seconds=args.settle, gain_db=20.7,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--position", required=True, help="Fixed antenna placement description")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--discovery-blocks", type=int, default=6)
    parser.add_argument("--validation-blocks", type=int, default=8)
    parser.add_argument("--seconds", type=int, default=6, help="Minimum sweep integration time")
    parser.add_argument("--settle", type=float, default=1.5)
    parser.add_argument("--pause", type=float, default=45)
    args = parser.parse_args()
    if (min(args.discovery_blocks, args.validation_blocks, args.seconds) < 1
            or min(args.pause, args.settle, args.seed) < 0):
        parser.error("block counts and seconds must be positive, with nonnegative pause, settle and seed")

    tag = datetime.now().strftime("%Y%m%d-%H%M%S")
    directory = Path(__file__).resolve().parents[1] / "captures"
    directory.mkdir(exist_ok=True)
    seeds = np.random.SeedSequence(args.seed).generate_state(2)
    capture_session(
        args, "discovery", args.discovery_blocks, seeds[0],
        directory / f"labeled-survey-{tag}-discovery.npz",
    )
    print(f"Waiting {args.pause:g} s before independent validation blocks", flush=True)
    time.sleep(args.pause)
    capture_session(
        args, "validation", args.validation_blocks, seeds[1],
        directory / f"labeled-survey-{tag}-validation.npz",
    )


if __name__ == "__main__":
    main()
