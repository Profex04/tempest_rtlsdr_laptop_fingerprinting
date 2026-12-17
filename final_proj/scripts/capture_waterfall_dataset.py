"""Append balanced, close-up SDR waterfall sets at one fixed antenna placement."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import random
import shutil
import sqlite3
import subprocess
import sys
import time
from typing import NamedTuple

import numpy as np

from capture_labeled_survey import worker_cpu
from capture_workload_stress import WORKERS
from measure_macbook import FFT, GAIN, RATE, RTL
import mac_telemetry
import waterfall_dataset as dataset


TUNINGS = (221_677_000, 69_499_997, 177_400_000, 154_600_000)
CONDITIONS = (
    ("idle", 0, 0),
    ("compute", 2, 0), ("compute", 4, 0),
    ("memory", 0, 2), ("memory", 0, 4),
    ("mixed", 1, 1), ("mixed", 2, 2),
)
RECORD_SECONDS = 8
DISCARD_SECONDS = 0.5
FFT_PER_ROW = 4
WORKLOAD_SETTLE_SECONDS = 3
BETWEEN_TRIALS_SECONDS = 2
WINDOW = np.hanning(FFT).astype(np.float32)
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "captures" / "waterfall-dataset"
SETTINGS = dict(sample_rate_hz=RATE, fft_size=FFT, fft_per_row=FFT_PER_ROW,
                seconds=RECORD_SECONDS, discard_seconds=DISCARD_SECONDS, gain_db=GAIN)
PLACEMENT_FIELDS = ("position", "height_mm", "offset_x_mm", "offset_y_mm", "orientation", "note")


class Capture(NamedTuple):
    center_hz: int
    started_at: str
    ended_at: str
    iq: memoryview
    receiver_log: str = ""


def schedule(seed):
    rng = random.Random(seed)
    ordered = rng.sample(CONDITIONS, len(CONDITIONS))
    start = rng.randrange(len(TUNINGS))
    plans = []
    for idx, workers in enumerate(ordered):
        offset = (start + idx) % len(TUNINGS)
        plans.append((workers, TUNINGS[offset:] + TUNINGS[:offset]))
    return plans


@contextmanager
def workers_running(compute, memory):
    processes = []
    try:
        for label, count in (("compute", compute), ("memory", memory)):
            for _ in range(count):
                processes.append(subprocess.Popen([sys.executable, "-c", WORKERS[label]]))
        yield processes
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            process.wait()


def record_iq(receiver, center):
    skip_samples = int(RATE * DISCARD_SECONDS)
    samples = RATE * RECORD_SECONDS + skip_samples
    command = [receiver, "-f", str(center), "-s", str(RATE), "-g", str(GAIN),
               "-n", str(samples), "-"]
    started_at = dataset.utc_now()
    result = subprocess.run(command, capture_output=True, timeout=RECORD_SECONDS + 15)
    ended_at = dataset.utc_now()
    detail = result.stderr.decode(errors="replace").strip()
    # Some rtl_sdr builds continue streaming after a configuration failure.
    problems = ("warning: failed", "tuner gain set to automatic", "pll not locked",
                "lost at least", "samples lost", "usb error", "library error")
    if (result.returncode or len(result.stdout) != 2 * samples
            or any(problem in detail.lower() for problem in problems)):
        raise RuntimeError(f"RTL-SDR at {center / 1e6:.3f} MHz returned "
                           f"{len(result.stdout) // 2} of {samples} samples. {detail}")
    return Capture(center, started_at, ended_at, memoryview(result.stdout)[2 * skip_samples:], detail)


def waterfall(raw):
    bytes_per_row = 2 * FFT * FFT_PER_ROW
    samples = np.frombuffer(raw, dtype=np.uint8)
    if not samples.size or samples.size % bytes_per_row:
        raise ValueError("IQ data must contain a whole number of waterfall rows")

    rows = samples.reshape(-1, bytes_per_row)
    power = np.empty((len(rows), FFT), dtype=np.float32)
    rails = 0
    for start in range(0, len(rows), 32):
        block = rows[start:start + 32].reshape(-1, 2)
        rails += np.count_nonzero((block == 0) | (block == 255))
        iq = block.astype(np.float32) - 127.5
        frames = (iq[:, 0] + 1j * iq[:, 1]).reshape(-1, FFT)
        spectra = np.fft.fftshift(np.fft.fft(frames * WINDOW, axis=-1), axes=-1)
        averaged = (np.abs(spectra)**2).reshape(-1, FFT_PER_ROW, FFT).mean(axis=1)
        power[start:start + len(averaged)] = 10 * np.log10(np.maximum(averaged, 1e-12))
    return power, float(rails / samples.size)


def capture_set(connection, directory, receiver, set_id):
    info = dataset.set_info(connection, set_id)
    if info["completed_at"] is not None:
        raise ValueError(f"Set {set_id} is already complete")
    if any(info[field] != value for field, value in SETTINGS.items()):
        raise ValueError(f"Capture settings changed since set {set_id} began")
    dataset.validate_progress(connection, directory, set_id, CONDITIONS, TUNINGS)
    print(f"Set {set_id} | {info['position']} | {info['storage']} | keep the antenna fixed", flush=True)

    for trial in dataset.pending_trials(connection, set_id):
        number = trial["trial_number"]
        if number > 1:
            time.sleep(BETWEEN_TRIALS_SECONDS)
        compute, memory = trial["compute_workers"], trial["memory_workers"]
        print(f"  {number}/{len(CONDITIONS)}  {trial['workload']} | "
              f"{compute} compute and {memory} memory workers", flush=True)
        with workers_running(compute, memory) as processes:
            time.sleep(WORKLOAD_SETTLE_SECONDS)
            recordings = []
            for center in json.loads(trial["tune_order"]):
                print(f"      {center / 1e6:.3f} MHz", flush=True)
                before = mac_telemetry.cpu_ticks()
                recording = record_iq(receiver, center)
                busy = mac_telemetry.cpu_busy_pct(before, mac_telemetry.cpu_ticks())
                cpu = worker_cpu(processes) if processes else None
                telemetry = mac_telemetry.snapshot(busy)
                recordings.append((recording, cpu, telemetry))

        windows = []
        for recording, cpu, telemetry in recordings:
            power, rails = waterfall(recording.iq)
            filename = dataset.save_window(directory, set_id, number, recording.center_hz,
                                           power, info["storage"])
            windows.append(dataset.Window(recording.center_hz, filename, recording.started_at,
                                          recording.ended_at, len(power), rails, cpu,
                                          recording.receiver_log, telemetry))
        del recordings, recording
        dataset.commit_trial(connection, set_id, number, windows)

    dataset.validate_progress(connection, directory, set_id, CONDITIONS, TUNINGS)
    dataset.finish_set(connection, set_id)
    print(f"Saved complete set {set_id}", flush=True)


def play_completion_sound():
    sound = "/System/Library/Sounds/Glass.aiff"
    try:
        subprocess.run(["/usr/bin/afplay", sound], check=True, timeout=10,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        print("\aDataset saved. The macOS chime was unavailable.", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--position", help="Antenna placement identifier")
    parser.add_argument("--height-mm", type=float)
    parser.add_argument("--offset-x-mm", type=float, help="Lateral offset from your reference point")
    parser.add_argument("--offset-y-mm", type=float, help="Front–back offset from your reference point")
    parser.add_argument("--orientation")
    parser.add_argument("--note", help="Additional setup details such as charger or cable position")
    parser.add_argument("--sets", type=int, default=1, help="Sets at this placement (default: 1)")
    parser.add_argument("--storage", choices=("uint8", "float32"),
                        help="Storage for new sets (default: uint8). Resume uses the stored format.")
    parser.add_argument("--seed", type=int, help="Set randomization seed for a repeatable preview")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", metavar="SET_ID", help="Resume at the set's original antenna placement")
    mode.add_argument("--preview", action="store_true", help="Print the schedule without recording")
    mode.add_argument("--status", action="store_true", help="List complete and incomplete sets")
    parser.add_argument("--no-sound", action="store_true")
    args = parser.parse_args()

    if args.status:
        dataset.show_status(args.dataset)
        return
    if args.sets < 1:
        parser.error("--sets must be at least one")
    placement = {field: getattr(args, field) for field in PLACEMENT_FIELDS}
    if args.resume:
        if (args.sets != 1 or args.seed is not None or args.storage is not None
                or any(value is not None for value in placement.values())):
            parser.error("--resume uses the set's stored position, schedule, seed and storage")
    elif not args.position or not args.position.strip():
        parser.error("--position is required for a new capture")
    if any(value is not None and not np.isfinite(value)
           for value in (args.height_mm, args.offset_x_mm, args.offset_y_mm)):
        parser.error("antenna measurements must be finite")
    if args.height_mm is not None and args.height_mm < 0:
        parser.error("--height-mm must be nonnegative")

    storage = args.storage or "uint8"
    run_seed = args.seed if args.seed is not None else random.SystemRandom().getrandbits(32)
    seed_source = random.Random(run_seed)
    if args.preview:
        print(f"Run seed {run_seed} | reuse with --seed {run_seed}")
        for number in range(1, args.sets + 1):
            seed = seed_source.getrandbits(32)
            print(f"Set {number} | {args.position} | {storage} | seed {seed}")
            for (label, compute, memory), tunings in schedule(seed):
                order = ", ".join(f"{hz / 1e6:.3f}" for hz in tunings)
                print(f"  {label} ({compute} compute, {memory} memory): {order} MHz")
        return

    receiver = str(RTL) if RTL.is_file() else shutil.which("rtl_sdr")
    if receiver is None:
        parser.exit(1, "rtl_sdr is required. Use the radioconda environment or put rtl_sdr on PATH.\n")
    try:
        with dataset.writer(args.dataset) as connection:
            if args.resume:
                capture_set(connection, args.dataset, receiver, args.resume)
            else:
                for _ in range(args.sets):
                    seed = seed_source.getrandbits(32)
                    set_id = dataset.create_set(connection, placement, SETTINGS, schedule(seed), seed, storage)
                    capture_set(connection, args.dataset, receiver, set_id)
    except (ValueError, RuntimeError, OSError, sqlite3.Error, subprocess.SubprocessError) as error:
        parser.exit(1, f"Capture stopped. {error}\nCheck saved progress with --status.\n")
    except KeyboardInterrupt:
        parser.exit(130, "\nCapture interrupted. Check saved progress with --status.\n")

    dataset.show_status(args.dataset)
    if not args.no_sound:
        play_completion_sound()


if __name__ == "__main__":
    main()
