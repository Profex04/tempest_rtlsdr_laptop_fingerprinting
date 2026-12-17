"""Record a continuous IQ-derived waterfall across scheduled workload changes."""
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from capture_workload_stress import CENTER, FFT, FREQ_HZ, GAIN, RATE, RTL, WINDOW, WORKERS

SCHEDULE = ("idle", "compute-4", "compute-8", "memory-8", "memory-4", "ambient",
            "idle", "memory-4", "memory-8", "compute-8", "compute-4", "ambient", "idle")
DWELL_S = 6
FFT_PER_ROW = 8
ROWS_PER_READ = 64
IQ_BYTES = 2 * FFT * FFT_PER_ROW * ROWS_PER_READ


def stop(processes):
    for process in processes:
        process.terminate()
    for process in processes:
        process.wait()


def main():
    output = Path(__file__).resolve().parents[1] / "captures" / (
        f"transitions-near-{datetime.now():%Y%m%d-%H%M%S}.npz")
    print(output, flush=True)
    receiver = subprocess.Popen(
        [str(RTL), "-f", str(CENTER), "-s", str(RATE), "-g", str(GAIN), "-"],
        stdout=subprocess.PIPE)
    workers = []
    powers, sample_times, phase_times, switch_starts = [], [], [], []
    anchor = None
    row_period = FFT_PER_ROW * FFT / RATE
    phase = 0
    try:
        while True:
            raw = receiver.stdout.read(IQ_BYTES)
            received = time.monotonic()
            if len(raw) != IQ_BYTES:
                raise RuntimeError("Incomplete IQ stream")
            if anchor is None:
                anchor = received - ROWS_PER_READ * row_period
                phase_times.append(0.0)
                switch_starts.append(0.0)
                print("idle", flush=True)
            times = (len(powers) * ROWS_PER_READ + np.arange(ROWS_PER_READ) + 0.5) * row_period
            iq = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 127.5
            frames = (iq[::2] + 1j * iq[1::2]).reshape(-1, FFT)
            spectra = np.fft.fftshift(np.fft.fft(frames * WINDOW), axes=1)
            powers.append((abs(spectra) ** 2).reshape(
                ROWS_PER_READ, FFT_PER_ROW, len(FREQ_HZ), FFT // len(FREQ_HZ)
            ).mean(axis=(1, 3)).astype(np.float32))
            sample_times.append(times)
            if any(worker.poll() is not None for worker in workers):
                raise RuntimeError("A workload worker exited early")
            if received - anchor - phase_times[-1] < DWELL_S:
                continue
            if phase == len(SCHEDULE) - 1:
                break
            switch_starts.append(time.monotonic() - anchor)
            stop(workers)
            workers.clear()
            phase += 1
            label = SCHEDULE[phase]
            if label != "idle":
                kind, _, count = label.partition("-")
                for _ in range(int(count) if count else 1):
                    workers.append(subprocess.Popen([sys.executable, "-c", WORKERS[kind]]))
            phase_times.append(time.monotonic() - anchor)
            print(f"{phase_times[-1]:.1f} s: {label}", flush=True)
    finally:
        stop(workers)
        receiver.terminate()
        try:
            receiver.wait(timeout=3)
        except subprocess.TimeoutExpired:
            receiver.kill()
            receiver.wait()
        receiver.stdout.close()
    np.savez_compressed(output, power=np.concatenate(powers), time_s=np.concatenate(sample_times),
                        freq_hz=FREQ_HZ, labels=SCHEDULE, phase_s=phase_times,
                        switch_s=switch_starts, timing_delta_s=received - anchor -
                        len(powers) * ROWS_PER_READ * row_period, center_hz=CENTER, gain_db=GAIN)


if __name__ == "__main__":
    main()
