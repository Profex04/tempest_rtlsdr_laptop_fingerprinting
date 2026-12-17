"""Capture randomized near-keyboard workload spectra and waterfalls."""
import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np

from measure_macbook import FFT, GAIN, RATE, RTL

CENTER = 69_499_997
BAND_CENTER = 69_719_997
LABELS = ("idle", "ambient", "compute-4", "memory-4", "compute-8", "memory-8")
WORKER_COUNTS = (0, 1, 4, 4, 8, 8)
WORKERS = {
    "compute": """x = 1
while True:
    x = (1664525 * x + 1013904223) & 0xffffffff
""",
    "memory": """import numpy as np
a = np.ones(2**23)
b = np.empty_like(a)
while True:
    np.copyto(b, a)
    np.copyto(a, b)
""",
    "ambient": """import time
x = 1
while True:
    end = time.monotonic() + 0.05
    while time.monotonic() < end:
        for _ in range(500):
            x = (1664525 * x + 1013904223) & 0xffffffff
    time.sleep(0.15)
""",
}
FFT_PER_ROW = 8
WIDTH_HZ = 8_000
FREQ_HZ = CENTER - RATE // 2 + WIDTH_HZ // 2 + WIDTH_HZ * np.arange(RATE // WIDTH_HZ)
WINDOW = np.hanning(FFT)


class Receiver:
    """Drain one RTL-SDR stream throughout the experiment."""

    def __enter__(self):
        self.process = subprocess.Popen(
            [str(RTL), "-f", str(CENTER), "-s", str(RATE), "-g", str(GAIN), "-"],
            stdout=subprocess.PIPE)
        self.condition = threading.Condition()
        self.generation = 0
        self.samples = b""
        self.closed = False
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()
        return self

    def read(self):
        while True:
            samples = self.process.stdout.read(2 * RATE)
            with self.condition:
                if len(samples) != 2 * RATE:
                    self.closed = True
                    self.condition.notify_all()
                    return
                self.samples = samples
                self.generation += 1
                self.condition.notify_all()

    def capture(self):
        with self.condition:
            # Skip the chunk that may already be partly acquired.
            target = self.generation + 2
            ready = self.condition.wait_for(
                lambda: self.closed or self.generation >= target, timeout=12)
            if not ready or self.closed:
                raise RuntimeError("RTL-SDR stopped delivering IQ samples")
            return self.samples

    def __exit__(self, *_):
        self.process.terminate()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.reader.join()
        self.process.stdout.close()


def waterfall(samples):
    # Match the earlier experiment by discarding the first half-second.
    iq = np.frombuffer(samples, dtype=np.uint8)[RATE:].astype(np.float32) - 127.5
    frames = (iq[::2] + 1j * iq[1::2]).reshape(-1, FFT)
    count = len(frames) // FFT_PER_ROW * FFT_PER_ROW
    spectra = np.fft.fftshift(np.fft.fft(frames[:count] * WINDOW), axes=1)
    power = np.abs(spectra) ** 2
    return power.reshape(-1, FFT_PER_ROW, len(FREQ_HZ), FFT // len(FREQ_HZ)).mean(axis=(1, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=5, help="randomized blocks per session")
    parser.add_argument("--seed", type=int, default=69720)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    orders = np.array([[rng.permutation(len(LABELS)) for _ in range(args.blocks)] for _ in range(3)])
    shape = (*orders.shape, RATE // (2 * FFT * FFT_PER_ROW), len(FREQ_HZ))
    power = np.full(shape, np.nan, dtype=np.float32)
    cpu_pct = np.full(orders.shape, np.nan)
    started = np.zeros(orders.shape, dtype=np.float64)
    directory = Path(__file__).resolve().parents[1] / "captures"
    directory.mkdir(exist_ok=True)
    output = directory / f"stress-near-{datetime.now():%Y%m%d-%H%M%S}.npz"
    print(output, flush=True)
    with Receiver() as receiver:
        receiver.capture()
        for session, session_orders in enumerate(orders):
            if session:
                print("Cooling for 30 s before the next session", flush=True)
                time.sleep(30)
            for block, order in enumerate(session_orders):
                for index in order:
                    label = LABELS[index]
                    print(f"Session {session + 1}/3, block {block + 1}/{args.blocks}: {label}", flush=True)
                    processes = []
                    try:
                        for _ in range(WORKER_COUNTS[index]):
                            processes.append(subprocess.Popen(
                                [sys.executable, "-c", WORKERS[label.split("-")[0]]]))
                        time.sleep(1.5)
                        started[session, block, index] = time.time()
                        power[session, block, index] = waterfall(receiver.capture())
                        if any(proc.poll() is not None for proc in processes):
                            raise RuntimeError(f"A {label} worker exited")
                        if processes:
                            pids = ",".join(str(proc.pid) for proc in processes)
                            stats = subprocess.check_output(["ps", "-o", "%cpu=", "-p", pids], text=True)
                            cpu_pct[session, block, index] = sum(float(value) for value in stats.split())
                        else:
                            cpu_pct[session, block, index] = 0
                    finally:
                        for proc in processes:
                            proc.terminate()
                        for proc in processes:
                            proc.wait()
                    np.savez_compressed(output, power=power, labels=LABELS, freq_hz=FREQ_HZ,
                                        time_s=(np.arange(power.shape[-2]) + 0.5) * FFT_PER_ROW * FFT / RATE,
                                        orders=orders, cpu_pct=cpu_pct, started=started,
                                        worker_counts=WORKER_COUNTS, center_hz=CENTER,
                                        band_center_hz=BAND_CENTER, gain_db=GAIN, seed=args.seed)
    print(output, flush=True)


if __name__ == "__main__":
    main()
