"""Measure RF power during controlled, randomized pairs of MacBook CPU loads."""
from pathlib import Path
import argparse
import contextlib
import datetime
import random
import subprocess
import sys
import time

import numpy as np

RATE = 2048000
FFT = 4096
CENTERS = (2000000, 5000000, 10000000)
GAIN = 20.7
RTL = Path(sys.executable).parent / 'rtl_sdr'


def capture(center):
    count = RATE
    cmd = [str(RTL), '-f', str(center), '-s', str(RATE), '-g', str(GAIN),
           '-n', str(count), '-']
    run = subprocess.run(cmd, capture_output=True, timeout=15)
    if run.returncode or len(run.stdout) != 2 * count:
        raise RuntimeError(f'Capture at {center} Hz returned {len(run.stdout)} bytes.\n'
                           + run.stderr.decode(errors='replace'))
    # Discard the first half second after the tuner opens.
    iq = np.frombuffer(run.stdout, dtype=np.uint8)[count:].astype(np.float32) - 127.5
    frames = (iq[::2] + 1j * iq[1::2]).reshape(-1, FFT)
    spectra = np.fft.fftshift(np.fft.fft(frames * np.hanning(FFT)), axes=1)
    # Fixed 8 kHz bands. Use relative dB for paired comparisons.
    power = (abs(spectra)**2).reshape(len(frames), -1, 16).mean(axis=(0, 2))
    return 10 * np.log10(np.maximum(power, 1e-12))


@contextlib.contextmanager
def workload(on):
    workers = []
    try:
        if on:
            for _ in range(4):
                workers.append(subprocess.Popen(['/usr/bin/yes'], stdout=subprocess.DEVNULL))
        time.sleep(2)
        yield
    finally:
        for proc in workers:
            proc.terminate()
        for proc in workers:
            proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--position', choices=['near', 'far'], default='near')
    args = parser.parse_args()
    capture(CENTERS[0])  # Check USB before running any load.
    rng = random.Random(42)
    seed_time = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    capture_dir = Path(__file__).resolve().parents[1] / 'captures'
    capture_dir.mkdir(exist_ok=True)
    out = capture_dir / f'rf-{args.position}-{seed_time}.npz'
    data = np.full((10, 2, len(CENTERS), FFT // 16), np.nan)
    order = [0, 1] * 2 + [0, 1] * 3
    for start, end in [(0, 4), (4, 10)]:
        chunk = order[start:end]
        rng.shuffle(chunk)
        order[start:end] = chunk
    for pair, first in enumerate(order):
        for on in [first, 1-first]:
            print(f'Pair {pair+1}/10, load={on}', flush=True)
            with workload(on):
                for band, center in enumerate(CENTERS):
                    data[pair, on, band] = capture(center)
            np.savez(out, power_db=data, centers_hz=CENTERS, first_load=order,
                     sample_rate=RATE, fft=FFT, gain_db=GAIN, position=args.position)
    print(f'Saved {out}')


if __name__ == '__main__':
    main()
