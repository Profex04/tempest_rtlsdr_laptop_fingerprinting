"""Compare wideband EMI across randomized idle/load pairs with rtl_power."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from measure_macbook import workload


def sweep(frequency='1M:301M:100k', seconds=8):
    local = Path(sys.executable).with_name('rtl_power')
    receiver = str(local) if local.is_file() else shutil.which('rtl_power')
    if receiver is None:
        raise RuntimeError('rtl_power was not found beside Python or on PATH')
    cmd = [receiver, '-f', frequency, '-g', '20.7', '-i', str(seconds),
           '-1', '-c', '25%', '-w', 'blackman', '-']
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=seconds + 40)
    if run.returncode or not run.stdout.strip():
        raise RuntimeError(run.stderr)
    freq, power = [], []
    for row in csv.reader(run.stdout.splitlines()):
        lo, hi, step = map(float, row[2:5])
        values = np.asarray(row[6:], dtype=float)
        # rtl_power versions may repeat an endpoint in the last column.
        n = min(len(values), round((hi-lo)/step))
        freq.extend(lo + (np.arange(n) + 0.5) * step)
        power.extend(values[:n])
    return np.asarray(freq), np.asarray(power)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--position', choices=['near','far'], default='near')
    args = parser.parse_args()
    order = [0,1,1,0,1,0,0,0,1,1]
    capture_dir = Path(__file__).resolve().parents[1] / 'captures'
    capture_dir.mkdir(exist_ok=True)
    out = capture_dir / f'survey-{args.position}-{datetime.now():%Y%m%d-%H%M%S}.npz'
    data = None
    for pair, first in enumerate(order):
        for on in (first, 1-first):
            print(f'Pair {pair+1}/10, load={on}', flush=True)
            with workload(on):
                freq, power = sweep()
            if data is None:
                axis = freq
                data = np.full((10,2,len(freq)), np.nan)
            if not np.array_equal(axis, freq):
                raise RuntimeError('Sweep grid changed')
            data[pair,on] = power
            np.savez(out, freq_hz=axis, power_db=data, first_load=order,
                     position=args.position, gain_db=20.7)
    print(out)


if __name__ == '__main__':
    main()
