"""Independently retest the 2.096–2.104 MHz candidate at two distances."""
from datetime import datetime
from pathlib import Path
import numpy as np
from measure_macbook import capture, workload


def main():
    rng = np.random.default_rng(1204)
    capture_dir = Path(__file__).resolve().parents[1] / 'captures'
    capture_dir.mkdir(exist_ok=True)
    output = capture_dir / f'confirm-2100-{datetime.now():%Y%m%d-%H%M%S}.npz'
    positions = ['near','far','far','near']
    spectra = np.full((4, 4, 2, 256), np.nan)
    last = None
    for block, pos in enumerate(positions):
        if pos != last:
            instruction = ('2 cm above the keyboard' if pos == 'near' else
                           'at least 30 cm away from the MacBook')
            input(f'Place antenna {instruction}, keep dongle and USB cable fixed, then press Return: ')
        last = pos
        for pair, first in enumerate(rng.permutation([0,0,1,1])):
            for on in (first, 1-first):
                print(f'{pos} block {block+1}/4 pair {pair+1}/4 load={on}', flush=True)
                with workload(on):
                    # Two separate acquisitions, averaged in linear power.
                    frames = np.array([capture(2000000),capture(2000000)])
                    spectra[block,pair,on] = 10*np.log10((10**(frames/10)).mean(0))
                np.savez(output, power_db=spectra, positions=positions,
                         freq_hz=2000000-1024000+4000+8000*np.arange(256))
    print(output)


if __name__ == '__main__':
    main()
