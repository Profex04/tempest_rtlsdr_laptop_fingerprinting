"""Vary sample rate while measuring the same absolute RF intervals at 8 Hz resolution."""

from datetime import datetime
import json
import subprocess

import numpy as np

from video_comb import CENTER, GAIN, RTL, mac_telemetry, fine
from stream_band_analysis import OUT, INDEX


def main():
    # Two 384 kHz strips in all measurements. Avoid passband edges at the lower rate.
    idx = INDEX.reshape(2, -1)
    idx = np.r_[idx[0, -768:], idx[1, :768]]
    result = []
    for rate in (2048000, 1024000, 1024000, 2048000):
        display = mac_telemetry.displays()
        power = mac_telemetry.basic_power()
        n = rate * 17 // 2
        command = [
            str(RTL),
            "-f",
            str(CENTER),
            "-s",
            str(rate),
            "-g",
            str(GAIN),
            "-n",
            str(n),
            "-",
        ]
        t = datetime.now().astimezone().isoformat()
        done = subprocess.run(command, capture_output=True, timeout=25, check=True)
        msg = done.stderr.decode(errors="replace").lower()
        if len(done.stdout) != n * 2 or any(
            s in msg
            for s in [
                "lost at least",
                "samples lost",
                "failed",
                "not locked",
                "usb error",
                "automatic",
            ]
        ):
            raise RuntimeError("Invalid receiver configuration or dropped samples")
        data = fine(memoryview(done.stdout)[rate:], rate, idx)
        profile = data.mean(0)
        peak = int(profile.argmax())
        item = dict(
            start=t,
            rate=rate,
            offset_hz=(peak - 500) * 8 - 3,
            peak_db=float(profile[peak]),
            control_db=float(profile[(peak + 250) % 1000]),
            **power,
            **display,
        )
        result.append(item)
        print(item, flush=True)
    (
        OUT / ("comb_rate_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json")
    ).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
