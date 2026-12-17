"""Measure the 8 kHz grid with a fixed RF setup under different display conditions."""

from datetime import datetime
import argparse
import json
from pathlib import Path
import time

import numpy as np
from capture_waterfall_dataset import (
    workers_running,
    record_iq,
    waterfall,
    worker_cpu,
    RTL,
    GAIN,
    RATE,
    mac_telemetry,
)
from stream_band_analysis import BANDS, INDEX
from waterfall_dataset import quantize_db

CENTER = BANDS[0]
ROOT = Path(__file__).resolve().parents[1] / "captures" / "video-comb"
PHASES = np.r_[0:5, 11:16]
SCHEDULE = (("idle", 0, 0), ("compute", 2, 0), ("memory", 0, 2), ("idle", 0, 0))


def coarse(p):
    blocks = p[INDEX].reshape(-1, 16)
    rel = blocks - blocks[:, PHASES].mean(1, keepdims=True)
    return rel[:, 7:9].mean(1), rel.mean(0)


def fine(raw, rate=RATE, index=INDEX):
    # 125 ms Hann windows yield 8 Hz spacing. Average powers, then reference
    # each tooth to the floor 1.5 to 3.5 kHz away. No complex samples written.
    n = rate // 8
    win = np.hanning(n).astype("f")
    total = np.zeros(n)
    frames = np.frombuffer(raw, dtype="uint8").reshape(-1, n, 2)
    for frame in frames:
        z = frame.astype("f") - 127.5
        fft = np.fft.fft((z[:, 0] + 1j * z[:, 1]) * win)
        total += abs(fft) ** 2
    spectrum = 10 * np.log10(np.maximum(np.fft.fftshift(total) / len(frames), 1e-12))
    teeth = index.reshape(-1, 16)[:, 8]
    # A grid center is 3 Hz above the nominal reference at 69,499,997 Hz.
    ix = np.rint((teeth - 2048) * 500 / 8).astype(int) + n // 2
    delta = np.arange(-500, 500)
    rows = spectrum[ix[:, None] + delta]
    mask = (abs(delta * 8) >= 1500) & (abs(delta * 8) < 3500)
    residual = rows - np.median(rows[:, mask], axis=1, keepdims=True)
    return residual.astype("f")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "condition",
        choices=["unplugged", "hdmi", "usbc", "both", "far", "open", "terminated"],
    )
    ap.add_argument("--reverse", action="store_true")
    args = ap.parse_args()
    expected = {"hdmi": 1, "usbc": 1, "both": 2}.get(args.condition, 0)
    positions = {
        "far": "away from Mac and SDR, antenna connected",
        "open": "open SDR input",
        "terminated": "50 ohm SDR termination",
    }
    run = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + args.condition
    print("Run", run, flush=True)
    base = ROOT / run
    logs = []
    for i, (label, c, m) in enumerate(SCHEDULE[::-1] if args.reverse else SCHEDULE):
        state = mac_telemetry.displays()
        if state.get("external_display_count", expected) != expected:
            raise RuntimeError(f"Unexpected display state {state}, expected {expected}")
        with workers_running(c, m) as procs:
            time.sleep(3)
            before = mac_telemetry.cpu_ticks()
            cap = record_iq(str(RTL), CENTER)
            busy = mac_telemetry.cpu_busy_pct(before, mac_telemetry.cpu_ticks())
            pct = worker_cpu(procs) if procs else None
        after = mac_telemetry.displays()
        power, rails = waterfall(cap.iq)
        residual = fine(cap.iq)
        phase = residual.mean(axis=0)
        tooth, profile = coarse(power.mean(0, dtype=float))
        codes, offset, step = quantize_db(power)
        meta = dict(
            condition=args.condition,
            height_mm=2 if args.condition not in positions else None,
            position=positions.get(args.condition, "above keyboard"),
            start=cap.started_at,
            end=cap.ended_at,
            center_hz=CENTER,
            rate=RATE,
            gain_db=GAIN,
            workload=label,
            workers=c + m,
            worker_pct=pct,
            system_pct=busy,
            rail_fraction=rails,
            displays_before=state,
            displays_after=after,
            **mac_telemetry.basic_power(),
            excess_db=tooth.mean(),
            profile_db=profile.tolist(),
            fine_peak_offset_hz=int(8 * (phase.argmax() - 500) - 3),
            fine_peak_db=float(phase.max()),
        )
        base.mkdir(exist_ok=True, parents=True)
        np.savez(
            base / f"{i + 1}_{label}.npz",
            power_u8=codes,
            offset_db=offset,
            step_db=step,
            tooth_grid_db=residual,
        )
        logs.append(meta)
        (base / "run.json").write_text(json.dumps(logs, indent=2) + "\n")
        print(
            label,
            state,
            "AC",
            meta.get("on_ac_power"),
            "grid dB",
            round(meta["excess_db"], 3),
            "fine peak",
            meta["fine_peak_offset_hz"],
            "Hz",
            round(meta["fine_peak_db"], 2),
            "dB",
            flush=True,
        )
        if after.get("external_display_count", expected) != expected:
            raise RuntimeError("Display state changed during recording")


if __name__ == "__main__":
    main()
