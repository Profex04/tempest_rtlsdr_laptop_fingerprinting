# Tracing the 8 kHz grid near 69.5 MHz

**17 December 2026 · 10:37–10:51 JST**

The pattern remained with both display cables removed and the MacBook running on battery. It fell to background when the antenna cable was disconnected at the SDR and returned when reconnected. The strongest evidence points to pickup through the antenna assembly. The physical emitter remains unidentified.

![Display and antenna controls, with connected and open-input spectra](diagnostics/video_comb.png)

## Measured changes

Each row represents four eight-second recordings, including idle twice, compute with two workers and memory with two workers. The first five runs kept the antenna at the reported 2 mm height over the keyboard. The external display count and power state were checked in macOS. These are sequential, short diagnostics. The four recordings within a condition share one cable setup.

| Configuration in acquisition order | Power | Peak contrast at 8 Hz resolution | Contrast at original 500 Hz spacing |
| --- | --- | ---: | ---: |
| Both video cables removed | Battery | 7.71 dB | 0.480 dB |
| HDMI only | Battery | 7.98 dB | 0.561 dB |
| USB-C video only | AC | 6.42 dB | 0.364 dB |
| Both video cables connected | AC | 6.45 dB | 0.355 dB |
| Both video cables removed again | Battery | 7.19 dB | 0.425 dB |
| Antenna moved away, still connected | Battery | 11.18 dB | 0.937 dB |
| Antenna cable removed at SDR, input open | Battery | 0.21 dB | −0.008 dB |
| Antenna reconnected and returned to 2 mm | Battery | 3.25 dB | 0.076 dB |

- HDMI changed the mean by about +0.26 dB on battery and +0.03 dB with USB-C attached. A small effect is difficult to separate from time variation. USB-C changed power source and screen brightness, so its independent contribution cannot be estimated. Neither video cable is necessary for the grid to appear.
- The coarse background increased from 33.40 to 34.30 relative dB after the antenna moved away. The stronger contrast there cannot be explained by a quieter coarse background. Changing the position also changes cable routing, orientation and coupling. The weak return at the original nominal height shows why height alone is insufficient.
- The open-input residual peak was at the edge of the folded interval. In the offset range occupied by the connected antenna (roughly −500 to −100 Hz), the open-input maximum averaged 0.06 dB. A separate isolated line around 69.077 MHz remained visible in the plot. An open connector changes the input impedance and can still pick up signals. A matched termination would improve this control.
- In a separate [sample-rate check](diagnostics/comb_rate_20261217_104611.json), 2.048 → 1.024 → 1.024 → 2.048 MS/s gave peaks of 9.06, 9.86, 9.57 and 8.37 dB on the same 96 frequencies, with offsets −331, −339, −339 and −331 Hz. The grid persisted at both rates. This test used half as many frequencies as the table and the USB link remained active throughout.

## How the grid was measured

This is spacing between radio-frequency lines, not a temporal 8 kHz signal sampled by the 125-row/s waterfall. The RTL-SDR used 69,499,997 Hz center frequency, 20.7 dB gain and 2.048 MS/s, discarding the initial 0.5 seconds. The [capture script](../scripts/video_comb.py) produced two representations of each measurement.

1. The existing 4,096-point pipeline preserves 500 Hz bins and 8 ms rows. Use the 192 groups of 16 bins in the two usable strips of the [streaming study](Stream_Study.md). Average the two bins at positions 7–8 relative to the mean of positions 0–4 and 11–15. Yesterday's eight 2 mm idle recordings with two displays and AC had 0.80 dB mean coarse contrast, versus 0.37 dB for today's two idle measurements with both displays connected. The earlier recordings lack the longer FFTs.
2. For finer resolution, average linear powers from 64 Hann-windowed, 125 ms FFTs and convert to dB. Around each nominal multiple of 8 kHz, subtract the local median 1.5–3.5 kHz away. Average all 192 aligned profiles, then find the peak. A control point 2 kHz away remained within 0.10 dB of zero on average in each run. Selecting the peak on one half of the frequencies and measuring on the other gave the same qualitative conclusion. The different bandwidths and estimators make the two columns unsuitable for direct subtraction.

The [per-recording CSV](diagnostics/video_comb.csv) includes both measures and a sub-bin spacing estimate for sufficiently strong peaks. Strong runs were consistent with approximately 7,999.96 Hz spacing. The receiver clock and emitter frequency have not been independently calibrated. [USB 2.0 microframes](https://www.usb.org/sites/default/files/usb_20g.pdf) occur every 125 µs at high speed, compatible with this spacing. The agreement alone cannot distinguish a USB source from another periodic emitter.

## Implications and next test

Do not yet mask the comb or use its absolute level as evidence of workload. Compare the same frozen classifier on intact and comb-masked inputs under separately held-out cable layouts. Check whether any workload contrast follows the MacBook when the SDR runs on another host. Mark antenna position and cable route, hold receiver activity constant, and vary only the measured MacBook's workload. If available, compare a matched 50 Ω load directly on the receiver with that same load at the end of the antenna cable to test cable pickup.

All 32 diagnostic waterfalls and folded spectra are separate from training in `captures/video-comb/`. The four rate controls retained summaries only. Rebuild the table data and figure with `python scripts/plot_video_comb.py` from the project root in radioconda. The [rate control](../scripts/comb_rate_control.py) and capture script operate the radio. No new training sets were added.
