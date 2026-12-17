# Morning lab checklist · 17 December 2026

**Question for the first session** — Does the 8 kHz grid still distinguish workloads when another computer receives the radio stream?

Leave the existing 448 files intact. Keep the next validation session separate from training. The [overnight RF study](Stream_Study.md) saw 34.4% balanced accuracy on 28 live trials at 10 mm. The signal processing kept up. The classifier tied the level-only control. The overnight CNN experiments use only the older files. All 16 archived sets came from the same date.

For a fresh CNN test, freeze the three [single-tuning full-data checkpoints](cnn/single/) named `all_*.pt`. Use the [inference example](cnn/README.md) with all 4,096 columns of the trailing 1,000 rows in relative dB. Retain original labels and prediction times. Score one settled window per trial, then analyze transition delays separately. Run a control with offline replay of the same measurements to check the inference pipeline. The archived cross-height score belongs to the separate `transfer_*.pt` models.

## Before moving anything

1. Photograph or sketch the current antenna and USB cable route. Measure position relative to two keyboard landmarks, height above the keycaps, antenna orientation, cable bends and connector position. The overnight placement was reported as 10 mm above the keyboard. Its lateral match to the original `keyboard-right` mark is uncertain.
2. Record the time, receiver host, SDR and cable, power source, charger location, active displays, lid angle, background applications and thermals. Stop training, the browser and other avoidable loads before recording. Preserve the same screen and power settings for the comparison.
3. Check the old data with `python scripts/capture_waterfall_dataset.py --status` in radioconda. The expected starting point is 16 complete sets and 448 files. Keep new validation data in a separate directory.

## First comparisons

| Run | Change | Keep fixed | Useful outcome |
| --- | --- | --- | --- |
| A | Repeat the original 10 mm live test on the MacBook | Current antenna and cable | Establish whether yesterday's result repeats. |
| B | Move SDR acquisition to a separate computer | Workloads still run on the MacBook, same 10 mm antenna geometry | See whether the workload contrast follows the measured MacBook across receiver hosts. |
| C | Substitute a matched 50 Ω termination for the antenna, with bias tee off | Original receiver host, workload schedule and cable | Check for receiver or conducted pickup that survives removal of the antenna. |
| D | Return to A, then measure at 2 mm and revisit 10 mm | Receiver host, keyboard reference, workload mix | Check drift and determine whether the stronger 2 mm result repeats. Reverse height order next session. |

If only the MacBook is available, start with A and D. The current live script starts workloads on the **same** host as the radio. Running it unchanged on a second computer would stress that second computer. For B use separate workload and receiver processes with synchronized trial boundaries and logs. No separate-host experiment has been run.

## Settings, checks and decision

- Use 69,499,997 Hz, 2.048 MS/s, 20.7 dB gain, 4,096-point Hann FFT, four linear power averages per row, 8 ms rows and 500 Hz bins. Include the normal idle recording overhead. Use a fresh randomized seed per block and keep compute, memory and mixed matched at two and four workers.
- For A the existing ridge repeat is `python scripts/stream_live.py --seed 314159`. This runs four seven-trial blocks and saves **decisions only**. The short unlabelled receiver check is `python scripts/check_stream_grid.py`. These commands use the SDR. They do not evaluate the CNN. For paired spectral contrasts and CNN scoring, retain labelled waterfall windows separately with the same radio settings.
- Keep every trial and crop from each set together. Score one final eight-second decision per trial. Track the 8 kHz pattern near 68.9355, 68.9435, 68.9995 and 69.3915 MHz, its neighboring bins, and the power-only control. Compare sign, size and variability at both worker counts. The unlabelled retuning comparison was +0.957 at fixed RF versus −0.147 at fixed receiver bin. It cannot identify the emitter.
- Freeze models, preprocessing and the new evaluation schedule before collecting labels. Use at least four randomized blocks per condition for a pilot. Follow the [existing pilot criteria](Stream_Study_Protocol.md) and report the full confusion matrix. Check idle/compute and memory/mixed separately. If results depend on cable routing, receiver host or only a single session, investigate those effects before bulk capture. Keep a later day entirely untouched for confirmation.
