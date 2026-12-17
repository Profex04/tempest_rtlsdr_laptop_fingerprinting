# MacBook workload classification from radio-frequency waterfalls

This dataset pairs radio-frequency (RF) measurements near a MacBook keyboard with four scripted workloads. The prediction task is to identify the workload from how power varies over time and frequency. Each file contains an **8-second waterfall with 1,000 time rows and 4,096 frequency bins**.

## What counts as an example?

One **trial** runs one workload and records four frequency bands **in sequence**. The four waterfalls share a label, but their time axes start at different moments. Use `(set_id, trial_number)` to group them and `center_hz` to select a band. For a four-band model, sort by `center_hz` and treat the recordings as separate views of the trial. Row 100 in one band has no simultaneous counterpart in another.

One **set** holds the antenna fixed for seven trials in randomized order. Each set adds 28 files. Worker counts describe the processes launched for a trial. The target column is `workload`.

| Label | Activity added to normal system and recording activity | Compute + memory workers | Trials per set |
| --- | --- | --- | ---: |
| `idle` | No added workload | 0 + 0 | 1 |
| `compute` | Repeated 32-bit integer arithmetic in Python | 2 + 0 or 4 + 0 | 2 |
| `memory` | Repeated copies between two 64 MiB NumPy arrays per worker | 0 + 2 or 0 + 4 | 2 |
| `mixed` | Both types of worker running concurrently | 1 + 1 or 2 + 2 | 2 |

**Snapshot on 2026-12-16** — 16 complete sets, 112 trials and 448 files. There are 16 idle trials and 32 trials each for compute, memory and mixed. The antenna was horizontal at `keyboard-right` for eight sets at 2 mm followed by eight at 10 mm. The example below counts the actual contents of your copy as the dataset grows.

## Load a recording

Keep `dataset.sqlite3` and the entire `waterfalls/` directory together. The SQLite view `training_waterfalls` lists one file per row for completed sets. Its `file_path` values are relative to the directory containing the database. The underlying tables (`capture_sets`, `trials` and `waterfalls`) can also include unfinished captures.

Run this from the directory containing this README with Python 3 and NumPy. No recording hardware or project code is needed.

```python
from contextlib import closing
from pathlib import Path
import sqlite3
import numpy as np

root = Path.cwd()
uri = (root / "dataset.sqlite3").as_uri() + "?mode=ro"
with closing(sqlite3.connect(uri, uri=True)) as db:
    db.row_factory = sqlite3.Row
    rows = db.execute("""
        SELECT * FROM training_waterfalls
        ORDER BY set_id, trial_number, center_hz
    """).fetchall()

sets = {r["set_id"] for r in rows}
trials = {(r["set_id"], r["trial_number"]) for r in rows}
print(len(sets), "sets,", len(trials), "trials,", len(rows), "files")

def load_db(row):
    path = root / row["file_path"]
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r", allow_pickle=False)
    with np.load(path, allow_pickle=False) as data:
        return data["power_u8"] * data["step_db"] + data["offset_db"]

row = rows[0]
power_db = load_db(row)
print(row["workload"], row["center_hz"], power_db.shape, power_db.dtype)
```

The snapshot uses 8-bit `.npz` archives. **Decode before comparing frequency bins or files.** Each column has its own scale over the full eight seconds. A code of 128 can correspond to different power values across columns.

| Array | Type and shape | Meaning |
| --- | --- | --- |
| `power_u8` | uint8 (1000, 4096) | Power rounded to the nearest of 256 levels per column |
| `offset_db` | float32 (4096,) | Minimum dB value in each column |
| `step_db` | float32 (4096,) | Column range in dB divided by 255, zero for a constant column |

The loader also accepts optional float32 `.npy` recordings, which already contain relative dB values. Both formats preserve the time and frequency grid. The archives omit raw I/Q samples and phase.

## Plot the waterfall

Continue in the same Python session with Matplotlib installed. Time runs upward from the start of the retained samples. Columns increase in frequency, with the tuning center at column 2048 (zero-based). The percentile limits affect only the display.

```python
import matplotlib.pyplot as plt

n_time, n_freq = power_db.shape
df = row["bin_spacing_hz"]
freq_hz = row["center_hz"] + (np.arange(n_freq) - n_freq // 2) * df
dt = row["row_period_s"]
time_s = (np.arange(n_time) + 0.5) * dt
edges_mhz = [(freq_hz[0] - df / 2) / 1e6, (freq_hz[-1] + df / 2) / 1e6]
lo, hi = np.percentile(power_db, [2, 99.5])
fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
image = ax.imshow(power_db, origin="lower", aspect="auto", cmap="magma",
                  extent=[*edges_mhz, 0, n_time * dt], vmin=lo, vmax=hi)
ax.set(xlabel="Frequency (MHz)", ylabel="Time (s)",
       title=f"{row['workload']} · {row['position']} · trial {row['trial_number']}")
ax.ticklabel_format(axis="x", useOffset=False)
fig.colorbar(image, ax=ax, label="Relative power (dB)")
plt.show()
```

## How the recordings were made

The MacBook ran the workloads and recorded the USB output of an RTL-SDR Blog V4. Each trial allowed three seconds for the workload to settle. The receiver rotated the starting band across trials, discarded the first 0.5 seconds at each tuning and retained eight seconds per band.

| Setting | Value |
| --- | --- |
| Nominal center frequencies (Hz) | 69,499,997 · 154,600,000 · 177,400,000 · 221,677,000 |
| Sample rate and nominal bandwidth | 2,048,000 complex samples/s, 2.048 MHz per band |
| Receiver gain | 20.7 dB |
| FFT | 4,096 samples, Hann window, no overlap, 500 Hz bin spacing |
| Time resolution | Four consecutive FFTs per row, 8 ms per row |

The recorder subtracts 127.5 from each unsigned I/Q component, applies the window and shifts the FFT into ascending frequency order. It averages squared FFT magnitudes in linear power before computing `10 * log10(max(mean_power, 1e-12))`. Values are relative to the receiver and processing settings. Absolute RF power in dBm cannot be inferred from them.

## Metadata and evaluation

| Fields in `training_waterfalls` | Interpretation |
| --- | --- |
| `position`, `height_mm`, `offset_x_mm`, `offset_y_mm`, `orientation`, `note` | Operator-recorded placement and setup details |
| `compute_workers`, `memory_workers`, `tune_order` | Scheduled worker counts and a JSON list of center frequencies in acquisition order |
| `host_started_at`, `host_ended_at` | UTC bounds of the receiver command, including startup and discarded samples |
| `capture_day`, `single_day` | Local trial date and set-level day check. A value of 1 confirms one day, 0 indicates multiple days, and NULL means unverified. |
| `adc_rail_fraction`, `receiver_log` | Fraction of retained I/Q component bytes at 0 or 255, and receiver diagnostics |
| `system_cpu_pct`, `window_worker_cpu_pct`, `worker_cpu_pct` | Machine-wide CPU use during the command, summed worker CPU at the end of this band, and the last worker reading for the trial. Worker totals can exceed 100%. |

Additional telemetry includes power source, battery, temperature, thermal state, CPU frequencies, memory pressure, DRAM throughput and display information. Missing readings are SQL `NULL`. Use this information for quality checks. Feeding worker counts, CPU readings or other telemetry to an RF-only classifier can reveal the label.

- **Split by whole set before cropping.** Keep every band and time crop from a trial in the same split. Fit normalization on training data only.
- **Report trial-level results.** Combine band or crop predictions within each trial. Balanced accuracy and per-class recall account for the smaller idle class.
- **Limit claims to the sampled conditions.** The snapshot supports a within-day transfer pilot. Holding out one height also holds out a different time of day because each height was recorded in a separate block. For future day splits, select `single_day = 1` and group by `capture_day`.
- **Check for recording artifacts.** Receiver center tones, band edges, USB activity and host background tasks can affect the spectra. These labels identify scripted workloads. They do not establish which component emitted a signal or how well a model recognizes real applications.
