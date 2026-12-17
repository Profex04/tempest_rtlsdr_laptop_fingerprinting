# MacBook workload waterfall dataset

**Status · 16 December 2026**

## Evidence so far

- The near/far retest found a near-zero load effect at 2.100 MHz. The 69.720 MHz bin separated compute and memory in an early fixed-position pilot, with weaker performance at higher worker counts and on a later day. [Project summary](../SDR_Project_Summary.md) · [Stress notebook](SDR_Workload_Stress.ipynb)
- The 1–301 MHz survey recorded 24 discovery sweeps and 32 validation sweeps at one close keyboard placement. A ridge classifier on six selected bands scored 16/32 on validation. These sweeps provide averaged spectra for screening. The 221.927 MHz contrast kept the same direction at both worker counts. The broader 147–160 and 174–183 MHz regions are exploratory leads from the same survey. [Survey report and plots](Labeled_Survey_Report.md)
- The older 69.5 MHz waterfalls have 31 rows at 16 ms spacing. An exploratory next-day check got 30/60 with average spectral shape and 30/60 after adding temporal variability and lag-one correlation. This result motivates collecting longer waterfalls at the new tunings before judging the value of temporal features.
- The [capture runner](../scripts/capture_waterfall_dataset.py) recorded 16 complete sets across two heights. The [dataset index](../scripts/waterfall_dataset.py) lists 112 trials and 448 waterfalls. See the [model and training plan](Waterfall_Model_Plan.md) for the proposed 2 mm to 10 mm transfer test.

## Capture contract

One set uses one fixed antenna placement. It contains seven randomized workload trials. Each trial keeps its workload active while the SDR visits all four tunings. The starting tuning rotates across trials. File paths and capture metadata are indexed under the same set and trial IDs, and the training view exposes completed sets.

| Tuner center (MHz) | Purpose |
| ---: | --- |
| 69.499997 | Reference window around the legacy 69.720 MHz feature |
| 154.600 | Close-up in the 147–160 MHz lead |
| 177.400 | Close-up in the 174–183 MHz lead |
| 221.677 | Close-up covering the 221.927 MHz lead away from tuner center |

Each decoded waterfall is a **`float32[1000, 4096]` array**, ordered time by frequency. The radio samples at 2.048 MS/s. After an initial 0.5-second discard, eight seconds of IQ samples produce 4096-point Hann-windowed FFTs at 500 Hz bin spacing. Four successive FFT power spectra are averaged per row, for 8 ms rows. The file stores relative dB power across the full frequency grid. CNN preprocessing can use the central roughly 1.6 MHz, mask the tuner-center artifact, and take finer crops while preserving the captured frequency spacing.

| Output label | Compute workers | Memory workers | Trials per set | Waterfalls per set |
| --- | --- | --- | ---: | ---: |
| `idle` | 0 | 0 | 1 | 4 |
| `compute` | 2 or 4 | 0 | 2 | 8 |
| `memory` | 0 | 2 or 4 | 2 | 8 |
| `mixed` | 1 or 2 | 1 or 2, matched to compute | 2 | 8 |

Worker counts describe intensity and remain metadata for the four-class task. The seven workload-and-intensity configurations are balanced. The four workload labels occur in a 1:2:2:2 ratio, so the majority-class accuracy baseline is 2/7 and the balanced accuracy baseline is 1/4. One default run records **one set, seven trials, and 28 waterfalls** at the specified placement. `--sets N` records `7N` trials and `28N` waterfalls at that placement. A single-band CNN can start from a channel-first tensor of shape `[batch, 1, time, frequency]` and output four class scores. One-second crops have 125 time rows. Keep all crops and all four waterfall files from a trial together when evaluating. The four bands are captured sequentially, so trial-level fusion can combine predictions for a sustained workload. Cross-band timing would require simultaneous receivers.

## Storage and precision

The default `uint8` format keeps every time row and frequency bin. The recorder computes power in floating point and rounds the dB values in each frequency column to 256 levels spanning that column's eight-second minimum and maximum. Constant columns have zero step. Each `.npz` holds the codes and two float32 calibration vectors. Decode with `power_db = power_u8 * step_db + offset_db` before normalizing or extracting features. [load_power_db](../scripts/waterfall_dataset.py) handles both these archives and the optional `--storage float32` files.

On 16 December, one temporary live recording per tuning was written in both formats. Each 8-bit archive used 4,129,534 bytes including calibration, compared with 16,384,128 bytes for a float32 file. That gives approximately 116 MB per set and 5.55 GB for 48 sets. The temporary comparisons were excluded from training.

| Tuning (MHz) | RMS reconstruction error (dB) | Largest absolute error (dB) |
| ---: | ---: | ---: |
| 69.499997 | 0.0179 | 0.0499 |
| 154.600 | 0.0192 | 0.0508 |
| 177.400 | 0.0215 | 0.0548 |
| 221.677 | 0.0179 | 0.0480 |

The 69.720 MHz nearest-centroid classifier produced identical decisions for all 60 held-out same-intensity examples across the three complete older stress recordings after a quantization round trip. Those files used coarser 8 kHz bins. Evaluate the CNN on matched float32 and quantized examples when labeled high-resolution data are available.

## Host diagnostics

The `training_waterfalls` view exposes these fields per tuning. Keep diagnostics out of the RF classifier inputs. Use them to check load matching and investigate drift.

| Fields | Interpretation |
| --- | --- |
| `system_cpu_pct` | Aggregate CPU busy time, 0–100%, from the change in host CPU ticks over the SDR command including startup and settling |
| `window_worker_cpu_pct` | Sum of workload process CPU percentages after capture, with 100% per logical CPU |
| `battery_pct`, `on_ac_power`, `charging` | Battery percentage and separate flags for AC connection and active charging |
| `cpu_temp_c`, `thermal_state` | CPU temperature in °C and the thermal state text reported by mactop |
| `efficiency_mhz`, `performance_mhz` | Efficiency and performance cluster frequency readings in MHz |
| `memory_pressure_level`, `dram_read_gbps`, `dram_write_gbps` | macOS memory pressure code and system DRAM read and write rates in GB/s |
| `screen_brightness_pct`, `external_display_count` | Built-in brightness setting and online external display count |
| `telemetry_at`, `telemetry_source`, `storage` | UTC snapshot timestamp, provider, and file encoding |

The script samples hardware after each RF recording while workers are active. This keeps the monitor's startup activity outside the recorded interval. CPU temperature, cluster speeds and bandwidth are snapshots and may change during the recording. Older rows and unavailable measurements carry SQL `NULL`. [Telemetry reader](../scripts/mac_telemetry.py) · [mactop](https://github.com/metaspartan/mactop)

## Methodology and capture audit

GPT‑6.3 Astra at high reasoning effort reproduced the survey result and reviewed the capture and index code. The audit kept the four tunings, duration, grid, and workload schedule. It added per-tuning worker CPU readings, receiver logs, and capture dates. The recorder rejects reported receiver configuration errors and short reads. Before resuming or publishing a set it verifies the schedule and the shape, dtype, and finite power values of all committed files.

Existing databases are migrated when opened for writing. The migration preserves waterfall files and leaves unavailable diagnostic fields empty. In `training_waterfalls`, `single_day=1` identifies sets whose tuning captures all fell on one recorded local day. Multi-day sets and older sets with unverified tuning dates remain available. Use the verified single-day sets for strict day holdouts.

Synthetic checks verified that an eight-second input preserves nearby tones at the stored frequency spacing, and that interrupted runs can resume after the index and files are checked. The first live session covered two heights on one day.

## Collection and model evaluation

1. **Run a live pilot at three positions.** Mark the existing near-keyboard position, then vary lateral offset and height in separate placements while keeping antenna orientation and USB routing fixed. Record the geometry, receiver gain, charger state, and receiving computer. Run one set at each placement and inspect coverage of all four tunings, the ADC rail fraction, the center and edges of spectra, and worker activity. Review the 221.927 MHz contrast on a fresh day.
2. **Check the pickup path before scaling.** The MacBook hosted the SDR for the wide sweep. Repeat a short check with a matched 50 Ω input termination and, where practical, a separate receiving computer. Record the geometry and cable arrangement for each check. The controls help distinguish antenna pickup from receiver, cable, and host contributions.
3. **Check repeatability before expanding across placements.** The audit proposed six sets per day on three days at the reference position for a focused first evaluation. That is 18 sets, 126 trials, and 504 waterfalls. Hold out a whole day and check whether the signal repeats before investing in a larger crossed design.
4. **Expand the dataset in balanced blocks.** Collect all seven workload configurations at every placement and rotate placement order across days. Target 24 crossed sets for a first learning-curve check and provisionally 48 crossed sets over eight days, three positions, and two sets per position-day. Reserve two entire days for final testing. Select final day splits from the verified single-day sets. The 48-set plan would produce 336 workload trials and 1,344 waterfall files. Signal repeatability and held-out results determine whether more sets would help.
5. **Compare signal and model baselines.** Start with average received level, gain-normalized spectral shape, and simple temporal features. For the CNN, compare local spectral crops with time-preserving and time-shuffled inputs. Select frequencies, crop sizes, normalization, and model settings using training days. Report balanced accuracy and per-class recall, including compute versus memory at matched worker counts. Evaluate a held-out placement separately if deployment requires position transfer.
6. **Scope claims to the labels tested.** Idle includes ordinary background activity. Compute and memory come from scripted arithmetic and memory copies, and mixed runs both worker types. Testing generalization to other applications requires additional implementations and an implementation-level holdout.
