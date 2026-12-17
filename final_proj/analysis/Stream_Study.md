# Can one SDR tuning identify MacBook workloads?

**17 December 2026 · 10 mm above the keyboard**

The receiver and MacBook sustained continuous processing at 69.499997 MHz, with one decision every 256 ms. The four-class model matched the power-only control at 34.4% balanced accuracy on 28 fresh trials. **Pause new training captures.** The 16 existing sets remain unchanged. The two live experiments saved timing, predictions and aggregate diagnostics only.

## Which tuning to use

Before model fitting, compare the first four and last four archived 2 mm sets. For each set, subtract the compute mean spectrum from the memory mean spectrum after removing each recording's median level. Each workload includes two and four workers. Correlate the two four-set averages across frequency. Repeat for lag-one autocorrelation of 16 kHz local dB averages. The correlations measure repeatability across frequency, with neighboring bins correlated. They are descriptive.

| Center (MHz) | Mean spectral contrast, r | Local 8 ms lag contrast, r | Best 2 mm development BA |
| ---: | ---: | ---: | ---: |
| 69.499997 | **0.857** | **0.735** | **76.6%** |
| 154.600 | 0.302 | 0.068 | 59.4% |
| 177.400 | 0.028 | 0.105 | 56.3% |
| 221.677 | 0.038 | 0.012 | 51.6% |

BA is the average of the four class recalls. Random guessing gives 25% in expectation. Development scores selected among multiple feature and penalty choices on the same folds, so they are optimistic. Only the selected 69.5 MHz candidate went through live validation. [Pre-fit measurements](diagnostics/stream_profile.json) · [Selection table](diagnostics/stream_selection.json)

![Frequency-dependent workload contrast and exploratory window-length checks](diagnostics/Stream_Diagnostics.png)

## Resolution and latency

The nominal 2.048 MHz window spans 68.475997 to 70.523997 MHz. Keep 4,096 FFT bins and the original 8 ms rows. Use 3,072 columns after excluding 248 kHz at either edge and a 16 kHz central guard. This preserves 1.536 MHz of simultaneous observations. A 2 ms Hann-windowed transform gives 500 Hz spacing and about 750 Hz equivalent noise bandwidth. Average four consecutive linear power spectra before conversion to dB. The retained power series samples at 125 Hz and cannot resolve envelope frequencies above 62.5 Hz without aliasing. Faster variations would require new acquisition settings.

For one bin, the median measured row standard deviation was about 2.32 dB across the 2 mm reference recordings. Under independent noise, averaging 250 rows (2 s) gives about 0.147 dB standard error, versus 0.073 dB at 1,000 rows (8 s). Dependence and drift can dominate this estimate. The [protocol](Stream_Study_Protocol.md) details the numerical assumptions and criteria.

Streaming requires 4.096 MB/s of unsigned complex I/Q and 500 FFTs per second. The implementation reads 32 rows per hop, retains 1,024 rows of the usable strips in memory (12 MiB) and evaluates the last 1,000. Across 1,201 updates there were zero processing overruns and no reported receiver warnings. Median, 95th percentile and maximum processing times after each buffer read were 15.4, 23.1 and 31.0 ms. The longest interval between completed reads was 259.2 ms. These figures describe throughput. The first prediction needs about eight seconds and workload change detection latency remains unmeasured.

## Two independent questions

**Transfer across heights.** Fit class-balanced ridge regression to the 56 archived 2 mm trials. During leave-one-set-out selection, training-only standardization and optional feature ranking occur inside each fold. The chosen 12,576 features comprise native means, standard deviations and autocorrelation estimates at 8 and 64 ms plus three dynamic summaries per 16 kHz local envelope. A separate one-number control selected 177.4 MHz on the development data. On 56 archived 10 mm trials, the selected model scored 34.4% BA and 41.7% active recall, below the 40% and 45% gates. The level control scored 45.3% BA but only 27.1% active recall. The main model showed some association with the labels (permutation p = 0.0011), yet predicted mixed on 40/56 trials. All 2 mm captures preceded the 10 mm block. Placement, time and receiver state are confounded. [Frozen predictions](diagnostics/stream_transfer.json)

**Fresh stream at the same nominal height.** After the failed transfer test, explore calibration using the eight 10 mm sets. A ridge model with 3,072 native spectral means plus 288 local temporal features scored 51.6% BA in leave-one-set-out checks. Fit on all 56 archived 10 mm trials and freeze before the live test. Use one level-only control at the same tuning. The new placement was specified as 10 mm above the keyboard. Exact lateral alignment with the archived position is unverified.

Collect four randomized blocks of seven trials while streaming continuously. Each workload lasts roughly 11.26 s. Score only the final eight-second decision after approximately 3.26 s for settling. The processor runs the workload and the streaming pipeline together. The archived recorder performed its FFT after the workload. This change can affect the observed signal.

| True label ↓ / predicted → | Idle | Compute | Memory | Mixed | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Idle | 2 | 0 | 0 | 2 | 50% |
| Compute | 1 | 1 | 1 | 5 | 12.5% |
| Memory | 3 | 1 | 1 | 3 | 12.5% |
| Mixed | 2 | 1 | 0 | 5 | 62.5% |

Overall accuracy was 9/28 (32.1%). Both models reached 34.4% BA and 29.2% mean active recall. The primary model's one-sided permutation p-values were 0.146 for BA and 0.348 for active recall. Shuffle within blocks, and for active recall additionally within worker count, counting idle predictions as errors. There were only four independent randomized blocks. [Live log and scores](diagnostics/live_validation_20261217_004929.json)

## Which features look useful?

- **Keep fine bins during capture.** In the last six archived 10 mm sets the top 50 absolute memory–compute contrasts all fall at FFT indices congruent to 7 or 8 modulo 16. This is an 8 kHz comb. At 68.999497 MHz the contrast was negative in every 2 mm set but changed sign in several 10 mm sets. Split-half spectral correlation fell from 0.857 to 0.241. The RMS of the mean difference spectrum fell from 0.171 to 0.084 dB.
- **Test local aggregation during inference.** A static 4 kHz average achieved 53.1% exploratory BA at 10 mm versus 45.3% for unpooled static bins at the same penalty. The 8 s temporal model scored 51.6% and a copy retrained with shuffled rows scored 50.0%. A 2 s trailing window yielded 48.4%. One shuffle and eight sets give little evidence that temporal order improves these particular features. [Diagnostics](diagnostics/stream_diagnostics.json)
- **Check where the comb comes from.** Four unlabelled recordings used offsets of 0, +3, +3 and 0 kHz. After removing each 16-bin block's mean, the spectra correlated at 0.957 aligned by RF and −0.147 aligned by receiver bin. The strongest modulo-16 phase moved from 7 to 1 as expected for a six-bin shift. This argues against a fixed baseband artifact. The check concerns the ambient comb, without measuring its workload dependence. [Retuning control](diagnostics/grid_control_20261217_005713.json)

An 8 kHz spacing is consistent with the reciprocal of a 125 μs [high-speed USB microframe](https://www.usb.org/sites/default/files/usb_20g.pdf). A numerical match alone cannot identify the emitter. The next useful control is to repeat the same 10 mm placement and randomized workload schedule with the receiver connected to another computer, keeping the cable route as similar as practical. A separate terminated-input run can check for non-antenna pickup. Compare the same preselected comb bins and active-class predictions. Reserve a fresh session for verification before committing to a large corpus.

## Reproduction

Run from the project root in the radioconda environment. The first five commands use archived files only and recreate reports and fitted models. Use a fresh cache directory for each snapshot. The selection and calibration scripts expect the 16-set 16 December snapshot.

```sh
python scripts/stream_band_analysis.py profile --cache /tmp/stream-study
python scripts/stream_models.py train --cache /tmp/stream-study
python scripts/stream_models.py test --cache /tmp/stream-study
python scripts/stream_live.py --calibrate /tmp/stream-study
python scripts/stream_diagnostics.py --cache /tmp/stream-study
```

For a new live test at 10 mm, `python scripts/stream_live.py --seed 314159` starts the SDR and workloads. The original used seed 271828. The separate `python scripts/check_stream_grid.py` starts the unlabelled tuning control. Both write timestamped JSON into [diagnostics](diagnostics/). No live training files are created by either command.
