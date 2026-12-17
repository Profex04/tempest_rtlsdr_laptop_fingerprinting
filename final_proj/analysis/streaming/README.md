# Keyboard-center streaming pilot

**17 December 2026 · 2 mm above the keyboard center, horizontal**  
[Earlier single-tuning study](../Stream_Study.md) · [CNN baseline](../cnn/README.md) · [8 kHz controls](../Video_Comb_Study.md)

## Findings

**The receiver kept up. Workload identification failed the pilot criteria.** The [fresh test](20261217-112113_scores.json) yielded 9/28 correct, 40.6% balanced accuracy (p = 0.0547) and just 5/24 active hits (p = 0.932). The live classifier recognized 4/4 idle, 0/8 compute, 1/8 memory and 4/8 mixed. At two workers it identified 3/12 active trials, at four workers 2/12. None of the alternatives exceeded 8/24 active hits, the expectation for guessing among the three active types.

![Model comparison and primary confusion matrix](20261217-112113.png)

The frozen right-side kernel models predicted memory throughout both center runs. The right-side CNN scored 43.8% balanced accuracy in the first center run and 31.3% in the fresh test. It predicted memory on all 24 active test trials. Refitting just the CNN output layer reduced balanced accuracy to 28.1%. Masking the grid did not recover reliable workload separation.

The local median-level control predicted idle on all four idle trials and mixed on all 24 active trials. Collapsing its output to idle/active after observing the result gives 28/28. The gap between the highest idle and lowest active level was only 0.037 dB. These ranges overlapped in the first run. Treat this as a same-session observation with fixed gain and geometry. The passive monitor supports this exploratory view with `python scripts/keyboard_stream.py --activity`.

**Why try another tuning first?** For each trial subtract the median from the eight-second mean spectrum, compute class-mean differences within each run and correlate the resulting spectra across runs. The [descriptive correlations](20261217-112113_contrasts.json) were 0.281 for idle versus active, 0.011 for compute versus memory and 0.044 for mixed versus the other active types. On grid bins alone, the first two were 0.485 and −0.020. The grid may carry activity information. These observations neither identify its source nor rule out patterns in the time axis.

**Timing and setup.** Both valid runs had two external displays, AC power, zero rail hits and zero processing overruns. In the prospective run the median, 95th percentile and maximum processing times per hop were 12.1, 34.4 and 43.6 ms against a 256 ms budget. The longest gap between reads was 286.2 ms. The first prediction needs 32 hops (8.192 s) after receiver settling. Accuracy during transitions remains unmeasured. Offline replay reproduced all scored live decisions.

### Recommended next experiment

1. Keep the 2 mm center fixture and cable routing fixed. Repeat the original four candidate tunings in randomized, counterbalanced order per workload. Retain 500 Hz bins and 8 ms rows. Compare each tuning separately so any winner can be streamed by one receiver. Use equal numbers of compute, memory and mixed trials at each worker count.
2. Screen for reproducible active-class differences across separate blocks, including grid-only and grid-excluded controls. Freeze one tuning and classifier, then repeat on another day with the antenna reseated. Use active recall and the worker-matched randomization check as primary evidence. A comparison to the right placement would need interleaved measurements under the same conditions.
3. Keep the existing 9,924-parameter CNN as a baseline. Earlier validation loss flattened while training loss fell. With just 28 new calibration trials, a larger network would be hard to evaluate. If the signal repeats, try a shared narrow-frequency convolutional encoder feeding a causal dilated temporal network with separate spectral and time-varying inputs. Compare to a retrained time-shuffled control and a static matched ridge model on whole held-out sessions before increasing channel count. No larger CNN was trained in this pilot.

## Experiment design

Use the RTL-SDR continuously at 69,499,997 Hz, 2.048 MS/s, fixed 20.7 dB gain. A 4,096-point Hann FFT and four linear-power averages yield 500 Hz bins and 8 ms rows. Retain columns 496–2031 and 2064–3599 for inference (1.536 MHz total). The new validation recordings stay under `captures/center-validation/<run>/`, separate from the original four-tuning database. Each trial saves the last 1,000 × 4,096 dB values as float32, with the live trace, timing, workload, worker readings, seed, and placement in `validation.json`. No raw IQ is saved.

Each run comprises four randomized blocks. Each block contains idle once, then compute, memory and mixed once each at two and at four total workers, all in shuffled order. The receiver and the rolling window continue across trial boundaries. Each condition spans 44 updates of 256 ms. Score only the last decision of each trial, after about 3.26 s of settling plus 8 s of data. The 1,232 updates per run overlap heavily. They supply 28 scored trials.

### Before the center measurements

[Screening results](screen.json) on the right-hand archive compare 2, 4 and 8 seconds, three frequency masks and linear or Gaussian-kernel ridge classifiers. Each of 192 groups supplies relative mean power, peak contrast, temporal spread and correlations at 8 and 64 ms. For the paired folds, hold out two adjacent sets per height together. For the height folds, train on one height and predict the other in both directions. Standardization uses training data per fold. Rank by the mean of balanced accuracy and active recall under both splits. All scores from this sweep are exploratory.

[The selected model](choice.json) uses four seconds and a Gaussian kernel. It looks at four of every 16 FFT bins, offsets 6–9 around the previously observed 8 kHz grid. The matched control models keep all bins or the complementary twelve. These masks are fixed in receiver coordinates. They cannot establish the origin of a signal or perfectly separate an emitter from its background.

### Center calibration and prospective test

Run [110609](20261217-110609_scores.json), seed 457913, tests the frozen archive models. Use this run for local calibration after scoring. The right and center recordings also differ in date, receiver state and acquisition protocol. A change in performance cannot be attributed to placement alone.

For the prospective test, freeze [these weights and specifications](20261217-110609/calibration.json) from the first run. The primary prediction is `local_comb`. Take the temporal mean of each selected 500 Hz bin over eight seconds, then calculate the within-patch standard deviation of those means in each of 48 adjacent 32 kHz regions. Each patch spans four comb periods and uses 16 bins. This cancels a common additive dB offset. It remains sensitive to frequency-dependent coupling and drift. Use standardized class-balanced ridge regression with 48 inputs and four scores (192 coefficients). This model discards temporal ordering. Compare matched full-band and grid-excluded variants, a grid-excluded dynamic model with 960 inputs, and a one-number median power control. CNN decisions come from offline replay of the frozen single-tuning ensemble.

Exploratory feature searches on the calibration run included multiple patch widths, window durations and spectral summaries. The chosen model reached 62.5% balanced accuracy and 58.3% active recall when holding out each calibration block in turn. These figures include selection bias.

Apply the [earlier fixed-height pilot criteria](../Stream_Study_Protocol.md) to the primary model only. Require at least 40% balanced accuracy, a gain over local median level, at least 45% active recall, at least one hit per class, and both one-sided randomization p-values ≤ 0.05. Shuffle within blocks for balanced accuracy and within block and worker count for active recall (19,999 draws). Count an idle prediction on active data as an error. A pass supports a larger pilot. It cannot establish generalization across days, movement, or unstructured tasks.

**Secondary architecture comparison, specified before reading the second run's predictions.** Retain the three pretrained waterfall CNN encoders and concatenate their three 128-dimensional outputs before the classification layers. Fit a single standardized class-balanced ridge readout on the 28 calibration trials only. This isolates whether the existing time–frequency representation supports a new placement with minimal retraining. Run both CNN variants offline on exactly the same settled windows. The receiver's live timings exclude both CNNs.

**Acquisition quality.** The first test attempt (111521, seed 731928) reported lost samples at shutdown. The exact time and extent of loss are unknown. It was excluded before inspecting scores. The invalid run's progress log remains for diagnostics and the arrays went to Trash. The replacement (112113, seed 698332) kept the same calibration, primary classifier and evaluation criteria. Only the primary classifier ran online. The controls used saved waterfalls. The revised reader drains the receiver pipe at shutdown and retains the receiver log. These changes also affect the work performed on the measured laptop. The scores cannot isolate the effect of any one change.

## Reproduction

Run in the project root. The archive sweep writes to this directory. Existing local recordings allow recalibration, replay and plotting without touching the SDR.

```sh
conda activate radioconda
python scripts/stream_features.py
python scripts/calibrate_center.py 20261217-110609
/usr/bin/python3 scripts/replay_center.py 20261217-110609
/usr/bin/python3 scripts/replay_center.py 20261217-112113
python scripts/center_contrasts.py 20261217-110609 20261217-112113
python scripts/test_stream_features.py
MPLBACKEND=Agg python scripts/plot_center.py 20261217-112113
```

The system Python on this Mac has PyTorch. The radioconda environment provides receiver utilities, NumPy and Matplotlib. Replay verifies each live model's final predictions against the saved inputs before writing the combined results. For a new independent test on the same fixture use a fresh seed. This command runs the SDR and synthetic workloads for about 5 min 20 s and writes approximately 459 MB.

```sh
python scripts/keyboard_stream.py --validate --position keyboard-center \
  --height-mm 2 --orientation horizontal --seed 981371 --calibration 20261217-110609
```

Omit `--calibration` to make a new reference run with the archive models only. Use `python scripts/calibrate_center.py RUN_ID` to fit on a completed reference run. Use a separate later run for evaluation. The receiver must finish without a reported error and produce a complete `validation.json`. Check `timing_ok` before using a recording. Keep each full run together when comparing models.
