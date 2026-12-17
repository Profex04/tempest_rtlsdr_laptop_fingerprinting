# Labeled SDR sweep near the MacBook keyboard

16 December 2026

The automated sweep recorded all 56 labeled trials. The model trained on six selected bands scored **16 of 32 (50%)** on the reserved trials, equal to chance for the balanced classes. The survey produced a band to retest independently.

## Experiment

We used the RTL-SDR Blog V4 at 20.7 dB gain to scan 1–301 MHz while the MacBook ran either integer arithmetic or repeated memory copies. The antenna stayed very close to the keyboard. The distance and orientation were unmeasured, and the MacBook also hosted the receiver. The MacBook was on AC power when checked during the run.

Each block contained a compute/memory pair with two workers and another pair with four workers. The script randomized pair order and workload order, allowed the workloads to settle, and held each workload constant for its entire sweep. The receiver retuned through the band sequentially. A sweep therefore gives one spectrum for a sustained condition. Worker CPU readings were recorded as a load check.

Each sweep returned 54,912 bins spaced 5.46 kHz apart. Median sweep time was 10.73 seconds in discovery and 11.06 seconds in validation. Validation worker CPU snapshots were approximately 199% for both workloads with two workers and 399% with four workers.

The first six blocks selected bands. The next eight used a fresh random seed after a 45-second pause at the same antenna placement. The selection code compares memory and compute within each pair using the power in a candidate band relative to the power in nearby reference bins. It screens widths of approximately 5.46, 27.32 and 71.02 kHz, keeps candidates with the same effect sign at both worker counts in discovery, and selects six centers at least 250 kHz apart. The classifier is a ridge-regularized linear model with scaling fitted on the discovery recording.

## Reserved validation results

| Model input | 2 workers | 4 workers | Total |
| --- | ---: | ---: | ---: |
| Raw power in the nearest bin to 69.720 MHz | 8/16 | 6/16 | 14/32 |
| Median power level across the sweep | 9/16 | 8/16 | 17/32 |
| Local contrast at the highest-ranked discovery band | 4/16 | 8/16 | 12/32 |
| Local contrasts at all six selected bands | 8/16 | 8/16 | 16/32 |

The six-band model correctly classified 5 of 16 compute trials and 11 of 16 memory trials. The exact paired randomization test gave *p* = 1.00.

| Center (MHz) | Width (kHz) | Discovery contrast, 2 / 4 workers (dB) | Validation contrast, 2 / 4 workers (dB) |
| ---: | ---: | ---: | ---: |
| 136.585 | 5.46 | −0.90 / −1.12 | +1.00 / +0.13 |
| 221.927 | 5.46 | +1.21 / +1.37 | +0.53 / +0.40 |
| 121.343 | 5.46 | −0.88 / −0.79 | −0.32 / +0.03 |
| 241.895 | 71.02 | +0.59 / +0.49 | −0.15 / +0.02 |
| 102.139 | 27.32 | −0.37 / −0.53 | +0.04 / +0.24 |
| 246.244 | 5.46 | +0.95 / +0.92 | +0.14 / −0.13 |

The contrasts are the mean memory-minus-compute difference after referencing nearby bins. **221.927 MHz** was the only selected band that retained the same direction at both worker counts. Memory had the higher contrast in 12 of 16 validation pairs at that band. This is an exploratory result from the same day and geometry. Use it to choose a frequency for an independent retest.

The plots show the [full recorded spectrum](../figures/sdr-labeled-sweep-spectrum.png), [paired differences at the six selected bands](../figures/sdr-labeled-sweep-band-effects.png), and [model scores at the zero cutoff](../figures/sdr-labeled-sweep-decision-scores.png). They can be regenerated with [plot_labeled_survey.py](../scripts/plot_labeled_survey.py) using the same two capture files.

## Model and collection design

The [waterfall dataset plan](Waterfall_Dataset_Plan.md) gives the current four-class protocol and collection totals. The design below records the next steps considered at the end of this survey.

Retest 221.927 MHz and the 69.720 MHz reference on another day before scaling up. Use a regularized linear classifier on local spectral contrasts from the bands that repeat. For a continuous recorder, start with mean contrast in a one-second window and compare it with a longer window when response time allows. Log CPU utilization and keep workload classes represented at comparable intensities. A multi-class version can use regularized multinomial logistic regression once the data includes additional workload types.

1. Choose three reproducible antenna placements and record position, height and orientation. Repeat them on three days so day and placement vary independently. At each placement on each day, run six randomized blocks with both workloads at both worker counts. That gives 216 labeled intervals. Use a fresh random seed for each recording.
2. Use the wide sweep for discovery. For time-resolved training, record continuous spectra over the candidate windows and timestamp the workload transitions. Use one receiver when all useful bands fit within its usable window. If separated bands prove necessary for fast predictions, use simultaneous receivers or a receiver with sufficient instantaneous bandwidth.
3. Include two implementations of each workload type and hold one implementation out when testing generalization. Keep idle recordings as a reference and save power source, receiver gain, antenna geometry, trial timing, and worker activity as metadata. Repeat a short control with the SDR on a separate host and with the antenna input terminated to investigate the signal path.
4. Keep whole trials together when evaluating time windows. Fit bands, preprocessing and model settings on training sessions, then report balanced accuracy and per-class recall on an unseen day and an unseen placement. Compare the multi-band model with the strongest individual band and a simple power baseline.

Reproduce the analysis with [the survey analysis script](../scripts/analyze_labeled_survey.py) and the [discovery capture](../captures/legacy/labeled-survey-20261216-193133-discovery.npz) and [validation capture](../captures/legacy/labeled-survey-20261216-193133-validation.npz).
