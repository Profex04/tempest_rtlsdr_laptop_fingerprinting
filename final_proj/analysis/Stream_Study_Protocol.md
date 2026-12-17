# Fixed-tuning streaming pilot · 17 December 2026

## Before fitting

Use only the 2 mm sets from 16 December to choose one tuning and one model. The 10 mm block is later on the same evening. Open it for one primary transfer test. A pass justifies a new 10 mm acquisition pilot. It does not certify deployability.

- At 2.048 million complex samples/s, 4,096 samples span 2 ms and FFT bin spacing is 500 Hz. Hann equivalent noise bandwidth is approximately 750 Hz (1.5 bins). Four power averages yield 125 rows/s with envelope Nyquist frequency 62.5 Hz. Retain every row. No phase or sub-row activity can be recovered from the archive.
- Use two 768 kHz strips separated by a 16 kHz guard at DC. Leave 248 kHz per outer edge. Keep all 3,072 native bins in the strips. Extract an additional 96 local power envelopes at 16 kHz per group. A common additive dB offset cancels when subtracting the median of the time-mean spectrum. Temporal statistics subtract each column mean separately.
- The measured typical within-bin dB standard deviation at 69.5 MHz is 2.32. Independent rows would give standard errors of 0.073 dB over 8 s or 0.147 dB over 2 s. Correlated rows, drift and background signals can increase these. Split-half matching in diagnostics/stream_profile.json shows the 69.5 MHz region has reproducible mean contrasts and lag structure. Test shorter windows separately.
- At full resolution the raw IQ rate is 4.096 MB/s. An 8 s float32 power ring is 16.384 MB. Each second needs 500 FFTs and a 256 ms prediction hop spans 32 complete rows. Measure processing time separately from decision latency.

## Selection and gate

Use leave-one-set-out development predictions. Fit standardized, class-balanced ridge classifiers on level, native means, coarse means, local dynamics, per-bin dynamics and combinations. Rank features inside each training fold, retaining all or 64. Select the best non-level candidate by four-class balanced accuracy, breaking ties by active-class recall and then smaller feature count. Score idle as a mistake on active trials. For the primary transfer test keep that candidate fixed. Require all of the following to start collecting more training sets.

1. At least 40% balanced accuracy on the 56 held-out trials and a gain over the development-selected level-only control.
2. At least 45% average recall on compute, memory and mixed, with every active class predicted correctly at least once.
3. One-sided randomization p ≤ 0.05 for balanced accuracy, shuffling labels within sets, and for active recall shuffling active labels within set and worker count.

Use fixed transfer predictions, 19,999 random permutations and the plus-one correction. Additional feature, band or duration comparisons are exploratory. If the gate passes, collect a separate fixed-tuning batch at 10 mm and use the frozen predictor on it before any refitting. Report failures. Workload changes and a real continuous stream require a separate check.

## Separate fixed-height experiment, after the failed transfer test

The original height-transfer gate failed. Do not use that model for collection. Test a different, deployment-specific hypothesis prospectively. On the archived 10 mm data the 69.499997 MHz mean plus local dynamics model reached exploratory 51.6% balanced accuracy and 56.2% active recall in leave-one-set-out checks. Fit it once to those eight 10 mm sets with ridge factor 0.1, keeping all 3,360 features. Do not adapt to live scores.

Score four new randomized seven-trial blocks at 10 mm, continuously tuned, predictions only. Count the last fully settled 8 s decision of each trial once. Log the whole prediction sequence but omit IQ and training arrays. Apply the same thresholds as before, now comparing against a level-only classifier at this tuning trained on the same 10 mm recordings. Also require nonzero idle recall. A pass qualifies only for collecting a separate fixed-height training pilot. Failure means no new training batch. This cannot rehabilitate the original height-transfer result.
