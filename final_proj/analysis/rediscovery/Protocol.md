# Keyboard-center frequency rediscovery · 17 December 2026

This plan precedes examination of workload scores. The target is a single tuning that can distinguish compute, memory and mixed loads, including at the same worker count. Idle remains a fourth output. The prior [center test](../streaming/README.md) found that level alone can look good on idle.

## Discovery

Use the reported keyboard-center position, horizontal at 2 mm. The four original center frequencies are 69,499,997, 154,600,000, 177,400,000 and 221,677,000 Hz. Seed 512307 sets four independently shuffled seven-trial blocks. Each block has one idle trial and compute, memory and evenly mixed loads with two and four workers. Hold the workload through all four tunings. For each condition a randomized Williams square visits each tuning in each ordinal position once and each ordered pair of adjacent tunings once. These measurements are sequential.

Use the existing eight-second recorder at 20.7 dB gain and 2.048 MS/s. Decode the per-bin 8-bit waterfall to dB. All analysis uses the same 1,000 rows at 8 ms and 500 Hz spacing, retaining columns 496–2031 and 2064–3599. Each 768 kHz strip contains six adjacent 128 kHz patches. No CPU, temperature, worker count, visit order or other telemetry enters a predictor.

For each tuning, fit three class-balanced four-output ridge classifiers. Use all usable bins, only the four bins nearest each nominal 8 kHz multiple minus 250 Hz, or the complement. Masks follow absolute RF frequency. These same masks are hypotheses at the higher tunings. The prior comb measurement was at 69.5 MHz. Features combine native time-mean spectral shape relative to its median with four statistics per 8 kHz group. These are mean peak-to-local-mean difference, standard deviation of group power, and correlations at 8 and 64 ms. Standardize inside each training fold and give the native spectrum and the group statistics equal total feature weight. Use a fixed ridge penalty. Compare to a separate one-number full-strip level control.

Hold out a whole block at a time. Choose among the 12 models by number of correct active trials out of 24. Break ties by the worse score at two or four workers, then four-class balanced accuracy, then fixed frequency and mask order. Report an exploratory search-wide permutation check using shared within-block, within-worker shuffles of active labels, refitting the linear predictions in every fold and maximizing over all 12 models. Idle stays fixed. Physical drift, thermal carryover and the counterbalanced acquisition schedule can limit exchangeability. Selection scores alone cannot justify collecting a training corpus.

As a separate descriptive localization check, compute the mean compute-minus-memory spectral contrast in blocks 1–2 and 3–4. Correlate them at native resolution within each 128 kHz patch. In the winning tuning, flag the patch with the largest correlation for another comparison against the independent stream. This does not influence model selection.

## Prospective check

Refit the selected model once on all 28 discovery trials. Freeze its frequency, weights and masks before starting a new, continuously tuned four-block run (seed 872631). Log the receiver, score only the last settled eight seconds of each 44-hop trial and retain full-resolution waterfalls for replay. Compare against the level control from discovery. Reject captures with reported sample loss, processing overruns or a read gap exceeding two hops. Use a fresh schedule for a replacement run.

Apply the [earlier pilot criteria](../Stream_Study_Protocol.md) to the frozen classifier. Require balanced accuracy ≥40%, higher than the level control, mean active recall ≥45%, at least one correct prediction per class, and both one-sided permutation p-values ≤0.05. Permute within blocks for balanced accuracy and within block and worker count for active recall. Treat idle guesses on active trials as errors. These gates screen for a follow-up study. A same-day, fixed-position result does not establish generalization across days or antenna movement.
