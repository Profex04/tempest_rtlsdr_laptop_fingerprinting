# Predicting MacBook workloads from RF waterfalls

**Experiment draft · 16 December 2026**  
**Question** — Do ordered changes in narrow spectral lines distinguish `idle`, `compute`, `memory` and `mixed` across antenna heights, beyond what power level and a static spectrum can explain?

Start with inexpensive linear baselines and a shared convolutional encoder with about 10,000 parameters. Give the model all eight seconds of each close-up at native resolution. Combine bands only after summarizing each recording separately. The resolution measurements below are real. Model performance remains unmeasured.

## Why keep the native grid?

Prior [EM profiling research](https://faculty.cc.gatech.edu/~milos/Papers/2016_MICRO_SpecProf.pdf) relates periodic program activity to spectral peaks. [RFROI-CNN](https://www.mdpi.com/1424-8220/23/14/6480) describes how time and frequency resolution affect radio spectrogram features. These findings motivate testing narrow lines and their evolution. Neither study establishes that any particular line here comes from the MacBook workload.

![Two frequency close-ups illustrating peak attenuation after 16-bin averaging](Waterfall_Resolution.png)

*Two close-ups from the first 2 mm trial at the 221.677 MHz tuning. The vertical scales differ. The right panel covers an earlier survey lead. The left panel illustrates how a stronger line elsewhere can also disappear into a block mean.*

For each of the 224 development waterfalls, average the decoded dB values over time. Find the strongest bin in columns 448–3647, excluding bins within 32 bins of tuner center. Compare its value with the mean of the aligned 16-bin block containing it. This simulates reducing 4,096 columns to 256 by box averaging in dB. [Reproduce the measurement and figure](../scripts/check_waterfall_resolution.py) with `python scripts/check_waterfall_resolution.py` using NumPy and Matplotlib.

| Tuning (MHz) | 69.499997 | 154.600 | 177.400 | 221.677 | Pooled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Median peak reduction (dB) | 2.36 | 1.52 | 0.86 | 3.58 | **1.79** |

Selecting maxima favors peaks that averaging will attenuate. This label-free diagnostic measures potential loss of detail. Only a matched prediction experiment can establish whether the detail matters.

## Define the split first

The [dataset](../captures/waterfall-dataset/README.md) has 16 sets, **112 labeled trials** and 448 files. Each set contains all seven workload and worker-count conditions. A trial comprises four sequential recordings with one label. Keep every file, augmentation and derivative of the same set together.

| Stage | Sets | Trials | Use |
| --- | ---: | ---: | --- |
| Development at 2 mm | 8 | 56 | Sort sets by start time. Hold out adjacent pairs in turn for four folds, each with 42 training and 14 validation trials. |
| Transfer at 10 mm | 8 | 56 | Freeze the pipeline, refit on all 2 mm trials, then evaluate once. |

All 2 mm recordings preceded all 10 mm recordings on one day. The transfer result combines height, elapsed time and any change in the RF environment. It cannot isolate antenna height or estimate next-day performance. Use development scores for selection only, following the distinction between [model selection and performance estimation](https://jmlr.org/papers/v11/cawley10a.html).

Use `(set_id, trial_number)` as the trial key. Check for all four distinct tunings and order them by ascending `center_hz`. Exclude timestamps, tune order, placement, worker counts and telemetry from predictor inputs. Keep these fields for audits.

## Inputs and normalization

Decode each archive with [load_power_db](../scripts/waterfall_dataset.py). Use the numeric relative dB values, independent of the viewer's color limits. Each file has 1,000 rows at 8 ms and 4,096 columns at 500 Hz. Start with these fixed 256-bin windows from the [earlier survey](Labeled_Survey_Report.md) and [capture plan](Waterfall_Dataset_Plan.md).

| Tuner center (MHz) | Crop center (MHz) | Python column slice | Reason |
| ---: | ---: | --- | --- |
| 69.499997 | 69.719997 | `2360:2616` | Historical reference near 69.720 |
| 154.600 | 154.600 | `1920:2176` | Exploratory region |
| 177.400 | 177.400 | `1920:2176` | Exploratory region |
| 221.677 | 221.927 | `2420:2676` | Earlier compute–memory contrast |

Each crop spans 128 kHz. These are starting hypotheses. The strongest peak can be background interference. Never recenter a recording on its largest peak by default.

1. Exclude original columns 2044–2052 around tuner DC from statistics. Let `m` be the median over time and the usable central 3,200 columns of that file. Let `b[f]` be each column's temporal median.
2. Make two channels from the crop. **Spectral shape** is `P[t,f] − m`. **Temporal variation** is `P[t,f] − b[f]`. The first retains persistent lines and broadband fluctuations. The second suppresses stationary lines and highlights changes. Set masked cells to zero in both channels.
3. Divide each channel by its training-fold standard deviation per tuning, floored at 0.1 dB. Save and reuse these eight scalars. File-local medians use the full available recording, so this is an offline model. A uniform dB offset cancels, while frequency-dependent coupling can remain.

Training input is **[B, 4 bands, 2 channels, 1000 times, 256 bins]**. Flatten only the batch and band axes for the shared encoder. Never convolve across band boundaries. Sequential tuning means that the same time index describes different physical moments across bands.

## Shared waterfall encoder

The axis-specific filters draw on [TF-SepNet](https://arxiv.org/abs/2309.08200), an audio spectrogram study. Dilated convolutions follow the general [temporal convolutional network approach](https://arxiv.org/abs/1803.01271). The dimensions below are proposed for these RF recordings. Keep frequency linear in Hz and time linear in seconds.

| Stage | Operation | Output per band |
| --- | --- | --- |
| Input | Two channels, full eight seconds | 2 × 1000 × 256 |
| Local features | 1 × 5 frequency convolution to 8 channels, then 7 × 1 time convolution to 8 | 8 × 1000 × 256 |
| Pool 1 | Average 4 rows, then max over 2 adjacent frequency positions | 8 × 250 × 128 |
| Wider features | 1 × 5 to 16 channels, then 5 × 1 to 16 | 16 × 250 × 128 |
| Pool 2 | Average 2 rows, then max over 4 frequency positions | 16 × 125 × 32 |
| Frequency summary | Split into four contiguous zones of 8 positions each. Concatenate mean and max within each zone per channel and time. | 128 × 125 |
| Projection | Pointwise 1D convolution to 16 channels | 16 × 125 |
| Temporal context | Six residual 1D convolutions, kernel 3, dilations 1, 2, 4, 8, 16, 32 | 16 × 125 |
| Band summary | Mean and population standard deviation over time | 32 |
| Trial prediction | Concatenate four summaries in frequency order, dropout 0.2, linear 128 → 4 | 4 logits per trial |

Use stride one and symmetric same padding for convolutions. Each 2D convolution has no bias and uses [GroupNorm](https://arxiv.org/abs/1803.08494) with four groups, then SiLU. The projection has bias. Each temporal block adds `Dropout(0.1, SiLU(Conv1d(LayerNorm(x))))` to its input, normalizing across 16 channels per step, with no convolution bias. This gives **9,924 trainable parameters** including normalization and head.

The first filters cover five bins (2.5 kHz of bandwidth) and seven rows (56 ms) before any pooling. The temporal stack receives one step every 64 ms, with a theoretical span of 127 steps across a 125-step sequence. This allows multi-second context. Zone-wise maximums retain localized responses while means capture broader changes. Late fusion keeps band identity. A prediction requires four complete recordings, at least 32 seconds of retained signal plus retuning and overhead. Evaluate a single-band model separately if eight-second decisions matter.

## Training recipe

These settings are starting values. Keep the search small with only six training sets per fold.

| Component | Initial choice |
| --- | --- |
| Loss | One weighted cross-entropy per trial, in label order `idle, compute, memory, mixed`. Weights `[2, 1, 1, 1]` compensate for the 1:2:2:2 trial ratio. |
| Batch | Shuffle each of the seven workload configurations separately. Draw one from each queue for seven trials per update, six updates per development epoch. For limited memory, accumulate one trial at a time with loss `weight × CE / 8` before a single optimizer step. |
| Primary optimizer | [AdamW](https://arxiv.org/abs/1711.05101), peak LR 0.001, betas (0.9, 0.999), epsilon 1e−8, decoupled weight decay 0.01 on convolution and linear weights only. Clip global gradient norm at 1 after accumulation. |
| Schedule | Five epochs of linear warmup from 0.0001, then cosine decay to 0.00001 by epoch 60. Save each epoch. Use the epoch minimizing mean class-balanced validation log loss across folds and seeds. Refit to that epoch with the same schedule. |
| Repeats | Fixed seeds 11, 29 and 47. Report seed variability and average the three softmax vectors for one prediction per trial. |
| Optimizer check | If the CNN is competitive, compare SGD with Nesterov momentum 0.9, peak LR 0.01, weight decay 0.0001, and the same relative schedule and splits. Keep AdamW unless development results consistently favor SGD. |

Start with fixed crops. Test training-only frequency jitter by moving each crop by a uniform integer from −4 to +4 bins (±2 kHz), consistent for the entire waterfall and both channels. Read extra bins from the original recording without wraparound. Treat this as a small-shift sensitivity check until day-to-day drift is measured. Avoid flips, rotations, RGB conversion, arbitrary image resizing and independent per-row shifts. A constant gain augmentation would cancel under median subtraction.

## What would justify the CNN?

Use identical folds and one prediction per trial for every comparison. Evaluate these in order.

1. **Gain alone.** Use the four file medians as inputs to multinomial logistic regression. This measures how much workload information survives in overall power.
2. **Static spectrum.** Use the time-mean, median-referenced spectrum at all 256 native bins per crop. Add a full central-band linear baseline to detect a poor crop choice. Fit feature scaling and L2-regularized logistic regression on training trials only, using L-BFGS, the same class weights and inverse regularization `C ∈ {0.01, 0.1, 1}`.
3. **Simple temporal features.** Add per-bin standard deviation and lag-one autocorrelation to the cropped linear baseline. Set zero-variance correlations to zero. This tests whether inexpensive temporal statistics suffice.
4. **Ordered versus shuffled CNN.** Train a separate copy with rows randomly permuted within each recording, applying one permutation across all columns and channels. Shuffle at both training and evaluation using reproducible draws. This preserves every instantaneous spectrum and its distribution while removing order. A test-only shuffle can also measure sensitivity but creates a distribution shift.
5. **Native versus coarse CNN.** Average 16 adjacent bins within each crop and repeat the means to restore its shape. Retrain with the same architecture. Separately compare shape-only and temporal-only inputs and omit one band at a time. Change one factor per run.

If the full-band baseline wins, revisit crop coverage before adding model capacity. As a secondary experiment, scan 256-bin windows every 128 bins over the usable spectrum **inside each training fold**. Rank candidates by leave-one-training-set-out balanced accuracy of the static and temporal linear baselines. Lock one window per band before outer validation. Record selection stability. This extra search is exploratory given the small sample.

**Decision rule.** Keep the simpler model unless the ordered CNN beats both the best linear baseline and the shuffled CNN in pooled development balanced accuracy and at least three of four validation folds. Freeze the selected model and comparison baselines before opening the 10 mm evaluation. A gain over shuffled data supports temporal order only if it persists on held-out recordings. A tie favors the simpler explanation.

Report balanced accuracy (25% chance reference), macro F1, confusion matrix and per-class recall. Include compute versus memory results separately at two and four workers, counting predictions of other labels as errors. Also compare the three active classes at matched worker counts. Report paired per-set differences and uncertainty by resampling entire test sets together across models. Eight sets at one height give limited precision.

## Next collection

Repeat both heights on multiple days, alternate which height comes first, and revisit each height within a session. Keep at least two whole days untouched for the eventual final test. Log geometry, charger and USB routing. Add a receiver termination control or separate receiver host to investigate pickup paths. Performance on these scripted workloads alone cannot establish application recognition or the physical source of the signal.
