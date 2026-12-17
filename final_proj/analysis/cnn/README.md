# MacBook workload CNN baseline

**17 December 2026 · Archived recordings only**

The trained single-tuning CNN is ready for a prospective lab test. Its cross-height balanced accuracy was **42.2%**. The four-tuning CNN reached **45.3%**. A ridge classifier on four-tuning spectral and temporal statistics reached **56.3%**. Keep that linear model as the offline reference. The CNN results do not yet justify using the predictions to identify unknown workloads.

[Morning lab checklist](../Morning_Lab_Checklist.md) · [Trial scores](trial_scores.csv) · [Set-level diagnostics](diagnostics.json) · [Model code](../../scripts/waterfall_cnn.py)

![Development loss and cross-height prediction counts](training.png)

## What was evaluated

There are 112 labeled trials in 16 sets from 16 December. Each trial consists of four sequential recordings. The four-tuning model uses all 448 files. The single-tuning model uses the 112 recordings at 69.499997 MHz. No CPU readings, worker counts, set IDs or position indicators enter the CNN. Worker counts balance the batches and support analysis.

| Input and model | Development BA at 2 mm | Transfer BA at 10 mm | Mean active recall at 10 mm |
| --- | ---: | ---: | ---: |
| Four tunings, median level only | 53.1% | 45.3% | 27.1% |
| Four tunings, mean spectrum | 62.5% | 37.5% | 20.8% |
| Four tunings, spectral and temporal statistics | 71.9% | **56.3%** | 45.8% |
| Four tunings, CNN | 57.8% | 45.3% | 39.6% |
| Single tuning, median level only | 29.7% | 31.3% | 29.2% |
| Single tuning, mean spectrum | 73.4% | 34.4% | 41.7% |
| Single tuning, spectral and temporal statistics | 70.3% | 35.9% | 43.8% |
| Single tuning, CNN | 59.4% | **42.2%** | 47.9% |
| Single tuning, shuffled-time CNN | 67.2% | 39.1% | 47.9% |

Balanced accuracy (BA) averages recall over idle, compute, memory and mixed, with a 25% random reference. Active recall averages the last three recalls, counting an idle prediction as an error. Every set contains one idle trial and two of each active label. Each number in a column uses the same 56 trials. The [linear controls](controls.json) use ridge regression on medians, per-bin time means, or means plus standard deviations and lag-one correlations. They use the same crops and splits as the corresponding CNN. Choose the ridge penalty among 0.1, 1 and 10 on 2 mm development BA.

### How strong is the evidence?

- **One tuning versus four.** The single-tuning model got 25/56 correct and the four-tuning model got 24/56. The four-tuning model recognized 5/8 idle trials versus 2/8, which accounts for its higher BA. The paired 95% bootstrap interval for four minus single spans −10.9 to +17.2 percentage points.
- **Temporal order.** The shuffled control used the same random row permutation across all channels and crops in each trial, with a different permutation per trial. It was trained from scratch and evaluated on shuffled data. It beat the ordered CNN on all four development folds. On transfer, ordered minus shuffled was +3.1 points with a paired interval of −4.7 to +9.4. Both got 23/48 active trials right. One extra correct idle prediction accounts for the difference. This experiment provides little evidence of an advantage from ordered time.
- **Confusions.** The single-tuning CNN recognized 5/16 compute, 9/16 memory and 9/16 mixed trials. It called seven memory trials mixed and seven mixed trials memory. The four-tuning model called 11/16 mixed trials memory. The single-tuning 10 mm log loss was 2.65, worse than the uniform predictor's 1.39. Treat the softmax values as uncalibrated scores.
- **Uncertainty.** Resample the same eight complete transfer sets across models 20,000 times. Percentile intervals for BA are 29.7–60.9% for four tunings and 26.6–56.3% for one tuning. These intervals describe variability across these sets only. All 10 mm sets followed all 2 mm sets. Time and height are confounded. The earlier [signal study](../Stream_Study.md) already examined 10 mm data and informed the single-tuning crops. This is a retrospective transfer check. Generalization to another day, new workloads and continuous reception remains unmeasured.

## Architecture and training

The [planned model](../Waterfall_Model_Plan.md) has 9,924 trainable parameters per seed. The input is `[batch, 4 views, 2 channels, 1000 rows, 256 bins]`. Decode relative dB before normalization. The two channels subtract the file median and per-frequency temporal median, respectively. Exclude the central nine tuner bins from median and scale estimation and zero them in the input. Divide each channel and view by its training-only standard deviation. Each view spans 128 kHz for eight seconds at 500 Hz and 8 ms spacing.

| Variant | Input columns, zero-based with end excluded |
| --- | --- |
| Four | `2360:2616`, `1920:2176`, `1920:2176`, `2420:2676` at 69.499997, 154.6, 177.4 and 221.677 MHz, respectively |
| Single | `816:1072`, `1072:1328`, `1584:1840`, `2352:2608` at 69.499997 MHz. These span the 68.94, 69.00, 69.39 and 69.72 MHz regions. |

Each view uses the same frequency and time convolutions, asymmetric pooling and six dilated temporal residual blocks. Each produces 32 numbers. The final linear layer combines four summaries. The four-tuning variant has sequential inputs. Only the single-tuning variant can use a single continuously updated buffer on the current receiver.

1. Split the eight 2 mm sets chronologically into four adjacent validation pairs. Train on six sets (42 trials) per fold, score the other two (14 trials), and repeat for seeds 11, 29 and 47. Use AdamW, decay 0.01 on weight matrices, global gradient clipping at 1, and weighted cross-entropy with weights 2/1/1/1. Each batch contains one example of each of the seven worker configurations. Warm up for five epochs to 0.001, then use cosine decay to 0.00001 by epoch 60.
2. Pick the epoch minimizing mean class-balanced validation log loss across folds and seeds. These development scores include epoch selection. Training loss continued falling after validation loss largely flattened. The selected epochs were 55 for four tunings, 43 for single and 34 for shuffled.
3. Refit each seed from scratch on eight 2 mm sets for that duration, retaining the same learning-rate trajectory. Score the eight 10 mm sets with the mean of three softmax vectors. The files named `transfer_*.pt` contain these weights. No 10 mm trials were used to estimate their normalization or gradients.
4. For future recordings only, fit the ordered CNNs on all 112 trials using the selected epochs. Keep these `all_*.pt` models separate from the transfer weights. The later [keyboard-center study](../streaming/README.md) evaluates the single-tuning ensemble on new data.

## Local performance and verification

The three evaluation experiments took about 40 minutes on the M2 Max, before fitting the six full-data checkpoints. CPU replay of all 504 model-by-trial transfer predictions agreed with the GPU to within 0.0000013 absolute probability. The verifier also checks set disjointness and the selected validation epoch.

With four CPU threads, the single-tuning three-seed ensemble took a median 134 ms and a 95th percentile 139 ms to preprocess an already decoded eight-second waterfall and predict. This was a small replay benchmark of 21 warm calls across three files during GPU training. These timings fit the earlier 256 ms hop in isolation. They exclude reception and FFT computation. Running inference on the measured MacBook may itself change the RF signature, so repeat the simultaneous acquisition and scoring check before interpreting live results.

## Run or reproduce

The PyTorch environment used here is `/usr/bin/python3` with user-installed PyTorch 2.8.0 and NumPy 1.24.1. The training backend was Metal on an Apple M2 Max. The plotting step uses radioconda. Run from the project root. No SDR is needed.

To replay a transfer trial and see the four softmax scores, run

```sh
/usr/bin/python3 scripts/predict_waterfall_cnn.py 20261216-221935-4cc9f2b5 1 --kind single --split transfer
```

Use `--kind four` for the sequential model. The default `--split all` loads the full-data ensemble. The CLI flags any set included in fitting. For a future single-tuning window, `Classifier("single", "all").probabilities({69499997: power_db})` in [the inference module](../../scripts/predict_waterfall_cnn.py) accepts a decoded float32 array of shape (1000, 4096). Output order is idle, compute, memory, mixed. This module reads arrays and does not start the radio.

The following commands regenerate the cached tensors, weights and reports, replacing the outputs here. The cache defaults to `/private/tmp/macbook-cnn-20261217`. Only reuse completed folds with `--resume` when data, code and settings are unchanged.

```sh
/usr/bin/python3 scripts/cnn_data.py
/usr/bin/python3 scripts/cnn_controls.py
/usr/bin/python3 scripts/train_waterfall_cnn.py --device mps
/usr/bin/python3 scripts/train_waterfall_cnn.py --device mps --refit --variants single four
/usr/bin/python3 scripts/verify_waterfall_cnn.py
~/anaconda3/envs/radioconda/bin/python scripts/summarize_waterfall_cnn.py
```

Each variant directory holds fold predictions, selected-epoch scores, model weights and [four-tuning](four/results.json), [single-tuning](single/results.json) or [shuffled](shuffled/results.json) metrics. The [trial manifest](trials.json) specifies the exact split order. Metrics are aggregated across trials, never across overlapping windows.
