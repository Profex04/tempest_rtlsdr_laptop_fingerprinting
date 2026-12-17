# Rediscovering a streaming frequency at keyboard center

**17 December 2026 · 2 mm horizontal · fixed 20.7 dB gain**

[Protocol](Protocol.md) · [Capture checks](qc.json) · [All discovery predictions](screen.json) · [Earlier center pilot](../streaming/README.md)

## Decision

Keep 69.5 MHz as the leading research candidate. The model **failed the prospective workload test**. Hold off on a large training collection or a larger network. The most useful next comparison would repeat this tuning and 154.6 MHz on a different day after reseating the antenna. Compare the fixed grid mask with the full spectrum on both, using identical continuous acquisition and processing loads. Reserve whole sessions for scoring.

### Independent continuous test

The [frozen model and level control](20261217-120741_results.json) both reached **43.75% four-class balanced accuracy**. The model identified 12 of 28 trials, including 10 of the 24 active trials. Its active recall was 41.7% versus 25% for the level control. Guessing among the three active classes would yield 8/24 in expectation. The active result was inconclusive under worker-matched label shuffles (p = 0.263). The four-class permutation p-value was 0.017. The model tied the level control on balanced accuracy and fell short of the required 45% active recall.

| Condition | Correct | Main errors |
| --- | ---: | --- |
| Idle | 2/4 | 2 compute |
| Compute | 4/8 | 4 memory |
| Memory | 5/8 | 2 compute, 1 mixed |
| Mixed | 1/8 | 3 compute, 4 memory |

At two workers 6/12 active trials were correct, at four workers 4/12. The test order used seed 872631. The receiver logged no errors or clipping, and all 28 live decisions agreed with offline replay. Median, 95th percentile and maximum processing times were 19.5, 46.2 and 56.4 ms per 256 ms hop, with zero overruns. The longest gap between reads was 263 ms. Only the final settled window of each trial was scored. This measures sustained throughput and leaves transition latency open.

![Prospective spectrum comparison and confusion matrix](20261217-120741_test.png)

The 68.852–68.980 MHz patch was selected within the winning tuning before the live test. The correlation of the compute-minus-memory class-mean difference was 0.335 between discovery halves and 0.397 from discovery to the fresh stream, versus 0.202 across the full usable strips in the latter comparison. The patch includes dips around 68.920, 68.928 and 68.936 MHz. This is a lead for a close-up input and gives no standalone accuracy estimate. The 8 kHz structure may carry workload-dependent variation or nuisance pickup. The experiment cannot identify its physical source.

As a [retrospective check](retrospective.json), the same weights got 7/24 and 2/24 active hits on the two earlier center recordings. Both had been inspected during prior work, and the processing load on the measured laptop differed. They are useful evidence of sensitivity to recording conditions. Only the fresh test above was prospective. No new model was fitted on the test or promoted to the default monitor.

## What the four-tuning screen found

Each entry counts correct predictions on 24 active trials, holding out each seven-trial block once. The classifier can predict idle as well. An idle prediction during compute, memory or mixed counts as an error. The rightmost column measures stability of the full compute-minus-memory mean spectrum, comparing the first two blocks with the last two.

| Tuning (MHz) | All bins | Grid excluded | Grid only | Split correlation |
| ---: | ---: | ---: | ---: | ---: |
| 69.499997 | 13 | 11 | **15** | 0.139 |
| 154.600 | 9 | 11 | 12 | 0.031 |
| 177.400 | 9 | 6 | 6 | 0.399 |
| 221.677 | 10 | 8 | 6 | −0.016 |

![Active recall and reproducibility of local mean spectral contrasts](screen.png)

The best candidate used four 500 Hz bins per 8 kHz period near the spectral grid at the 69.5 MHz tuning. Its four-class balanced accuracy was 59.4%. It recognized 6/12 active trials at two workers and 9/12 at four. The score of 15/24 after searching 12 candidates had a search-wide permutation p-value of 0.0594. Under shuffled labels the median best candidate got 12/24. Discovery performance is optimistic.

The 177.4 MHz tuning showed the strongest repeatability of the compute-minus-memory mean difference across the entire usable bandwidth. It only produced 9/24 active hits even with all bins. Correlating two class averages can highlight a shared pattern dominated by a few bins. A usable workload predictor must also handle individual trials and mixed workloads. The highest local discovery correlation was 0.691 in the 154.608–154.736 MHz patch. These are descriptive comparisons across 48 patches.

### Recorded inputs

The four blocks ran from 11:42 to 12:07 JST. The recorder visited all four tunings sequentially during each workload and balanced visit position within each workload and worker count. Actual visit order matched the plan. All 112 recordings passed receiver, array and telemetry checks. No samples reached the ADC rails. The Mac reported AC power, two external screens and normal thermal status throughout. Each tuning receives 28 trials. The four tunings share those trials.

The [quality report](qc.json) includes post-recording hardware snapshots. Mean DRAM read bandwidth in GB/s is shown below. These measurements check the workload generators and never enter the model.

| Workers | Compute | Mixed | Memory |
| ---: | ---: | ---: | ---: |
| 2 | 2.8 | 51.7 | 95.6 |
| 4 | 1.7 | 94.9 | 105.3 |

At four workers, the combined workload approached the memory-only throughput. A predictor that measures bulk memory traffic alone may have trouble distinguishing those cases.

### Data and reuse

The [frozen ridge model](selected.npz) has 1,536 inputs and 6,144 fitted coefficients. It uses 768 native mean spectral bins relative to the median and four temporal or spectral statistics from each of 192 local groups. The statistics summarize peak contrast, envelope variation and lag correlations. It updates over the previous eight seconds at 256 ms intervals. The [feature implementation](../../scripts/rediscover_features.py) defines the absolute grid mask for each center frequency.

The separate discovery database is compatible with the waterfall viewer. Run from the project root in radioconda.

```sh
python scripts/browse_waterfalls.py --dataset captures/rediscovery/512307
python scripts/keyboard_stream.py --model analysis/rediscovery/selected.npz --seconds 60
```

The monitor command starts only the receiver and displays experimental predictions. To review the original schedule, check the discovery index or run the offline tests, use the following commands.

```sh
python scripts/rediscover_capture.py
python scripts/rediscover_qc.py
python scripts/test_rediscover.py
python scripts/test_stream_features.py
python scripts/rediscover.py replay 20261217-120741
python scripts/rediscover_history.py
MPLBACKEND=Agg python scripts/plot_rediscovery_test.py 20261217-120741
```

Run `python scripts/rediscover.py screen` to rebuild the search, model weights and control from the four complete sets. This overwrites the saved screen in this checkout. The replay script verifies the model and control digests against the prospective run. Rebuild the figure with `MPLBACKEND=Agg python scripts/plot_rediscovery.py`.

Only `python scripts/rediscover_capture.py --capture` starts or resumes the four-block survey. The default seed reuses the same dataset and skips completed blocks. Changing the seed creates a new survey folder. The screen and replay scripts target the original seed 512307. To acquire another independent streaming test with the frozen model, use `python scripts/rediscover.py validate --seed 762345` with a fresh seed. This starts controlled workloads, saves the receiver log and the last settled waterfall per trial under `captures/rediscovery/512307/prospective/`, and plays a completion chime. Keep entire runs together in any future training split.
