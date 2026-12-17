# Can an SDR detect changes in a MacBook’s CPU load?

**Last updated · 16 December 2026**

## Goal

Use an RTL-SDR Blog V4 to measure electromagnetic emissions near a computer and determine whether they change reproducibly with CPU load. The first milestone is to distinguish a controlled load from baseline. If that succeeds, the project will test whether RF measurements can estimate load level and distinguish workload types. The MacBook is the first device under test. Its voltage regulator is one possible emission source.

## Work completed

We built the [GNU Radio Companion flowgraph](receiver/macbook_em_probe.grc) in the `radioconda` environment. It displays a live spectrum and waterfall. For the recorded experiments on 4 December, Python scripts controlled the receiver and workload. We placed the 10 cm antenna approximately 2 cm above the keyboard, fixed receiver gain at 20.7 dB, and compared baseline with four CPU workers. Each experiment used ten paired comparisons and varied which condition ran first. The MacBook also hosted the USB receiver, so the route by which a signal reaches the SDR remains an experimental question.

| Measurement | Observed result |
|---|---|
| Narrowband captures centered at 2, 5 and 10 MHz | Received power in the 2.096–2.104 MHz band rose in all ten load intervals relative to their paired baselines. The mean increase was 0.115 dB, about 2.7% in power. The adjacent bands showed little average change. |
| Wide sweep from 1 to 301 MHz | The first four pairs identified a candidate near 91.6 MHz. In the six held-out pairs, power rose three times and fell three times. The initial increase did not reproduce consistently. |

The narrowband and wide-sweep measurements are saved in `captures/legacy/rf-near-20261204-112051.npz` and `captures/legacy/survey-near-20261204-112529.npz`, respectively.

## Interpretation and next test

**The first candidate was 2.100 MHz.** We selected it after searching hundreds of bands. A paired randomization test accounting for that search gave *p* = 0.067. The ten increases justify an independent retest at this frequency. The present data leave both the coupling path and the emitting component unresolved.

On 14 December, [confirm_2100.py](scripts/confirm_2100.py) recorded four baseline/load pairs in each of four blocks, with the antenna near, far, far and near. The dongle and USB cable were intended to stay fixed. All 16 pairs are complete in `captures/legacy/confirm-2100-20261214-131355.npz`.

At 2.096–2.104 MHz, the mean load-minus-baseline differences were +0.006, +0.099, −0.090 and −0.008 dB in block order. The pooled near mean was −0.001 dB (5 of 8 pairs positive), and the pooled far mean was +0.004 dB (4 of 8 positive). The original +0.115 dB near effect did not reproduce, and the distance test did not establish antenna pickup.

Before collecting a full training dataset, run a targeted discovery pilot with two active workload types and idle as a reference. Use repeated, randomized runs at roughly comparable CPU utilization and reserve a fresh session to validate any selected frequencies and evaluate classification.

## Workload pilot · 14 December 2026

A randomized 1–301 MHz sweep with one worker per active workload screened six discovery blocks and eight held-out blocks. The best of five shortlisted bands classified 10 of 16 held-out compute and memory captures. The sweep is saved in `captures/legacy/workload-pilot-20261214-132743.npz`.

A follow-up tested narrowband captures around 8.212, 69.750 and 294.750 MHz with the antenna about 2 cm above the keyboard and gain fixed at 20.7 dB. Each of 14 randomized blocks included idle, two integer-arithmetic workers, two workers repeatedly copying between 128 MiB arrays, and an intermittent arithmetic worker with 50 ms active and 150 ms sleeping. Idle retained ordinary macOS background activity. The first six blocks selected the bin using leave-one-block-out accuracy and supplied the class centroids. The final eight blocks evaluated the frozen classifier in the same antenna setup.

The selected 8 kHz band was **69.716–69.724 MHz**, centered at 69.719997 MHz with the SDR tuned to 69.499997 MHz. A nearest-centroid rule correctly classified 16 of 16 held-out compute and memory captures. Including the intermittent workload, it correctly classified 23 of 24 active captures (compute 8/8, memory 8/8, intermittent 7/8). The four-class analysis selected a different bin and correctly classified 24 of 32 captures, including 3 of 8 idle captures. The targeted data are saved in `captures/legacy/workload-targeted-20261214-133727.npz`.

This band is viable for pilot collection with the tested setup and workloads. Repeat on a separate day with the intended workloads to measure session-to-session performance. The emitting component and coupling path remain unresolved.

## Labeled spectrum survey · 16 December 2026

An automated 1–301 MHz survey recorded 24 discovery sweeps and 32 validation sweeps for compute versus memory with two and four workers. The model using six discovery bands scored 16 of 32 on validation at the same close keyboard placement. The 221.927 MHz band retained the same effect direction at both intensities and merits an independent retest. See the [experiment report](analysis/Labeled_Survey_Report.md) for the band measurements, model comparison and proposed collection design.

## Close-up waterfall dataset

The current target is to distinguish idle, scripted compute, scripted memory, and mixed activity across capture days and antenna placements. The new capture runner records eight-second waterfalls with 500 Hz frequency spacing at four tunings and appends completed sets to a training index. Synthetic checks are complete and the first live set is pending. See the [waterfall dataset plan](analysis/Waterfall_Dataset_Plan.md) for the protocol and validation milestones.
