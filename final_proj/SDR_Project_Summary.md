# Can an SDR detect changes in a MacBook’s CPU load?

**Project status · 14 December 2026**

## Goal

Use an RTL-SDR Blog V4 to measure electromagnetic emissions near a computer and determine whether they change reproducibly with CPU load. The first milestone is to distinguish a controlled load from baseline. If that succeeds, the project will test whether RF measurements can estimate load level and distinguish workload types. The MacBook is the first device under test. Its voltage regulator is one possible emission source.

## Work completed

We built a GNU Radio Companion flowgraph, `macbook_em_probe.grc`, in the `radioconda` environment. It displays a live spectrum and waterfall. For the recorded experiments on 4 December, Python scripts controlled the receiver and workload. We placed the 10 cm antenna approximately 2 cm above the keyboard, fixed receiver gain at 20.7 dB, and compared baseline with four CPU workers. Each experiment used ten paired comparisons and varied which condition ran first. The MacBook also hosted the USB receiver, so the route by which a signal reaches the SDR remains an experimental question.

| Measurement | Observed result |
|---|---|
| Narrowband captures centered at 2, 5 and 10 MHz | Received power in the 2.096–2.104 MHz band rose in all ten load intervals relative to their paired baselines. The mean increase was 0.115 dB, about 2.7% in power. The adjacent bands showed little average change. |
| Wide sweep from 1 to 301 MHz | The first four pairs identified a candidate near 91.6 MHz. In the six held-out pairs, power rose three times and fell three times. The initial increase did not reproduce consistently. |

The narrowband and wide-sweep measurements are saved in `captures/rf-near-20261204-112051.npz` and `captures/survey-near-20261204-112529.npz`, respectively.

## Interpretation and next test

**2.100 MHz is the leading candidate.** We selected it after searching hundreds of bands. A paired randomization test accounting for that search gave *p* = 0.067. The ten increases justify an independent retest at this frequency. The present data leave both the coupling path and the emitting component unresolved.

On 14 December, `confirm_2100.py` recorded four baseline/load pairs in each of four blocks, with the antenna near, far, far and near. The dongle and USB cable were intended to stay fixed. All 16 pairs are complete in `captures/confirm-2100-20261214-131355.npz`.

At 2.096–2.104 MHz, the mean load-minus-baseline differences were +0.006, +0.099, −0.090 and −0.008 dB in block order. The pooled near mean was −0.001 dB (5 of 8 pairs positive), and the pooled far mean was +0.004 dB (4 of 8 positive). The original +0.115 dB near effect did not reproduce, and the distance test did not establish antenna pickup.

Before collecting a full training dataset, run a targeted discovery pilot with two active workload types and idle as a reference. Use repeated, randomized runs at roughly comparable CPU utilization and reserve a fresh session to validate any selected frequencies and evaluate classification.
