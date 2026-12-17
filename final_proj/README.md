# MacBook workload from SDR measurements

The latest [four-tuning rediscovery](analysis/rediscovery/README.md) found the strongest active-workload lead at 69.5 MHz. It reached 10/24 active hits in a fresh stream and missed the pilot accuracy criteria. The report includes the frequency comparison, the selected 128 kHz region, the independent confusion matrix, and instructions for browsing the new recordings.

Start with the [keyboard-center streaming experiment](analysis/streaming/README.md) for the current model, prospective scores and reproduction steps. The live monitor is experimental. With the SDR connected and the antenna horizontal at 2 mm above the keyboard center, run the following from the project root.

```sh
conda activate radioconda
python scripts/keyboard_stream.py --seconds 60
```

Omit `--seconds` to monitor until Ctrl-C. Passive mode does not start workload generators or save measurements. The default model was calibrated on the first center run. It needs eight seconds of history, then updates every 256 ms. A new prediction can still include several seconds of the preceding workload.

**The four workload labels are unreliable.** Add `--activity` to see only idle versus active using a level-sensitive control. This distinction held up on one short test with the antenna fixed. Expect sensitivity to placement and gain.

[Project summary](SDR_Project_Summary.md) describes the original measurements and workload pilot.

The [single-tuning streaming study](analysis/Stream_Study.md) covers the 69.5 MHz live test, frequency resolution, timing, model checks and the decision to pause training captures.

The [morning lab checklist](analysis/Morning_Lab_Checklist.md) describes the 10 mm repeat, USB and receiver controls, and a return to the 2 mm placement.

The [8 kHz grid investigation](analysis/Video_Comb_Study.md) compares HDMI, USB-C video, receiver data rates, antenna placement and an open SDR input.

The [trained CNN baseline](analysis/cnn/README.md) includes four-band and single-tuning checkpoints, a shuffled-time control, loss curves and an offline prediction example.

- [scripts](scripts/) contains the capture tools. Run them from this directory with a Python environment that has NumPy and the RTL-SDR utilities.
- [receiver](receiver/) contains the GNU Radio Companion flowgraph and its generated Python file.
- [analysis](analysis/) contains the workload notebook. It opens the saved recordings by default.
- [captures](captures/) contains the measurements used by the scripts and notebook.
  - `legacy/` contains the nine source captures used by earlier reports and the notebook.
  - `waterfall-dataset/` contains the indexed four-tuning training archive.
  - `video-comb/` holds the receiver and cabling controls.
  - `center-validation/` keeps the single-tuning validation runs separate from training sets.
- [figures](figures/) contains the exported transition plot.

## Browse training waterfalls

Double-click [Browse Waterfalls.command](<Browse Waterfalls.command>) in Finder to open the read-only desktop viewer. It uses the existing `radioconda` Python environment with PyQt5 and NumPy. From an activated environment, run `python scripts/browse_waterfalls.py`. Add `--dataset /path/to/dataset` to open another directory containing `dataset.sqlite3`.

Choose a day, antenna placement, set and trial, then click a frequency thumbnail. Hover over the waterfall for frequency, elapsed time and relative power. Drag a rectangle to zoom and right-click to reset. The viewer keeps the zoom when you switch trials on the same frequency grid. Colors automatically span each recording's 1st to 99.5th percentiles. Use **Lock dB scale** for a common color range across recordings. **Capture details** shows the indexed metadata. **Refresh recordings** loads newly completed sets.

## Labeled spectrum survey

[The 16 December pilot report](analysis/Labeled_Survey_Report.md) records the validation results and proposed data collection design.

Record one placement per invocation with the antenna fixed. Use a new seed after each placement or on a new day. The capture script collects discovery and validation blocks separately. It records the workload, worker CPU readings, interval timestamps, and position alongside each spectrum.

```sh
python3 scripts/capture_labeled_survey.py --position "keyboard center, 2 cm above surface" --seed 101
python3 scripts/analyze_labeled_survey.py \
  captures/legacy/labeled-survey-20261216-193133-discovery.npz \
  captures/legacy/labeled-survey-20261216-193133-validation.npz
```

Use Python from the `radioconda` environment if its RTL-SDR utilities are installed beside it. `rtl_power` must be able to access the USB receiver.

## Expandable waterfall dataset

The [dataset README](captures/waterfall-dataset/README.md) explains the labels, file format, and evaluation limits. It includes standalone Python examples for loading and plotting the recordings.

To share a snapshot, wait for recording to finish and copy the dataset README, `dataset.sqlite3`, and `waterfalls/` together. Review the database copy for device serial numbers in `receiver_log` and free-text setup notes before distributing it. The local `.capture.lock` file can be omitted.

[The waterfall dataset plan](analysis/Waterfall_Dataset_Plan.md) summarizes the evidence, data format, and validation milestones.

The [model and training plan](analysis/Waterfall_Model_Plan.md) proposes a shared waterfall encoder, linear baselines, optimizer settings and a 2 mm to 10 mm transfer test. It includes a [frequency resolution check](analysis/Waterfall_Resolution.png) on the development recordings.

Run [capture_waterfall_dataset.py](scripts/capture_waterfall_dataset.py) once per fixed antenna placement. A set contains seven randomized trials. It captures idle and compute, memory, and mixed workloads at two and four workers. Each trial records eight seconds at each of the four pilot tunings, with 500 Hz bin spacing and 8 ms rows. Budget about six minutes and 116 MB per set with the default 8-bit storage. The time estimate includes the extra hardware readings after each recording.

```sh
conda activate radioconda
python scripts/capture_waterfall_dataset.py \
  --position keyboard-center --height-mm 2 --orientation vertical --sets 1

python scripts/capture_waterfall_dataset.py --status
```

Choose a different `--position` when you move the antenna. Reuse the same identifier for the same measured placement on another day. Use `--offset-x-mm`, `--offset-y-mm`, or `--note` for more geometry or setup detail. `--preview` prints the randomized order without recording. `--resume SET_ID` continues an incomplete set at its original geometry, using the ID shown by `--status`. `--no-sound` silences the macOS completion chime.

The recorder uses [mactop](https://github.com/metaspartan/mactop) for hardware diagnostics on Apple Silicon. It is installed on this Mac. On another Mac, `brew install mactop` enables the same metrics. The script collects system CPU activity over the receiver command and takes a hardware snapshot after each tuning with the workload still active. Missing readings are stored as SQL `NULL`.

New sets default to `--storage uint8`. Choose `--storage float32` for full-precision files at about 459 MB per set. Resume automatically uses the original set format. Read either format with the same helper from the project root, supplying the file path from the SQL view.

```python
from pathlib import Path
import sqlite3
from scripts.waterfall_dataset import load_power_db

root = Path("captures/waterfall-dataset")
with sqlite3.connect((root.resolve() / "dataset.sqlite3").as_uri() + "?mode=ro", uri=True) as db:
    for path, label in db.execute("SELECT file_path, workload FROM training_waterfalls"):
        power_db = load_power_db(root / path)  # float32, shape (1000, 4096)
```

Each invocation appends to `captures/waterfall-dataset/` by default. `--dataset /path/to/dataset` selects a different directory, including for status and resume. The directory contains `dataset.sqlite3` and time-by-frequency NumPy arrays of relative dB power. Paths in the database are relative to that directory. The `training_waterfalls` view exposes completed sets and includes the trial ID, workload, position, tuning, axes metadata, per-tuning worker CPU readings, and receiver logs. Four rows with the same `set_id` and `trial_number` come from one workload trial. Keep them together when splitting data. For strict day holdouts, use sets marked `single_day=1` and group by the recorded capture day. Resume verifies the files already indexed for the incomplete set.

For a stored array, derive the frequency axis from `center_hz + np.fft.fftshift(np.fft.fftfreq(fft_size, 1 / sample_rate_hz))`. The nominal center time of row `i` is `(i + 0.5) * row_period_s` after the initial discarded samples. The host timestamps bracket the receiver command. They also include startup overhead.
