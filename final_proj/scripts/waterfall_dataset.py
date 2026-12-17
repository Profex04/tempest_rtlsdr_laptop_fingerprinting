"""SQLite index and on-disk arrays for incremental waterfall captures."""

from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
from typing import NamedTuple
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np


DB_NAME = "dataset.sqlite3"
TELEMETRY = {
    "system_cpu_pct": "REAL",
    "telemetry_at": "TEXT",
    "telemetry_source": "TEXT",
    "battery_pct": "REAL",
    "on_ac_power": "INTEGER",
    "charging": "INTEGER",
    "cpu_temp_c": "REAL",
    "thermal_state": "TEXT",
    "efficiency_mhz": "REAL",
    "performance_mhz": "REAL",
    "memory_pressure_level": "INTEGER",
    "dram_read_gbps": "REAL",
    "dram_write_gbps": "REAL",
    "screen_brightness_pct": "REAL",
    "external_display_count": "INTEGER",
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS capture_sets (
    id TEXT PRIMARY KEY,
    capture_day TEXT NOT NULL,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    position TEXT NOT NULL,
    height_mm REAL,
    offset_x_mm REAL,
    offset_y_mm REAL,
    orientation TEXT,
    note TEXT,
    seed INTEGER NOT NULL,
    sample_rate_hz INTEGER NOT NULL,
    fft_size INTEGER NOT NULL,
    fft_per_row INTEGER NOT NULL,
    seconds REAL NOT NULL,
    discard_seconds REAL NOT NULL,
    gain_db REAL NOT NULL,
    storage TEXT NOT NULL DEFAULT 'float32'
);
CREATE TABLE IF NOT EXISTS trials (
    set_id TEXT NOT NULL REFERENCES capture_sets(id),
    trial_number INTEGER NOT NULL,
    workload TEXT NOT NULL,
    compute_workers INTEGER NOT NULL,
    memory_workers INTEGER NOT NULL,
    tune_order TEXT NOT NULL,
    capture_day TEXT,
    completed_at TEXT,
    worker_cpu_pct REAL,
    PRIMARY KEY (set_id, trial_number)
);
CREATE TABLE IF NOT EXISTS waterfalls (
    set_id TEXT NOT NULL,
    trial_number INTEGER NOT NULL,
    center_hz INTEGER NOT NULL,
    file_path TEXT NOT NULL UNIQUE,
    host_started_at TEXT NOT NULL,
    host_ended_at TEXT NOT NULL,
    time_rows INTEGER NOT NULL,
    adc_rail_fraction REAL NOT NULL,
    window_worker_cpu_pct REAL,
    receiver_log TEXT,
    window_capture_day TEXT,
    window_end_day TEXT,
    PRIMARY KEY (set_id, trial_number, center_hz),
    FOREIGN KEY (set_id, trial_number) REFERENCES trials(set_id, trial_number)
);
"""
TRAINING_VIEW = f"""
CREATE VIEW IF NOT EXISTS training_waterfalls AS
    WITH days AS (
        SELECT set_id,
               CASE WHEN COUNT(window_capture_day) = COUNT(*)
                      AND COUNT(window_end_day) = COUNT(*)
                    THEN MIN(window_capture_day) = MAX(window_capture_day)
                     AND MIN(window_capture_day = window_end_day)
               END AS single_day
          FROM waterfalls GROUP BY set_id
    )
    SELECT w.set_id, w.trial_number, t.capture_day, s.capture_day AS set_started_day,
           s.position, s.height_mm, s.offset_x_mm, s.offset_y_mm, s.orientation, s.note,
           t.workload, t.compute_workers, t.memory_workers, t.worker_cpu_pct,
           w.center_hz, w.file_path, w.host_started_at, w.host_ended_at,
           w.time_rows, w.adc_rail_fraction, s.gain_db, s.sample_rate_hz, s.fft_size,
           s.fft_per_row, s.seconds, s.discard_seconds,
           1.0 * s.sample_rate_hz / s.fft_size AS bin_spacing_hz,
           1.0 * s.fft_size * s.fft_per_row / s.sample_rate_hz AS row_period_s,
           w.window_worker_cpu_pct, w.receiver_log, w.window_capture_day,
           w.window_end_day, days.single_day, t.tune_order, s.storage,
           {", ".join("w." + field for field in TELEMETRY)}
      FROM waterfalls AS w
      JOIN trials AS t USING (set_id, trial_number)
      JOIN days USING (set_id)
      JOIN capture_sets AS s ON s.id = w.set_id
     WHERE s.completed_at IS NOT NULL AND t.completed_at IS NOT NULL;
"""


class Window(NamedTuple):
    center_hz: int
    file_path: str
    started: str
    ended: str
    rows: int
    rails: float
    cpu: float | None
    receiver_log: str
    telemetry: dict | None = None


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def local_day(timestamp):
    return datetime.fromisoformat(timestamp).astimezone().date().isoformat()


def initialize(connection):
    connection.executescript(SCHEMA)
    # Keep older captures. Per-tuning observations unavailable in them stay NULL.
    columns = {row[1] for row in connection.execute("PRAGMA table_info(waterfalls)")}
    sets = {row[1] for row in connection.execute("PRAGMA table_info(capture_sets)")}
    fields = {"window_worker_cpu_pct": "REAL", "receiver_log": "TEXT",
              "window_capture_day": "TEXT", "window_end_day": "TEXT", **TELEMETRY}
    with connection:
        connection.execute("BEGIN")
        if "storage" not in sets:
            connection.execute("ALTER TABLE capture_sets ADD COLUMN storage TEXT NOT NULL DEFAULT 'float32'")
        for field, dtype in fields.items():
            if field not in columns:
                connection.execute(f"ALTER TABLE waterfalls ADD COLUMN {field} {dtype}")
        if "storage" not in sets or fields.keys() - columns:
            connection.execute("DROP VIEW IF EXISTS training_waterfalls")
        connection.execute(TRAINING_VIEW)


@contextmanager
def writer(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".capture.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A capture is already writing to this dataset") from None
        with closing(sqlite3.connect(directory / DB_NAME)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            initialize(connection)
            yield connection


def create_set(connection, placement, settings, order, seed, storage="float32"):
    now = datetime.now().astimezone()
    set_id = f"{now:%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    record = dict(id=set_id, capture_day=now.date().isoformat(), started_at=utc_now(),
                  seed=seed, storage=storage, **placement, **settings)
    with connection:
        connection.execute(
            """INSERT INTO capture_sets
                (id, capture_day, started_at, position, height_mm, offset_x_mm,
                 offset_y_mm, orientation, note, seed, sample_rate_hz, fft_size,
                 fft_per_row, seconds, discard_seconds, gain_db, storage)
                VALUES (:id, :capture_day, :started_at, :position, :height_mm, :offset_x_mm,
                        :offset_y_mm, :orientation, :note, :seed, :sample_rate_hz,
                        :fft_size, :fft_per_row, :seconds, :discard_seconds, :gain_db, :storage)""",
            record,
        )
        connection.executemany(
            """INSERT INTO trials
                (set_id, trial_number, workload, compute_workers, memory_workers, tune_order)
                VALUES (?, ?, ?, ?, ?, ?)""",
            [(set_id, n, *workers, json.dumps(tunings))
             for n, (workers, tunings) in enumerate(order, start=1)],
        )
    return set_id


def set_info(connection, set_id):
    row = connection.execute("SELECT * FROM capture_sets WHERE id = ?", (set_id,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown capture set {set_id}")
    return row


def pending_trials(connection, set_id):
    return connection.execute(
        """SELECT trial_number, workload, compute_workers, memory_workers, tune_order
           FROM trials WHERE set_id = ? AND completed_at IS NULL ORDER BY trial_number""",
        (set_id,),
    ).fetchall()


def validate_progress(connection, directory, set_id, conditions, tunings):
    """Check the stored plan and all committed files before resuming or publishing."""
    info = set_info(connection, set_id)
    rows = int(info["seconds"] * info["sample_rate_hz"] / (info["fft_size"] * info["fft_per_row"]))
    trials = connection.execute(
        "SELECT * FROM trials WHERE set_id = ? ORDER BY trial_number", (set_id,)
    ).fetchall()
    labels = [(t["workload"], t["compute_workers"], t["memory_workers"]) for t in trials]
    if sorted(labels) != sorted(conditions):
        raise ValueError(f"Unexpected conditions in set {set_id}")
    for number, trial in enumerate(trials, start=1):
        if trial["trial_number"] != number or sorted(json.loads(trial["tune_order"])) != sorted(tunings):
            raise ValueError(f"Unexpected schedule in set {set_id}, trial {number}")
        saved = connection.execute(
            "SELECT * FROM waterfalls WHERE set_id = ? AND trial_number = ?", (set_id, number)
        ).fetchall()
        expected = sorted(tunings) if trial["completed_at"] else []
        if sorted(w["center_hz"] for w in saved) != expected:
            raise ValueError(f"Inconsistent index in set {set_id}, trial {number}")
        for w in saved:
            path = directory / w["file_path"]
            try:
                if path.suffix != {"float32": ".npy", "uint8": ".npz"}.get(info["storage"]):
                    raise ValueError("file format differs from the set's storage setting")
                data = load_power_db(path)
                if (w["time_rows"] != rows or data.shape != (rows, info["fft_size"])
                        or data.dtype != np.float32 or not np.isfinite(data).all()):
                    raise ValueError("unexpected shape, dtype or nonfinite power")
            except (OSError, EOFError, ValueError, AttributeError, KeyError, BadZipFile) as error:
                raise ValueError(f"Cannot verify {path}: {error}. Restore it or start a new set.") from error


def quantize_db(power):
    """Round each frequency column to its own linear 8-bit grid in dB."""
    if power.ndim != 2 or power.dtype != np.float32 or not np.isfinite(power).all():
        raise ValueError("Expected a finite float32 waterfall")
    offset = power.min(axis=0)
    step = (power.max(axis=0) - offset) / np.float32(255)
    codes = power - offset
    np.divide(codes, step, out=codes, where=step > 0)
    np.rint(codes, out=codes)
    return codes.clip(0, 255).astype(np.uint8), offset, step


def load_power_db(path):
    """Return a float32 dB waterfall from either capture format."""
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r", allow_pickle=False)
    with np.load(path, allow_pickle=False) as data:
        codes = data["power_u8"]
        offset = data["offset_db"]
        step = data["step_db"]
    if (codes.ndim != 2 or codes.dtype != np.uint8
            or offset.shape != (codes.shape[1],) or step.shape != offset.shape
            or offset.dtype != np.float32 or step.dtype != np.float32
            or not np.isfinite(offset).all() or not np.isfinite(step).all() or (step < 0).any()):
        raise ValueError("Invalid 8-bit waterfall or calibration")
    return codes * step + offset


def save_window(directory, set_id, number, center, power, storage="float32"):
    extension = {"float32": ".npy", "uint8": ".npz"}[storage]
    relative = Path("waterfalls") / set_id / f"{number:02d}" / f"{center}{extension}"
    destination = directory / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(dir=destination.parent, suffix=extension, delete=False)
    temporary = Path(output.name)
    try:
        with output:
            if storage == "uint8":
                codes, offset, step = quantize_db(power)
                np.savez(output, power_u8=codes, offset_db=offset, step_db=step)
            else:
                np.save(output, power, allow_pickle=False)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return relative.as_posix()


def commit_trial(connection, set_id, number, windows):
    trial = connection.execute(
        "SELECT tune_order, completed_at FROM trials WHERE set_id = ? AND trial_number = ?",
        (set_id, number),
    ).fetchone()
    if (not trial or trial["completed_at"] or not windows
            or [w.center_hz for w in windows] != json.loads(trial["tune_order"])):
        raise ValueError(f"Unexpected tuning sequence or completed trial {set_id}/{number}")
    with connection:
        connection.executemany(
            f"""INSERT INTO waterfalls
               (set_id, trial_number, center_hz, file_path, host_started_at,
                host_ended_at, time_rows, adc_rail_fraction, window_worker_cpu_pct,
                receiver_log, window_capture_day, window_end_day, {", ".join(TELEMETRY)})
               VALUES ({", ".join(["?"] * (12 + len(TELEMETRY)))})""",
            [(set_id, number, w.center_hz, w.file_path, w.started, w.ended, w.rows,
              w.rails, w.cpu, w.receiver_log, local_day(w.started), local_day(w.ended),
              *((w.telemetry or {}).get(key) for key in TELEMETRY)) for w in windows],
        )
        connection.execute(
            """UPDATE trials SET capture_day = ?, completed_at = ?, worker_cpu_pct = ?
               WHERE set_id = ? AND trial_number = ?""",
            (local_day(windows[0].started), utc_now(), windows[-1].cpu, set_id, number),
        )


def finish_set(connection, set_id):
    if pending_trials(connection, set_id):
        raise RuntimeError(f"Set {set_id} still has unfinished trials")
    with connection:
        connection.execute(
            "UPDATE capture_sets SET completed_at = ? WHERE id = ?",
            (utc_now(), set_id),
        )


def show_status(directory):
    path = directory.resolve() / DB_NAME
    if not path.is_file():
        print(f"No capture sets in {directory}")
        return
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
        fields = {row[1] for row in connection.execute("PRAGMA table_info(training_waterfalls)")}
        day = ("CASE single_day WHEN 1 THEN capture_day WHEN 0 THEN 'multiple days' "
               "ELSE 'day unverified' END" if "single_day" in fields else "'day unverified'")
        summary = connection.execute(
            f"""SELECT {day}, position, COUNT(DISTINCT set_id), COUNT(*)
                FROM training_waterfalls GROUP BY 1, 2 ORDER BY 1, 2"""
        ).fetchall()
        pending = connection.execute(
            """SELECT s.id, s.capture_day, s.position, COUNT(t.completed_at), COUNT(*)
               FROM capture_sets AS s JOIN trials AS t ON t.set_id = s.id
               WHERE s.completed_at IS NULL GROUP BY s.id ORDER BY s.started_at"""
        ).fetchall()
    if summary:
        for day, position, sets, windows in summary:
            print(f"{day} | {position} | {sets} sets | {windows} waterfalls")
        print(f"Total ready for training: {sum(row[2] for row in summary)} sets, "
              f"{sum(row[3] for row in summary)} waterfalls")
    else:
        print("No complete capture sets yet.")
    for set_id, day, position, done, total in pending:
        print(f"Incomplete {set_id} | {day} | {position} | {done}/{total} trials")
