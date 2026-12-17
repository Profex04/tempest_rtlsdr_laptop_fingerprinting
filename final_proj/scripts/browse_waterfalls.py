"""Read-only desktop browser for the MacBook SDR waterfall dataset."""

import argparse
from collections import defaultdict
from contextlib import closing
from datetime import datetime
from pathlib import Path
import sqlite3
import sys
from zipfile import BadZipFile

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QPalette, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QFrame, QHBoxLayout, QLabel,
    QListWidget, QListWidgetItem, QMainWindow, QPlainTextEdit, QPushButton,
    QShortcut, QVBoxLayout, QWidget,
)

from waterfall_dataset import DB_NAME, load_power_db
from waterfall_view import WaterfallView, auto_range, color_image


DEFAULT_DIR = Path(__file__).resolve().parents[1] / "captures" / "waterfall-dataset"
STYLE = """
QWidget { background: #10141c; color: #e8eef6; font-size: 13px; }
QFrame#sidebar { background: #171e29; border-right: 1px solid #303a49; }
#sidebar QLabel, #sidebar QListWidget { background: transparent; }
QLabel#heading { font-weight: 600; font-size: 20px; }
QLabel#title { font-weight: 600; font-size: 24px; }
QLabel#muted { color: #a7b6ca; }
QLabel#section { color: #9dacbf; font-size: 11px; font-weight: 600; letter-spacing: 1px; }
QLabel#readout { color: #90e4e1; }
QComboBox, QPushButton { background: #232d3b; border: 1px solid #374357;
    border-radius: 6px; padding: 7px 10px; }
QPushButton:hover, QComboBox:hover { background: #2c394b; border-color: #71869f; }
QPushButton:disabled { color: #677588; background: #171e29; border-color: #2a3341; }
QPushButton#band { padding: 0; background: #1c2430; border-radius: 8px; }
QPushButton#band:checked { border: 2px solid #6dd5d1; background: #1e373e; }
QPushButton#band QLabel { background: transparent; font-size: 13px; font-weight: 600; }
QComboBox::drop-down { border: none; width: 25px; }
QComboBox QAbstractItemView { background: #232d3b; selection-background-color: #30616b; }
QScrollBar:vertical { background: #171e29; width: 7px; }
QScrollBar::handle:vertical { background: #445169; border-radius: 3px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QListWidget { border: none; outline: none; }
QListWidget::item { padding: 11px 7px; border-radius: 5px; margin-bottom: 3px; }
QListWidget::item:hover { background: #242f3e; }
QListWidget::item:selected { background: #244049; color: #97eee5; }
QCheckBox { spacing: 7px; }
QCheckBox::indicator { width: 13px; height: 13px; border-radius: 3px;
    border: 1px solid #74869b; background: #232d3b; }
QCheckBox::indicator:checked { border: 1px solid #6dd5d1; background: #6dd5d1; }
QPlainTextEdit { padding: 12px; border: 1px solid #344154; }
"""


def records(directory):
    path = directory / DB_NAME
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(
            "SELECT * FROM training_waterfalls ORDER BY set_id DESC, trial_number, center_hz"
        )]


def label(text, style=""):
    widget = QLabel(text)
    widget.setTextFormat(Qt.PlainText)
    widget.setObjectName(style)
    return widget


def local_time(record):
    return datetime.fromisoformat(record["host_started_at"]).astimezone().strftime("%H:%M:%S")


def workload(record):
    count = record["compute_workers"] + record["memory_workers"]
    return record["workload"].title() + (f"  ·  {count} workers" if count else "")


def fill_combo(combo, options):
    previous = combo.currentData()
    combo.blockSignals(True)
    combo.clear()
    for text, key in options:
        combo.addItem(text, key)
    combo.setCurrentIndex(max(0, combo.findData(previous)))
    combo.blockSignals(False)


class BandButton(QPushButton):
    def __init__(self, hz):
        super().__init__()
        self.setObjectName("band")
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(89)
        self.setAccessibleName(f"{hz / 1e6:.3f} MHz")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 7)
        self.preview = label("")
        self.preview.setScaledContents(True)
        self.preview.setMinimumSize(1, 1)
        self.preview.setAttribute(Qt.WA_TransparentForMouseEvents)
        title = label(self.accessibleName())
        title.setAttribute(Qt.WA_TransparentForMouseEvents)
        layout.addWidget(self.preview, 1)
        layout.addWidget(title)


class Browser(QMainWindow):
    def __init__(self, directory):
        super().__init__()
        self.directory = directory.resolve()
        self.setWindowTitle("SDR Waterfalls")
        self.resize(1210, 805)
        self.setMinimumSize(920, 660)
        self.selected_hz = None
        self.locked_limits = None
        self.buttons = {}
        self.rows = []
        self.windows = {}
        self.active = None
        self.trials = defaultdict(list)
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(255)
        layout.addWidget(sidebar)
        left = QVBoxLayout(sidebar)
        left.setContentsMargins(16, 22, 16, 18)
        left.setSpacing(9)
        left.addWidget(label("SDR Waterfalls", "heading"))
        self.summary = label("", "muted")
        left.addWidget(self.summary)
        self.day, self.position, self.capture_set = QComboBox(), QComboBox(), QComboBox()
        for title, combo in (("DAY", self.day), ("ANTENNA", self.position), ("SET", self.capture_set)):
            left.addSpacing(6)
            left.addWidget(label(title, "section"))
            combo.setAccessibleName(title)
            left.addWidget(combo)
            arrow = label("▾", "muted")
            arrow.setParent(combo)
            arrow.setAttribute(Qt.WA_TransparentForMouseEvents)
            arrow.move(201, 7)
        self.day.currentIndexChanged.connect(self.update_positions)
        self.position.currentIndexChanged.connect(self.update_sets)
        self.capture_set.currentIndexChanged.connect(self.update_trials)
        left.addSpacing(10)
        left.addWidget(label("WORKLOAD TRIALS", "section"))
        self.trial_list = QListWidget()
        self.trial_list.currentRowChanged.connect(self.load_trial)
        left.addWidget(self.trial_list, 1)
        reload_button = QPushButton("Refresh recordings")
        reload_button.clicked.connect(self.refresh)
        left.addWidget(reload_button)
        QShortcut("Ctrl+R", self, activated=self.refresh)

        main = QVBoxLayout()
        main.setContentsMargins(24, 20, 24, 15)
        main.setSpacing(10)
        layout.addLayout(main, 1)
        header = QHBoxLayout()
        self.title = label("", "title")
        header.addWidget(self.title, 1)
        self.details = QPushButton("Capture details")
        self.details.clicked.connect(self.show_details)
        header.addWidget(self.details)
        main.addLayout(header)
        self.caption = label("", "muted")
        main.addWidget(self.caption)
        main.addSpacing(4)
        self.bands = QHBoxLayout()
        self.bands.setSpacing(10)
        main.addLayout(self.bands)
        tools = QHBoxLayout()
        self.scale_lock = QCheckBox("Lock dB scale")
        self.scale_lock.setToolTip("Use the current color limits across bands and trials")
        self.scale_lock.toggled.connect(self.change_scale)
        self.readout = label("", "readout")
        self.readout.setAlignment(Qt.AlignCenter)
        self.reset = QPushButton("Reset zoom")
        self.view = WaterfallView()
        self.reset.clicked.connect(self.view.reset_zoom)
        self.view.zoomed.connect(self.reset.setEnabled)
        self.view.readout.connect(self.show_value)
        tools.addWidget(self.scale_lock)
        tools.addWidget(self.readout, 1)
        tools.addWidget(self.reset)
        main.addLayout(tools)
        main.addWidget(self.view, 1)
        self.telemetry = label("", "muted")
        self.telemetry.setWordWrap(True)
        main.addWidget(self.telemetry)
        self.refresh()

    def refresh(self):
        error = None
        try:
            self.rows = records(self.directory)
        except sqlite3.Error as exc:
            self.rows = []
            error = str(exc)
        days = sorted({r["capture_day"] for r in self.rows}, reverse=True)
        count = len({r["set_id"] for r in self.rows})
        self.summary.setText(f"{count} {'set' if count == 1 else 'sets'}  ·  {len(self.rows)} waterfalls")
        fill_combo(self.day, [(day, day) for day in days])
        self.update_positions()
        if not self.rows:
            self.title.setText("No recordings available")
            self.caption.setText("Read-only dataset browser")
            self.view.clear(error or f"Complete a capture set and refresh to load it from\n{self.directory}")

    def update_positions(self):
        positions = sorted({r["position"] for r in self.rows if r["capture_day"] == self.day.currentData()})
        fill_combo(self.position, [(position, position) for position in positions])
        self.update_sets()

    def update_sets(self):
        sets = {}
        for row in self.rows:
            if row["capture_day"] == self.day.currentData() and row["position"] == self.position.currentData():
                key = row["set_id"]
                if key not in sets or row["host_started_at"] < sets[key]["host_started_at"]:
                    sets[key] = row
        fill_combo(self.capture_set, [(f"{local_time(first)}   ·   {key[-8:]}", key)
                                      for key, first in sets.items()])
        self.update_trials()

    def update_trials(self):
        previous = self.trial_list.currentItem()
        number = previous.data(Qt.UserRole) if previous else None
        self.trials.clear()
        for record in self.rows:
            if record["set_id"] == self.capture_set.currentData() and record["capture_day"] == self.day.currentData():
                self.trials[record["trial_number"]].append(record)
        self.trial_list.blockSignals(True)
        self.trial_list.clear()
        selected = 0
        for index, (trial, group) in enumerate(self.trials.items()):
            item = QListWidgetItem(f"{trial:02}    {workload(group[0])}")
            item.setData(Qt.UserRole, trial)
            self.trial_list.addItem(item)
            if trial == number:
                selected = index
        self.trial_list.blockSignals(False)
        if self.trials:
            self.trial_list.setCurrentRow(selected)
        else:
            self.load_trial()

    def load_trial(self):
        self.active = None
        self.details.setEnabled(False)
        self.scale_lock.setEnabled(False)
        self.telemetry.clear()
        self.windows.clear()
        for button in self.buttons.values():
            self.bands.removeWidget(button)
            button.deleteLater()
        self.buttons.clear()
        item = self.trial_list.currentItem()
        if item is None:
            return
        trial = item.data(Qt.UserRole)
        group = self.trials[trial]
        self.title.setText(workload(group[0]))
        for record in group:
            hz = record["center_hz"]
            button = BandButton(hz)
            self.bands.addWidget(button, 1)
            self.buttons[hz] = button
            button.clicked.connect(lambda checked, freq=hz: self.select_band(freq))
            try:
                path = (self.directory / record["file_path"]).resolve()
                if not path.is_relative_to(self.directory):
                    raise ValueError("File is outside this dataset")
                db = load_power_db(path)
                if db.shape != (record["time_rows"], record["fft_size"]) or not np.isfinite(db).all():
                    raise ValueError("Invalid waterfall shape or values")
                self.windows[hz] = (record, db, auto_range(db))
            except (OSError, KeyError, ValueError, EOFError, BadZipFile) as exc:
                button.preview.setText("Unavailable")
                button.setToolTip(str(exc))
                button.setEnabled(False)
        if not self.windows:
            self.caption.setText(f"Trial {trial:02}")
            self.view.clear("Unable to read this trial. Hover over a band for details.")
            return
        self.details.setEnabled(True)
        self.scale_lock.setEnabled(True)
        self.draw_previews()
        self.select_band(self.selected_hz if self.selected_hz in self.windows else next(iter(self.windows)))

    def draw_previews(self):
        for hz, (_, db, limits) in self.windows.items():
            preview = color_image(db, self.locked_limits or limits)
            image = preview.scaled(380, 100, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            self.buttons[hz].preview.setPixmap(QPixmap.fromImage(image))

    def select_band(self, hz):
        self.selected_hz = hz
        for freq, button in self.buttons.items():
            button.setChecked(freq == hz)
        record, db, limits = self.windows[hz]
        self.active = record
        self.caption.setText(f"Trial {record['trial_number']:02}   ·   {local_time(record)}   ·   "
                             f"{db.shape[0]:,} × {db.shape[1]:,}   ·   {record['row_period_s'] * 1000:g} ms"
                             f"   ·   {record['bin_spacing_hz']:g} Hz bins   ·   {record.get('storage', 'float32')}")
        self.view.display(db, record, self.locked_limits or limits)
        fields = [("system_cpu_pct", "System CPU", "%"), ("cpu_temp_c", "CPU", " °C"),
                  ("dram_read_gbps", "DRAM read", " GB/s"), ("dram_write_gbps", "Write", " GB/s"),
                  ("gain_db", "Gain", " dB")]
        self.telemetry.setText("   ·   ".join(f"{name} {record[key]:.1f}{unit}" for key, name, unit in fields
                                            if record.get(key) is not None))

    def change_scale(self, checked):
        self.locked_limits = self.view.limits if checked else None
        self.draw_previews()
        self.select_band(self.selected_hz)

    def show_value(self, value):
        self.readout.setText(value or "Hover to inspect  ·  Drag to zoom")

    def show_details(self):
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Capture details — {self.selected_hz / 1e6:.3f} MHz")
        dialog.resize(615, 585)
        layout = QVBoxLayout(dialog)
        text = QPlainTextEdit()
        text.setReadOnly(True)
        text.setPlainText("\n".join(f"{key}    {value if value is not None else '—'}"
                                    for key, value in self.active.items()))
        layout.addWidget(text)
        close = QPushButton("Close")
        close.clicked.connect(dialog.accept)
        layout.addWidget(close, alignment=Qt.AlignRight)
        dialog.exec_()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    palette = app.palette()
    palette.setColor(QPalette.ButtonText, QColor("#e8eef6"))
    palette.setColor(QPalette.Text, QColor("#e8eef6"))
    palette.setColor(QPalette.Base, QColor("#1e2532"))
    palette.setColor(QPalette.Button, QColor("#232d3b"))
    app.setPalette(palette)
    browser = Browser(args.dataset)
    browser.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
