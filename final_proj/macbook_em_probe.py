#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#
# SPDX-License-Identifier: GPL-3.0
#
# GNU Radio Python Flow Graph
# Title: MacBook EM probe
# Description: Fixed-gain RF spectrum and waterfall for controlled load measurements.
# GNU Radio version: 3.10.12.0

from PyQt5 import Qt
from gnuradio import qtgui
from gnuradio import eng_notation
from gnuradio import gr
from gnuradio.filter import firdes
from gnuradio.fft import window
import sys
import signal
from PyQt5 import Qt
from argparse import ArgumentParser
from gnuradio.eng_arg import eng_float, intx
from gnuradio import soapy
import sip
import threading



class macbook_em_probe(gr.top_block, Qt.QWidget):

    def __init__(self):
        gr.top_block.__init__(self, "MacBook EM probe", catch_exceptions=True)
        Qt.QWidget.__init__(self)
        self.setWindowTitle("MacBook EM probe")
        qtgui.util.check_set_qss()
        try:
            self.setWindowIcon(Qt.QIcon.fromTheme('gnuradio-grc'))
        except BaseException as exc:
            print(f"Qt GUI: Could not set Icon: {str(exc)}", file=sys.stderr)
        self.top_scroll_layout = Qt.QVBoxLayout()
        self.setLayout(self.top_scroll_layout)
        self.top_scroll = Qt.QScrollArea()
        self.top_scroll.setFrameStyle(Qt.QFrame.NoFrame)
        self.top_scroll_layout.addWidget(self.top_scroll)
        self.top_scroll.setWidgetResizable(True)
        self.top_widget = Qt.QWidget()
        self.top_scroll.setWidget(self.top_widget)
        self.top_layout = Qt.QVBoxLayout(self.top_widget)
        self.top_grid_layout = Qt.QGridLayout()
        self.top_layout.addLayout(self.top_grid_layout)

        self.settings = Qt.QSettings("gnuradio/flowgraphs", "macbook_em_probe")

        try:
            geometry = self.settings.value("geometry")
            if geometry:
                self.restoreGeometry(geometry)
        except BaseException as exc:
            print(f"Qt GUI: Could not restore geometry: {str(exc)}", file=sys.stderr)
        self.flowgraph_started = threading.Event()

        ##################################################
        # Variables
        ##################################################
        self.samp_rate = samp_rate = 2.048e6
        self.rf_gain = rf_gain = 20.7
        self.center_mhz = center_mhz = 2.0

        ##################################################
        # Blocks
        ##################################################

        self._rf_gain_tool_bar = Qt.QToolBar(self)
        self._rf_gain_tool_bar.addWidget(Qt.QLabel("Manual RF gain (dB)" + ": "))
        self._rf_gain_line_edit = Qt.QLineEdit(str(self.rf_gain))
        self._rf_gain_tool_bar.addWidget(self._rf_gain_line_edit)
        self._rf_gain_line_edit.editingFinished.connect(
            lambda: self.set_rf_gain(eng_notation.str_to_num(str(self._rf_gain_line_edit.text()))))
        self.top_grid_layout.addWidget(self._rf_gain_tool_bar, 0, 1, 1, 1)
        for r in range(0, 1):
            self.top_grid_layout.setRowStretch(r, 1)
        for c in range(1, 2):
            self.top_grid_layout.setColumnStretch(c, 1)
        self._center_mhz_tool_bar = Qt.QToolBar(self)
        self._center_mhz_tool_bar.addWidget(Qt.QLabel("Center (MHz)" + ": "))
        self._center_mhz_line_edit = Qt.QLineEdit(str(self.center_mhz))
        self._center_mhz_tool_bar.addWidget(self._center_mhz_line_edit)
        self._center_mhz_line_edit.editingFinished.connect(
            lambda: self.set_center_mhz(eng_notation.str_to_num(str(self._center_mhz_line_edit.text()))))
        self.top_grid_layout.addWidget(self._center_mhz_tool_bar, 0, 0, 1, 1)
        for r in range(0, 1):
            self.top_grid_layout.setRowStretch(r, 1)
        for c in range(0, 1):
            self.top_grid_layout.setColumnStretch(c, 1)
        self.waterfall = qtgui.waterfall_sink_c(
            4096, #size
            window.WIN_BLACKMAN_hARRIS, #wintype
            (center_mhz * 1e6), #fc
            samp_rate, #bw
            'RF power over time', #name
            1, #number of inputs
            None # parent
        )
        self.waterfall.set_update_time(0.10)
        self.waterfall.enable_grid(False)
        self.waterfall.enable_axis_labels(True)



        labels = ['', '', '', '', '',
                  '', '', '', '', '']
        colors = [0, 0, 0, 0, 0,
                  0, 0, 0, 0, 0]
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
                  1.0, 1.0, 1.0, 1.0, 1.0]

        for i in range(1):
            if len(labels[i]) == 0:
                self.waterfall.set_line_label(i, "Data {0}".format(i))
            else:
                self.waterfall.set_line_label(i, labels[i])
            self.waterfall.set_color_map(i, colors[i])
            self.waterfall.set_line_alpha(i, alphas[i])

        self.waterfall.set_intensity_range(-90, -35)

        self._waterfall_win = sip.wrapinstance(self.waterfall.qwidget(), Qt.QWidget)

        self.top_grid_layout.addWidget(self._waterfall_win, 2, 0, 1, 2)
        for r in range(2, 3):
            self.top_grid_layout.setRowStretch(r, 1)
        for c in range(0, 2):
            self.top_grid_layout.setColumnStretch(c, 1)
        self.spectrum = qtgui.freq_sink_c(
            4096, #size
            window.WIN_BLACKMAN_hARRIS, #wintype
            (center_mhz * 1e6), #fc
            samp_rate, #bw
            'RF spectrum', #name
            1,
            None # parent
        )
        self.spectrum.set_update_time(0.10)
        self.spectrum.set_y_axis((-100), 0)
        self.spectrum.set_y_label('Relative Gain', 'dB')
        self.spectrum.set_trigger_mode(qtgui.TRIG_MODE_FREE, 0.0, 0, "")
        self.spectrum.enable_autoscale(False)
        self.spectrum.enable_grid(True)
        self.spectrum.set_fft_average(0.2)
        self.spectrum.enable_axis_labels(True)
        self.spectrum.enable_control_panel(False)
        self.spectrum.set_fft_window_normalized(False)



        labels = ['', '', '', '', '',
            '', '', '', '', '']
        widths = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        colors = ["blue", "red", "green", "black", "cyan",
            "magenta", "yellow", "dark red", "dark green", "dark blue"]
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0]

        for i in range(1):
            if len(labels[i]) == 0:
                self.spectrum.set_line_label(i, "Data {0}".format(i))
            else:
                self.spectrum.set_line_label(i, labels[i])
            self.spectrum.set_line_width(i, widths[i])
            self.spectrum.set_line_color(i, colors[i])
            self.spectrum.set_line_alpha(i, alphas[i])

        self._spectrum_win = sip.wrapinstance(self.spectrum.qwidget(), Qt.QWidget)
        self.top_grid_layout.addWidget(self._spectrum_win, 1, 0, 1, 2)
        for r in range(1, 2):
            self.top_grid_layout.setRowStretch(r, 1)
        for c in range(0, 2):
            self.top_grid_layout.setColumnStretch(c, 1)
        self.radio = None
        dev = 'driver=rtlsdr'
        stream_args = 'bufflen=16384'
        tune_args = ['']
        settings = ['']

        def _set_radio_gain_mode(channel, agc):
            self.radio.set_gain_mode(channel, agc)
            if not agc:
                  self.radio.set_gain(channel, self._radio_gain_value)
        self.set_radio_gain_mode = _set_radio_gain_mode

        def _set_radio_gain(channel, name, gain):
            self._radio_gain_value = gain
            if not self.radio.get_gain_mode(channel):
                self.radio.set_gain(channel, gain)
        self.set_radio_gain = _set_radio_gain

        def _set_radio_bias(bias):
            if 'biastee' in self._radio_setting_keys:
                self.radio.write_setting('biastee', bias)
        self.set_radio_bias = _set_radio_bias

        self.radio = soapy.source(dev, "fc32", 1, '',
                                  stream_args, tune_args, settings)

        self._radio_setting_keys = [a.key for a in self.radio.get_setting_info()]

        self.radio.set_sample_rate(0, samp_rate)
        self.radio.set_frequency(0, (center_mhz * 1e6))
        self.radio.set_frequency_correction(0, 0)
        self.set_radio_bias(bool(False))
        self._radio_gain_value = rf_gain
        self.set_radio_gain_mode(0, bool(False))
        self.set_radio_gain(0, 'TUNER', rf_gain)


        ##################################################
        # Connections
        ##################################################
        self.connect((self.radio, 0), (self.spectrum, 0))
        self.connect((self.radio, 0), (self.waterfall, 0))


    def closeEvent(self, event):
        self.settings = Qt.QSettings("gnuradio/flowgraphs", "macbook_em_probe")
        self.settings.setValue("geometry", self.saveGeometry())
        self.stop()
        self.wait()

        event.accept()

    def get_samp_rate(self):
        return self.samp_rate

    def set_samp_rate(self, samp_rate):
        self.samp_rate = samp_rate
        self.radio.set_sample_rate(0, self.samp_rate)
        self.spectrum.set_frequency_range((self.center_mhz * 1e6), self.samp_rate)
        self.waterfall.set_frequency_range((self.center_mhz * 1e6), self.samp_rate)

    def get_rf_gain(self):
        return self.rf_gain

    def set_rf_gain(self, rf_gain):
        self.rf_gain = rf_gain
        Qt.QMetaObject.invokeMethod(self._rf_gain_line_edit, "setText", Qt.Q_ARG("QString", eng_notation.num_to_str(self.rf_gain)))
        self.set_radio_gain(0, 'TUNER', self.rf_gain)

    def get_center_mhz(self):
        return self.center_mhz

    def set_center_mhz(self, center_mhz):
        self.center_mhz = center_mhz
        Qt.QMetaObject.invokeMethod(self._center_mhz_line_edit, "setText", Qt.Q_ARG("QString", eng_notation.num_to_str(self.center_mhz)))
        self.radio.set_frequency(0, (self.center_mhz * 1e6))
        self.spectrum.set_frequency_range((self.center_mhz * 1e6), self.samp_rate)
        self.waterfall.set_frequency_range((self.center_mhz * 1e6), self.samp_rate)




def main(top_block_cls=macbook_em_probe, options=None):

    qapp = Qt.QApplication(sys.argv)

    tb = top_block_cls()

    tb.start()
    tb.flowgraph_started.set()

    tb.show()

    def sig_handler(sig=None, frame=None):
        tb.stop()
        tb.wait()

        Qt.QApplication.quit()

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    timer = Qt.QTimer()
    timer.start(500)
    timer.timeout.connect(lambda: None)

    qapp.exec_()

if __name__ == '__main__':
    main()
