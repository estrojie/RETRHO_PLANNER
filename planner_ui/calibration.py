"""Versioned local RHO profiles. Stage edits until Save is pressed."""
import json
import math
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
    QLabel, QMessageBox, QScrollArea, QTabWidget, QVBoxLayout, QWidget)
from rho_calibration import DETECTORS, CONDITIONS, SKY
from planner_ui.common import configure_interactive_widgets, fit_window_to_screen

KEY = "etc/rho-profile-v1"
FIELDS = {}
for b, values in DETECTORS.items():
    for key, label, value, low, high in zip(
        ("gain", "read", "dark", "bias"),
        ("Gain (e⁻/ADU)", "Read noise (e⁻)", "Dark (e⁻/output pixel/s)", "Bias (ADU)"),
        values, (.001, 0, 0, 0), (100, 100, 100, 65534)):
        FIELDS[f"{key}{b}"] = ("Detector", f"{b}×{b}   {label}", value, low, high)
for band, rate in SKY.items():
    FIELDS["sky"+band] = ("Sky", band, -1 if rate is None else rate, -1, 1e5)
for mode, (width, air) in CONDITIONS.items():
    FIELDS[mode+"Width"] = ("Conditions", mode.title()+" FWHM (″)", width, .2, 60)
    FIELDS[mode+"Air"] = ("Conditions", mode.title()+" airmass", air, 1, 5)
FIELDS.update({
    "peak": ("Conditions", "Point-source peak multiplier", 1., .01, 2),
    "scale": ("Instrument", "Physical scale (″/pixel)", .54, .01, 10),
    "aperture": ("Instrument", "Aperture (m)", .356, .05, 20),
    "obstruction": ("Instrument", "Obstruction diameter (%)", 0, 0, 99),
    "efficiency": ("Instrument", "Base throughput (%)", 40, .1, 100),
    "adc": ("Instrument", "ADC limit (ADU)", 65535, 255, 1e9),
    "well": ("Instrument", "Full well (e⁻/physical pixel)", 25500, 100, 1e7),
    "safe": ("Instrument", "Safety limit (%)", 80, 1, 100),
    "minimum": ("Instrument", "Minimum exposure (s)", .1, .001, 60),
    "broad": ("Instrument", "Broadband maximum (s)", 300, 1, 86400),
    "narrow": ("Instrument", "Narrowband maximum (s)", 900, 1, 86400),
})
DEFAULTS = {k: v[2] for k, v in FIELDS.items()}


def validate(p):
    for key, (_, label, _, low, high) in FIELDS.items():
        if not low <= p[key] <= high or (key.startswith("sky") and -1 < p[key] < 0):
            raise ValueError(f"Check {label}. Use −1 for theoretical sky.")
    if max(p[f"bias{b}"] for b in DETECTORS) >= p["adc"] * p["safe"] / 100:
        raise ValueError("Every bias must be below the safe ADC limit.")
    if p["minimum"] > min(p["broad"], p["narrow"]):
        raise ValueError("Shutter minimum exceeds a maximum exposure.")
    if not p["goodWidth"] <= p["typicalWidth"] <= p["poorWidth"]:
        raise ValueError("FWHM must increase from good to poor.")


def load_profile():
    try:
        data = json.loads(QSettings("RETRHO", "RHOPlanner").value(KEY, "{}"))
        p = {k: float(data.get(k, v)) for k, v in DEFAULTS.items()}
        validate(p)
        return p
    except (TypeError, AttributeError, ValueError, OverflowError):
        return DEFAULTS.copy()


class CalibrationDialog(QDialog):
    def __init__(self, parent, profile):
        super().__init__(parent)
        self.setWindowTitle("Advanced RHO settings")
        fit_window_to_screen(self, 650, 680, 420, 320)
        outer = QVBoxLayout(self)
        tabs = QTabWidget()
        outer.addWidget(tabs)
        self.fields = {}
        for section, hint in {
            "Detector": "Near 0 °C. 3×3 measured, 1×1 provisional. 2×2 uses legacy assumptions with unknown bias set to zero.",
            "Sky": "ADU/s per 3×3 output pixel after dark subtraction. Set −1 for theoretical sky. Other binning uses theoretical sky. z and narrowband measurements are provisional.",
            "Conditions": "Quick presets and point-source peak scaling. Leave the multiplier at 1 unless independently calibrated. Integrated flux is unchanged.",
            "Instrument": "RHO defaults for Quick and Advanced. Absolute throughput remains provisional. Exposure limits also initialize Advanced observing assumptions.",
        }.items():
            panel = QWidget()
            form = QFormLayout(panel)
            note = QLabel(hint)
            note.setWordWrap(True)
            form.addRow(note)
            for k, (group, label, _, lo, hi) in FIELDS.items():
                if group != section:
                    continue
                spin = QDoubleSpinBox()
                spin.setDecimals(4)
                spin.setRange(lo, hi)
                spin.setValue(profile[k])
                spin.setSingleStep(.01 if hi <= 100 else 1)
                if group == "Sky":
                    spin.setSpecialValueText("Theoretical")
                self.fields[k] = spin
                form.addRow(label, spin)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(panel)
            tabs.addTab(scroll, section)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self.reset_fields)
        outer.addWidget(buttons)
        configure_interactive_widgets(self)

    def reset_fields(self):
        for key, field in self.fields.items():
            field.setValue(DEFAULTS[key])

    def accept(self):
        self.profile = {key: field.value() for key, field in self.fields.items()}
        try:
            validate(self.profile)
        except ValueError as exc:
            QMessageBox.warning(self, "Check settings", str(exc))
            return
        settings = QSettings("RETRHO", "RHOPlanner")
        settings.setValue(KEY, json.dumps(self.profile))
        settings.sync()
        if settings.status() != QSettings.NoError:
            QMessageBox.warning(self, "Settings", "The profile could not be saved.")
            return
        super().accept()


class TestFrameDialog(QDialog):
    """Independent raw-count measurement, usable without a catalog magnitude."""
    def __init__(self, parent, profile, binning):
        super().__init__(parent)
        self.setWindowTitle("RHO test exposure")
        fit_window_to_screen(self, 550, 510, 380, 300)
        root = QVBoxLayout(self)
        panel = QWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        root.addWidget(scroll)
        form = QFormLayout(panel)
        self.profile = profile
        self.b = binning
        note = QLabel(f"RHO {binning}×{binning} · Bias {profile[f'bias{binning}']:g} ADU. Use the same target, filter, binning and focus. Enter raw pixel values including bias. Check for clipping or nonlinearity.")
        note.setWordWrap(True)
        form.addRow(note)
        from PySide6.QtWidgets import QComboBox, QPushButton
        self.band = QComboBox()
        self.band.addItems(list(SKY))
        form.addRow("Filter", self.band)
        self.inputs = []
        for label, value in (("Duration (s)", 0), ("Raw peak (ADU)", 0),
                             ("Local background (ADU)", 0), ("Desired raw peak (ADU)", parent.etc_peak_counts.value())):
            spin = QDoubleSpinBox()
            spin.setDecimals(3)
            spin.setRange(0, 1e9)
            spin.setValue(value)
            self.inputs.append(spin)
            form.addRow(label, spin)
        self.result = QLabel()
        self.result.setWordWrap(True)
        button = QPushButton("Estimate exposure")
        button.setProperty("primaryButton", True)
        button.clicked.connect(self.estimate)
        form.addRow(button)
        form.addRow(self.result)
        for spin in self.inputs:
            spin.valueChanged.connect(self.result.clear)
        self.band.currentIndexChanged.connect(self.result.clear)
        configure_interactive_widgets(self)

    def estimate(self):
        from rho_calibration import test_exposure
        p, b = self.profile, self.b
        if b == 2 and p["bias2"] == 0:
            self.result.setText("Set the measured 2×2 bias in Advanced RHO settings before scaling a test.")
            return
        bias = p[f"bias{b}"]
        limit = min(p["adc"] * p["safe"]/100, bias + p["well"] * b*b / p[f"gain{b}"] * p["safe"]/100)
        maximum = p["broad" if self.band.currentText() in ("g", "r", "i", "z") else "narrow"]
        try:
            t, nominal, sky, net = test_exposure(
                *(spin.value() for spin in self.inputs), bias, limit, p["adc"], p["minimum"], maximum)
            cap = f" · Capped from {nominal:.3f} s" if nominal > t else ""
            self.result.setText(f"{t:.3f} s{cap}\nRaw {sky+net:,.0f} ADU · Net {net:,.0f} ADU · "
                                f"Background {sky:,.0f} ADU · Safety margin {limit-sky-net:,.0f} ADU")
        except ValueError as exc:
            self.result.setText(str(exc))
