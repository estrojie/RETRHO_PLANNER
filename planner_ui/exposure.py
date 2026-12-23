# main.py
from __future__ import annotations

import numpy as np
from dataclasses import replace
from zoneinfo import ZoneInfo
from planner_ui.calibration import CalibrationDialog, TestFrameDialog, load_profile, DEFAULTS
from rho_calibration import SKY, CONDITIONS


from PySide6.QtCore    import (
    Qt, QSignalBlocker
)
from PySide6.QtGui     import (
    QGuiApplication,
)
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QGroupBox, QFormLayout, QLabel, QPushButton, QTabWidget, QTableWidget, QTableWidgetItem, QMessageBox, QLineEdit, QAbstractItemView, QComboBox, QDoubleSpinBox, QDialog,
    QCheckBox, QHeaderView,
    QScrollArea, QGridLayout,
)


import planner_core as core

from planner_ui.common import (fit_window_to_screen, configure_interactive_widgets,
    style_toolbar_button, style_primary_button, std_icon, defer_close, AdaptiveWorkspace)
from planner_ui.workers import PhotometryWorker

class ExposureCalculatorDialog(QDialog):
    TECHNICAL_COLUMNS = (1, 2, 3, 4, 8, 10, 11, 12, 13, 14, 15, 16)

    def _defaults(self, b):
        p = self.profile
        return dict(aperture_m=p["aperture"], obstruction_pct=p["obstruction"],
                    throughput_pct=p["efficiency"], physical_pixel_scale_arcsec=p["scale"],
                    read_noise_e=p[f"read{b}"], gain_e_per_adu=p[f"gain{b}"],
                    adc_max_adu=p["adc"], dark_current_e_s_physical_pix=p[f"dark{b}"]/b**2,
                    full_well_e=p["well"], well_fraction_pct=p["safe"], minimum_exposure_s=p["minimum"])

    def _edit_profile(self):
        dialog = CalibrationDialog(self, self.profile)
        if dialog.exec():
            self.profile = dialog.profile
            self._sync_profile_controls()
            if self.etc_profile.currentData() == "rho":
                self._apply_limits()
            self._mark_results_stale()
            self.etc_summary.setText("RHO settings saved. Calculate to update results.")

    def _apply_limits(self):
        for key, spin in (("minimum", self.etc_min_exp), ("broad", self.etc_max_broadband_sub),
                          ("narrow", self.etc_max_narrowband_sub), ("typicalWidth", self.etc_seeing),
                          ("typicalAir", self.etc_airmass)):
            spin.setValue(self.profile[key])

    def sync_night(self):
        site = core.get_site_config()
        self.epochs = core.planning_window_times(step_min=5)
        self.epoch.clear()
        self.epoch.addItem("Use mode airmass")
        for stamp in self.epochs.to_datetime(timezone=ZoneInfo(site.timezone)):
            self.epoch.addItem(stamp.strftime("%b %d  %H:%M %Z"))
        self._mark_results_stale()

    def __init__(self, parent=None, target_name: str = "", target_vmag=None, *, embedded=False):
        super().__init__(parent, Qt.Widget if embedded else Qt.Dialog)
        self._embedded = embedded
        self.profile = load_profile()
        self.parent_window = parent
        self._results = []
        self._updating_target_fields = False
        self._magnitude_is_user_valid = False
        self._photometry_workers: set = set()
        self._photometry_revision = 0
        self._manual_photometry = False
        self.setWindowTitle("RHO Exposure Time Calculator")
        if not embedded:
            self.setWindowFlags(self.windowFlags() | Qt.WindowMinimizeButtonHint | Qt.WindowMaximizeButtonHint | Qt.WindowCloseButtonHint)
            self.setSizeGripEnabled(True)
            self._size_for_available_screen(parent)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        tools = QHBoxLayout()
        settings = QPushButton("Advanced RHO settings…")
        settings.clicked.connect(self._edit_profile)
        test = QPushButton("RHO test exposure…")
        test.clicked.connect(lambda: TestFrameDialog(self, self.profile, self.etc_binning.currentData()).exec())
        tools.addWidget(settings)
        tools.addWidget(test)
        tools.addStretch()
        root.addLayout(tools)
        inputs = QWidget()
        input_l = QVBoxLayout(inputs)
        input_l.setContentsMargins(0, 0, 0, 0)
        input_l.setSpacing(8)


        target_box = QGroupBox("Target and Camera Setup")
        target_grid = QGridLayout(target_box)
        target_grid.setContentsMargins(10, 9, 10, 9)
        target_grid.setHorizontalSpacing(8)
        target_grid.setVerticalSpacing(7)

        self.etc_target_name = QLineEdit(target_name or "")
        self.etc_target_name.setPlaceholderText("Any planned or unplanned object")
        self.etc_target_name.textEdited.connect(self._mark_manual_target)
        self.etc_ref_mag = self._dspin(-30.0, 40.0, -30.0, 3, " mag")
        self.etc_ref_mag.setSpecialValueText("Enter magnitude")
        self.etc_ref_mag.setToolTip(
            "Required source magnitude or surface brightness. Select a planned "
            "target with photometry, use Look Up V, or enter a value manually."
        )
        self.etc_ref_mag.valueChanged.connect(self._on_manual_magnitude_changed)
        self.etc_ref_band = QComboBox()
        self._populate_reference_bands()
        self._set_reference_band("Johnson V")
        self.etc_ref_band.currentIndexChanged.connect(
            lambda _index: self._mark_photometry_override()
        )

        self.etc_use_color = QCheckBox("Use optional color")
        self.etc_color_mag = self._dspin(-10.0, 40.0, 12.0, 3, " mag")
        self.etc_color_band = QComboBox()
        self._populate_reference_bands_into(self.etc_color_band)
        self._set_reference_band_on(self.etc_color_band, "Gaia RP")
        self.etc_color_mag.setEnabled(False)
        self.etc_color_band.setEnabled(False)
        self.etc_use_color.toggled.connect(self._sync_optional_color_controls)
        self.etc_ref_band.setToolTip(
            "Johnson/Cousins, Gaia DR3, and 2MASS inputs use their Vega zero points. "
            "Sloan/SDSS, Pan-STARRS, and listed narrowband inputs use AB zero points."
        )

        self.etc_source_geometry = QComboBox()
        self.etc_source_geometry.addItem("Point / compact source", "point")
        self.etc_source_geometry.addItem("Extended / diffuse source", "extended")
        self.etc_source_geometry.currentIndexChanged.connect(
            self._sync_source_geometry_controls
        )

        self.etc_extended_input = QComboBox()
        self.etc_extended_input.addItem("Mean surface brightness + area", "surface")
        self.etc_extended_input.addItem("Integrated magnitude + angular size", "integrated")
        self.etc_extended_input.currentIndexChanged.connect(
            self._sync_source_geometry_controls
        )

        self.etc_surface_area = self._dspin(0.1, 1.0e9, 100.0, 1, " arcsec²")
        self.etc_surface_area.setToolTip(
            "Measurement aperture area for an extended/diffuse source. "
            "The magnitude above is interpreted as surface brightness in mag/arcsec²."
        )
        self.etc_surface_area.setEnabled(False)
        self.etc_major_axis = self._dspin(0.1, 1.0e6, 20.0, 1, " arcsec")
        self.etc_minor_axis = self._dspin(0.1, 1.0e6, 10.0, 1, " arcsec")
        self.etc_major_axis.setToolTip("Full major-axis diameter of the measurement region.")
        self.etc_minor_axis.setToolTip(
            "Full minor-axis diameter of the measurement region. Integrated magnitude "
            "is converted to mean surface brightness using an elliptical area πab/4."
        )
        self.etc_major_axis.setEnabled(False)
        self.etc_minor_axis.setEnabled(False)

        self.etc_use_peak_surface = QCheckBox("Use peak surface brightness")
        self.etc_peak_surface_mag = self._dspin(-10.0, 40.0, 18.0, 3, " mag/arcsec²")
        self.etc_peak_surface_mag.setToolTip(
            "Optional brightest local surface brightness, for example a galaxy "
            "nucleus or bright nebular knot. This is used only for saturation/peak-count limits."
        )
        self.etc_peak_surface_mag.setEnabled(False)
        self.etc_use_peak_surface.setEnabled(False)
        self.etc_use_peak_surface.toggled.connect(self._sync_source_geometry_controls)

        self.etc_binning = QComboBox()
        for b in (1, 2, 3):
            self.etc_binning.addItem(f"{b} x {b}", b)
        self.etc_binning.setCurrentIndex(2)

        self.etc_snr = self._dspin(1.0, 10000.0, 100.0, 1)
        self.etc_snr.setSingleStep(10.0)
        self.etc_snr.setToolTip("Desired stacked signal-to-noise ratio.")

        self.etc_use_peak_counts = QCheckBox("Use")
        self.etc_use_peak_counts.setChecked(True)
        self.etc_use_peak_counts.setToolTip(
            "Use a preferred peak-pixel level for each subexposure. The value "
            "is detector ADU above bias; the S/N goal still determines how "
            "many frames are required."
        )
        self.etc_peak_counts = self._dspin(100.0, 1.0e9, 40000.0, 0, " ADU")
        self.etc_peak_counts.setSingleStep(1000.0)
        self.etc_peak_counts.setToolTip(
            "Preferred peak-pixel counts per subexposure, above bias. "
            "40,000 ADU is a conservative RHO starting point; the configured "
            "ADC maximum and full-well limit still cap each subexposure."
        )
        self.etc_use_peak_counts.toggled.connect(self._sync_peak_counts_control)

        peak_counts_widget = QWidget()
        peak_counts_layout = QHBoxLayout(peak_counts_widget)
        peak_counts_layout.setContentsMargins(0, 0, 0, 0)
        peak_counts_layout.setSpacing(8)
        peak_counts_layout.addWidget(self.etc_use_peak_counts)
        peak_counts_layout.addWidget(self.etc_peak_counts)
        peak_counts_layout.addStretch(1)

        self.etc_target_selector = QComboBox()
        self.etc_target_selector.setMinimumContentsLength(18)
        self.etc_target_selector.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.etc_target_selector.setToolTip(
            "Optional shortcut: choose a planned target, or leave this on "
            "Manual / unplanned target and enter any object below."
        )
        self.etc_target_selector.currentIndexChanged.connect(
            self._on_planner_target_changed
        )

        target_grid.addWidget(QLabel("Planner target (optional):"), 0, 0)
        target_grid.addWidget(self.etc_target_selector, 0, 1, 1, 3)
        self.etc_btn_lookup_mag = QPushButton("Look Up V")
        self.etc_btn_lookup_mag.setToolTip(
            "Query SIMBAD for Johnson V photometry. Planning itself does not require this lookup."
        )
        self.etc_btn_lookup_mag.clicked.connect(self._lookup_target_vmag)
        style_toolbar_button(self.etc_btn_lookup_mag)

        target_name_row = QWidget()
        target_name_l = QHBoxLayout(target_name_row)
        target_name_l.setContentsMargins(0, 0, 0, 0)
        target_name_l.setSpacing(8)
        target_name_l.addWidget(self.etc_target_name, 1)
        target_name_l.addWidget(self.etc_btn_lookup_mag)

        target_grid.addWidget(QLabel("Target name:"), 1, 0)
        target_grid.addWidget(target_name_row, 1, 1, 1, 3)

        target_grid.addWidget(QLabel("Magnitude:"), 2, 0)
        target_grid.addWidget(self.etc_ref_mag, 2, 1)
        target_grid.addWidget(QLabel("Input band:"), 2, 2)
        target_grid.addWidget(self.etc_ref_band, 2, 3)

        target_grid.addWidget(QLabel("Binning:"), 3, 0)
        target_grid.addWidget(self.etc_binning, 3, 1)
        target_grid.addWidget(QLabel("Source geometry:"), 3, 2)
        target_grid.addWidget(self.etc_source_geometry, 3, 3)

        self.etc_lbl_extended_input = QLabel("Extended input:")
        target_grid.addWidget(self.etc_lbl_extended_input, 4, 0)
        target_grid.addWidget(self.etc_extended_input, 4, 1, 1, 3)

        area_row = QWidget()
        area_l = QHBoxLayout(area_row)
        area_l.setContentsMargins(0, 0, 0, 0)
        area_l.setSpacing(8)
        area_l.addWidget(QLabel("Area"))
        area_l.addWidget(self.etc_surface_area)
        area_l.addSpacing(8)
        area_l.addWidget(QLabel("Major"))
        area_l.addWidget(self.etc_major_axis)
        area_l.addWidget(QLabel("Minor"))
        area_l.addWidget(self.etc_minor_axis)
        self.etc_lbl_extended_aperture = QLabel("Extended aperture:")
        self.etc_area_row = area_row
        target_grid.addWidget(self.etc_lbl_extended_aperture, 5, 0)
        target_grid.addWidget(self.etc_area_row, 5, 1, 1, 3)

        peak_sb_row = QWidget()
        peak_sb_l = QHBoxLayout(peak_sb_row)
        peak_sb_l.setContentsMargins(0, 0, 0, 0)
        peak_sb_l.setSpacing(8)
        peak_sb_l.addWidget(self.etc_use_peak_surface)
        peak_sb_l.addWidget(self.etc_peak_surface_mag)
        peak_sb_l.addStretch(1)
        self.etc_lbl_brightest_region = QLabel("Brightest region:")
        self.etc_peak_sb_row = peak_sb_row
        target_grid.addWidget(self.etc_lbl_brightest_region, 6, 0)
        target_grid.addWidget(self.etc_peak_sb_row, 6, 1, 1, 3)

        color_row = QWidget()
        color_l = QHBoxLayout(color_row)
        color_l.setContentsMargins(0, 0, 0, 0)
        color_l.setSpacing(8)
        color_l.addWidget(self.etc_use_color)
        color_l.addWidget(self.etc_color_mag)
        color_l.addWidget(self.etc_color_band, 1)
        target_grid.addWidget(QLabel("Color constraint:"), 7, 0)
        target_grid.addWidget(color_row, 7, 1, 1, 3)

        target_grid.addWidget(QLabel("Desired S/N:"), 8, 0)
        target_grid.addWidget(self.etc_snr, 8, 1)
        target_grid.addWidget(QLabel("Peak-count target:"), 8, 2)
        target_grid.addWidget(peak_counts_widget, 8, 3)
        target_grid.setColumnStretch(1, 1)
        target_grid.setColumnStretch(3, 2)
        # Two-column form fits the left half of the desktop workspace.
        # Reflow the existing controls instead of duplicating input state.
        entries = []
        for row in range(9):
            for col in (0, 2):
                label_item = target_grid.itemAtPosition(row, col)
                field_item = target_grid.itemAtPosition(row, col + 1)
                if label_item is None or field_item is None:
                    continue
                label, field = label_item.widget(), field_item.widget()
                if isinstance(label, QLabel) and field is not None:
                    entries.append((label, field))
        for label, field in entries:
            target_grid.removeWidget(label)
            target_grid.removeWidget(field)
        for row, (label, field) in enumerate(entries):
            target_grid.addWidget(label, row, 0)
            target_grid.addWidget(field, row, 1)
        target_grid.setColumnStretch(1, 1)
        target_grid.setColumnStretch(3, 0)
        # A narrow left pane must not force the whole window to grow.
        area_l.setDirection(QVBoxLayout.TopToBottom)
        color_l.setDirection(QVBoxLayout.TopToBottom)
        peak_sb_l.setDirection(QVBoxLayout.TopToBottom)
        input_l.addWidget(target_box)
        self.epoch = QComboBox()
        self.epoch.setToolTip("Uses the selected planner target and applied local observing night.")
        self.sync_night()
        target_grid.addWidget(QLabel("Observing time"), len(entries), 0)
        target_grid.addWidget(self.epoch, len(entries), 1)
        self.width_mode = QComboBox()
        self.width_mode.addItems(["Use mode FWHM", "Measured (arcsec)", "Measured (binned pixels)"])
        self.width_input = self._dspin(.01, 500, 10.6, 3)
        self.width_input.setEnabled(False)
        self.width_mode.currentIndexChanged.connect(lambda index: self.width_input.setEnabled(index > 0))
        width_row = QHBoxLayout()
        width_row.addWidget(self.width_mode)
        width_row.addWidget(self.width_input)
        target_grid.addWidget(QLabel("Image width"), len(entries)+1, 0)
        target_grid.addLayout(width_row, len(entries)+1, 1)

        self.etc_tabs = QTabWidget()
        self.etc_tabs.addTab(self._build_simple_page(), "Quick")
        self.etc_tabs.addTab(self._build_advanced_page(), "Advanced")
        self.etc_tabs.setMinimumHeight(240)
        input_l.addWidget(self.etc_tabs, 1)

        result_box = QGroupBox("Estimated Exposure Plan")
        result_l = QVBoxLayout(result_box)
        result_l.setContentsMargins(8, 8, 8, 8)
        result_l.setSpacing(6)

        result_tools = QHBoxLayout()
        self.etc_summary = QLabel("")
        self.etc_summary.setWordWrap(True)
        self.etc_show_technical = QCheckBox("Show technical columns")
        self.etc_show_technical.toggled.connect(self._set_technical_columns)
        result_l.addWidget(self.etc_summary)
        result_tools.addWidget(self.etc_show_technical)
        result_tools.addStretch(1)
        result_l.addLayout(result_tools)

        self.etc_highlights = QLabel("")
        self.etc_highlights.setWordWrap(True)
        self.etc_highlights.setStyleSheet(
            "font-weight:600; color:#eef2f7; padding:6px; "
            "background:#20242b; border:1px solid #343a46; border-radius:6px;"
        )
        result_l.addWidget(self.etc_highlights)

        self.etc_table = QTableWidget(0, 17)
        self.etc_table.setMinimumHeight(135)
        self.etc_table.verticalHeader().hide()
        self.etc_table.setHorizontalHeaderLabels([
            "Filter", "Bandpass", "Est. mag (AB)", "Source rate", "Sky rate",
            "Total time", "Sequence", "Raw peak",
            "Safe time", "Notes", "Net peak", "Background", "Safe margin", "Sky model",
            "Good total", "Typical total", "Poor total",
        ])
        self.etc_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.etc_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.etc_table.setAlternatingRowColors(True)
        self.etc_table.setWordWrap(True)
        self.etc_table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        hdr = self.etc_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        for col in range(1, 17):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(9, QHeaderView.Interactive)
        self.etc_table.setColumnWidth(9, 205)
        hdr.moveSection(9, 16)
        self.detail = QLabel("Select a filter for counts and observing scenarios.")
        self.detail.setWordWrap(True)
        self.etc_table.currentCellChanged.connect(self._show_detail)
        result_l.addWidget(self.etc_table, 1)
        result_l.addWidget(self.detail)
        self.etc_btn_calculate = QPushButton("Calculate")
        self.etc_btn_calculate.setIcon(std_icon(self, "SP_MediaPlay"))
        self.etc_btn_calculate.clicked.connect(self.calculate)
        style_primary_button(self.etc_btn_calculate)

        self.etc_btn_copy = QPushButton("Copy Results")
        self.etc_btn_copy.setIcon(std_icon(self, "SP_DialogSaveButton"))
        self.etc_btn_copy.clicked.connect(self.copy_results)

        result_tools.addWidget(self.etc_btn_copy)
        input_panel = QWidget()
        input_panel_l = QVBoxLayout(input_panel)
        input_panel_l.setContentsMargins(0, 0, 0, 0)
        input_panel_l.addWidget(self._scrollable(inputs), 1)
        tools.addWidget(self.etc_btn_calculate)
        input_panel.setMinimumWidth(440)
        input_panel.setMinimumHeight(350)
        result_box.setMinimumHeight(370)
        self.etc_workspace = AdaptiveWorkspace(input_panel, result_box,
                                               threshold=1040, wide_height=420, compact_height=1080)
        self.etc_splitter = self.etc_workspace.splitter
        back = QPushButton("Inputs ↑")
        back.clicked.connect(lambda: self.etc_workspace.verticalScrollBar().setValue(0))
        tools.insertWidget(2, back)
        self.etc_workspace.verticalScrollBar().rangeChanged.connect(lambda low, high: back.setVisible(high > low))
        back.hide()
        root.addWidget(self.etc_workspace, 1)
        if not embedded:
            close_btn = QPushButton("Close")
            close_btn.clicked.connect(self.close)
            root.addWidget(close_btn, alignment=Qt.AlignRight)

        self.refresh_planner_targets(
            preferred_row=getattr(self.parent_window, "_selected_row", None)
        )
        self.set_target(target_name, target_vmag)
        self._sync_profile_controls()
        self.etc_binning.currentIndexChanged.connect(self._sync_profile_controls)
        self._apply_limits()
        self.etc_profile.currentIndexChanged.connect(lambda: self._apply_limits() if self.etc_profile.currentData() == "rho" else None)
        self._sync_spectrum_controls()
        self._sync_optional_color_controls()
        self._sync_source_geometry_controls()
        self._sync_peak_counts_control()
        self._set_technical_columns(False)
        for control in inputs.findChildren(QDoubleSpinBox):
            control.valueChanged.connect(self._mark_results_stale)
        for control in inputs.findChildren(QComboBox):
            if control is not self.etc_target_selector:
                control.currentIndexChanged.connect(self._mark_results_stale)
        for control in inputs.findChildren(QCheckBox):
            control.toggled.connect(self._mark_results_stale)
        self.etc_target_name.textChanged.connect(self._mark_results_stale)
        self.etc_tabs.currentChanged.connect(self._mark_results_stale)
        self.etc_target_selector.currentIndexChanged.connect(self._mark_results_stale)
        configure_interactive_widgets(self)
        if self._embedded:
            for button in self.findChildren(QPushButton):
                button.setAutoDefault(False)
                button.setDefault(False)
        if self._magnitude_is_user_valid:
            self.calculate()
        else:
            self._show_magnitude_required()

    def _mark_results_stale(self, *_):
        if self._results:
            self._results = []
            self.etc_table.setRowCount(0)
            self.detail.clear()
            self.etc_summary.setText("Inputs changed. Calculate to refresh the exposure plan.")
            self.etc_highlights.setText("No current exposure results.")
            self.etc_btn_copy.setEnabled(False)

    def _size_for_available_screen(self, parent):
        fit_window_to_screen(self, 1080, 760, min_w=680, min_h=500)

    def _populate_reference_bands(self):
        self._populate_reference_bands_into(self.etc_ref_band)

    @staticmethod
    def _populate_reference_bands_into(combo: QComboBox):
        first_group = True
        for _family, band_specs in core.reference_magnitude_band_groups():
            if not first_group:
                combo.insertSeparator(combo.count())
            first_group = False
            for spec in band_specs:
                combo.addItem(spec.display_name, spec.key)

    @staticmethod
    def _scrollable(widget: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(widget)
        return scroll

    def _build_simple_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        box = QGroupBox("Quick Observing Choices")
        form = QFormLayout(box)
        form.setVerticalSpacing(8)

        self.etc_source_type = QComboBox()
        self.etc_source_type.addItem("Stellar / blackbody-like continuum", "star")
        self.etc_source_type.addItem("Flat continuum / galaxy / nebula", "nebula")

        self.etc_conditions = QComboBox()
        for key in CONDITIONS:
            label = key.title()
            self.etc_conditions.addItem(label, key)
        self.etc_conditions.setCurrentIndex(1)

        form.addRow("Spectrum / object type:", self.etc_source_type)
        form.addRow("Conditions:", self.etc_conditions)

        note = QLabel(
            "Quick mode supplies the RHO telescope/camera values, airmass, "
            "measured image width, and safe broadband/narrowband subexposure "
            "limits. Set the desired S/N and optional peak-count target above."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#aeb7c4;")
        form.addRow(note)
        layout.addWidget(box)
        layout.addStretch(1)
        return self._scrollable(page)

    def _build_advanced_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        advanced_tabs = QTabWidget()
        layout.addWidget(advanced_tabs, 1)

        inst_box = QGroupBox("Instrument Profile")
        inst_form = QFormLayout(inst_box)
        inst_form.setVerticalSpacing(7)

        self.etc_profile = QComboBox()
        self.etc_profile.addItem("RHO 14-inch + STF-8300M", "rho")
        self.etc_profile.addItem("Custom telescope / camera", "custom")
        self.etc_profile.currentIndexChanged.connect(self._sync_profile_controls)

        d = self._defaults(self.etc_binning.currentData())
        self.etc_aperture = self._dspin(0.05, 20.0, d["aperture_m"], 3, " m")
        self.etc_obstruction = self._dspin(0.0, 90.0, d["obstruction_pct"], 1, " %")
        self.etc_throughput = self._dspin(0.1, 100.0, d["throughput_pct"], 1, " %")
        self.etc_physical_pixel_scale = self._dspin(
            0.01, 10.0, d["physical_pixel_scale_arcsec"], 3, " arcsec/physical pix")
        self.etc_read_noise = self._dspin(0.0, 100.0, d["read_noise_e"], 2, " e-/read")
        self.etc_gain = self._dspin(0.001, 100.0, d["gain_e_per_adu"], 4, " e-/ADU")
        self.etc_adc_max = self._dspin(255.0, 1.0e9, d["adc_max_adu"], 0, " ADU")
        self.etc_dark = self._dspin(
            0.0, 100.0, d["dark_current_e_s_physical_pix"], 4, " e-/s/physical pix")
        self.etc_full_well = self._dspin(1000.0, 1.0e7, d["full_well_e"], 0, " e-")
        self.etc_well_fraction = self._dspin(
            10.0, 100.0, d["well_fraction_pct"], 1, " %")

        inst_form.addRow("Profile:", self.etc_profile)
        inst_form.addRow("Clear aperture:", self.etc_aperture)
        self.etc_obstruction.setToolTip(
            "Diameter obstruction as a percent of clear aperture. The RHO preset "
            "remains 0% until the installed 14-inch telescope is measured or verified."
        )
        inst_form.addRow("Central obstruction (diameter):", self.etc_obstruction)
        inst_form.addRow("Base system efficiency:", self.etc_throughput)
        inst_form.addRow("1x1 plate scale:", self.etc_physical_pixel_scale)
        inst_form.addRow("Read noise:", self.etc_read_noise)
        inst_form.addRow("Camera gain:", self.etc_gain)
        inst_form.addRow("ADC maximum:", self.etc_adc_max)
        inst_form.addRow("Dark current:", self.etc_dark)
        inst_form.addRow("Full well:", self.etc_full_well)
        inst_form.addRow("Use well up to:", self.etc_well_fraction)
        advanced_tabs.addTab(self._scrollable(inst_box), "Instrument")

        obs_box = QGroupBox("Exact Observing Assumptions")
        obs_form = QFormLayout(obs_box)
        obs_form.setVerticalSpacing(7)

        self.etc_airmass = self._dspin(1.0, 5.0, 1.30, 2)
        self.etc_seeing = self._dspin(0.2, 60.0, 10.3, 2, " arcsec")
        self.etc_ap_radius = self._dspin(0.5, 5.0, 1.5, 2, " x FWHM")
        self.etc_max_broadband_sub = self._dspin(0.01, 86400.0, 300.0, 2, " s")
        self.etc_max_narrowband_sub = self._dspin(0.01, 86400.0, 900.0, 2, " s")
        self.etc_min_exp = self._dspin(
            0.001, 60.0, d["minimum_exposure_s"], 3, " s")

        obs_form.addRow("Airmass:", self.etc_airmass)
        obs_form.addRow("Measured stellar FWHM:", self.etc_seeing)
        obs_form.addRow("Photometry aperture radius:", self.etc_ap_radius)
        obs_form.addRow("Maximum broadband subexposure:", self.etc_max_broadband_sub)
        obs_form.addRow("Maximum narrowband subexposure:", self.etc_max_narrowband_sub)
        obs_form.addRow("Minimum practical exposure:", self.etc_min_exp)
        advanced_tabs.addTab(self._scrollable(obs_box), "Observing")

        source_box = QGroupBox("Spectral and Emission-Line Assumptions")
        source_form = QFormLayout(source_box)
        source_form.setVerticalSpacing(7)

        self.etc_spectrum = QComboBox()
        self.etc_spectrum.addItem("Stellar blackbody color", "blackbody")
        self.etc_spectrum.addItem("Flat spectrum (constant f_nu)", "flat_fnu")
        self.etc_spectrum.currentIndexChanged.connect(self._sync_spectrum_controls)
        self.etc_temperature = self._dspin(1000.0, 50000.0, 5800.0, 0, " K")

        source_form.addRow("Continuum model:", self.etc_spectrum)
        source_form.addRow("Effective temperature:", self.etc_temperature)

        self.etc_line_flux_mode = QComboBox()
        self.etc_line_flux_mode.addItem("Integrated aperture flux", "integrated")
        self.etc_line_flux_mode.addItem("Surface flux per arcsec²", "surface")
        self.etc_line_flux_mode.addItem("Surface brightness in Rayleighs", "rayleigh")
        self.etc_line_flux_mode.currentIndexChanged.connect(
            self._sync_line_flux_controls
        )
        source_form.addRow("Emission-line input:", self.etc_line_flux_mode)

        self.etc_peak_line_factor = self._dspin(1.0, 1.0e4, 1.0, 2, " x mean")
        self.etc_peak_line_factor.setToolTip(
            "For extended sources, optional concentration of the brightest line-emitting "
            "knot relative to the mean line surface brightness."
        )
        source_form.addRow("Peak line concentration:", self.etc_peak_line_factor)

        self.etc_line_note = QLabel(
            "Optional H-alpha/H-beta/[O III]/[S II] integrated fluxes in "
            "10^-14 erg s^-1 cm^-2. Leave zero for continuum-only."
        )
        line_note = self.etc_line_note
        line_note.setWordWrap(True)
        source_form.addRow(line_note)

        self.etc_line_flux = {}
        for filt in ("H-alpha", "H-beta", "OIII", "SII"):
            spin = self._dspin(0.0, 1.0e9, 0.0, 4, " x10^-14")
            self.etc_line_flux[filt] = spin
            source_form.addRow(f"{filt} line flux:", spin)
        advanced_tabs.addTab(self._scrollable(source_box), "Spectrum / Lines")
        self._sync_line_flux_controls()
        return page

    @staticmethod
    def _dspin(lo, hi, value, decimals=2, suffix="") -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(float(lo), float(hi))
        spin.setDecimals(int(decimals))
        spin.setValue(float(value))
        if suffix:
            spin.setSuffix(str(suffix))
        spin.setKeyboardTracking(False)
        return spin

    @staticmethod
    def _finite_float(value):
        try:
            x = float(value)
            return x if np.isfinite(x) else None
        except Exception:
            return None

    @staticmethod
    def _fmt_seconds(value: float) -> str:
        try:
            x = float(value)
        except Exception:
            return "—"
        if not np.isfinite(x):
            return "—"
        if x < 0.01:
            return f"{x:.3e} s"
        if x < 10.0:
            return f"{x:.3f} s"
        if x < 120.0:
            return f"{x:.1f} s"
        if x < 7200.0:
            return f"{x/60.0:.1f} min"
        return f"{x/3600.0:.2f} hr"

    @staticmethod
    def _fmt_rate(value: float) -> str:
        try:
            x = float(value)
        except Exception:
            return "—"
        if not np.isfinite(x):
            return "—"
        if abs(x) >= 1.0e4 or (0.0 < abs(x) < 0.01):
            return f"{x:.3e} e-/s"
        return f"{x:.2f} e-/s"

    @staticmethod
    def _fmt_counts(value: float) -> str:
        try:
            x = float(value)
        except Exception:
            return "—"
        if not np.isfinite(x):
            return "—"
        return f"{x:,.0f} ADU"

    def _set_reference_band(self, band_name: str):
        self._set_reference_band_on(self.etc_ref_band, band_name)

    @staticmethod
    def _set_reference_band_on(combo: QComboBox, band_name: str):
        try:
            canonical = core.get_reference_magnitude_band(band_name).key
        except Exception:
            canonical = "Johnson V"
        idx = combo.findData(canonical)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _sync_optional_color_controls(self):
        enabled = bool(self.etc_use_color.isChecked())
        self.etc_color_mag.setEnabled(enabled)
        self.etc_color_band.setEnabled(enabled)
        self.etc_color_mag.setVisible(enabled)
        self.etc_color_band.setVisible(enabled)

    def _sync_source_geometry_controls(self):
        extended = self.etc_source_geometry.currentData() == "extended"
        input_mode = str(self.etc_extended_input.currentData() or "surface")
        surface_mode = extended and input_mode == "surface"
        integrated_mode = extended and input_mode == "integrated"

        # Hide irrelevant extended-source rows entirely for compact/point sources.
        if hasattr(self, "etc_lbl_extended_input"):
            self.etc_lbl_extended_input.setVisible(extended)
            self.etc_extended_input.setVisible(extended)
            self.etc_lbl_extended_aperture.setVisible(extended)
            self.etc_area_row.setVisible(extended)
            self.etc_lbl_brightest_region.setVisible(extended)
            self.etc_peak_sb_row.setVisible(extended)

        self.etc_extended_input.setEnabled(extended)
        self.etc_surface_area.setEnabled(surface_mode)
        self.etc_major_axis.setEnabled(integrated_mode)
        self.etc_minor_axis.setEnabled(integrated_mode)
        self.etc_use_peak_surface.setEnabled(extended)
        if hasattr(self, "etc_peak_line_factor"):
            self.etc_peak_line_factor.setEnabled(extended)
        self.etc_peak_surface_mag.setEnabled(
            extended and self.etc_use_peak_surface.isChecked()
        )
        if surface_mode:
            self.etc_ref_mag.setSuffix(" mag/arcsec²")
            self.etc_ref_mag.setToolTip("Mean surface brightness in the selected input band.")
            self.etc_color_mag.setSuffix(" mag/arcsec²")
        else:
            self.etc_ref_mag.setSuffix(" mag")
            self.etc_ref_mag.setToolTip("Integrated/catalog magnitude in the selected input band.")
            self.etc_color_mag.setSuffix(" mag")
        if not extended:
            self.etc_use_peak_surface.setChecked(False)

    def _sync_profile_controls(self):
        if not hasattr(self, "etc_profile"):
            return
        is_custom = self.etc_profile.currentData() == "custom"
        fields = (
            self.etc_aperture, self.etc_obstruction, self.etc_throughput,
            self.etc_physical_pixel_scale, self.etc_read_noise, self.etc_gain,
            self.etc_adc_max, self.etc_dark, self.etc_full_well, self.etc_well_fraction,
        )
        if not is_custom:
            d = self._defaults(self.etc_binning.currentData())
            values = (
                d["aperture_m"], d["obstruction_pct"], d["throughput_pct"],
                d["physical_pixel_scale_arcsec"], d["read_noise_e"],
                d["gain_e_per_adu"], d["adc_max_adu"], d["dark_current_e_s_physical_pix"],
                d["full_well_e"], d["well_fraction_pct"],
            )
            for field, value in zip(fields, values):
                field.setValue(float(value))
        for field in fields:
            field.setEnabled(is_custom or field is self.etc_obstruction)

    def _sync_spectrum_controls(self):
        if hasattr(self, "etc_temperature"):
            self.etc_temperature.setEnabled(
                self.etc_spectrum.currentData() == "blackbody")

    def _sync_line_flux_controls(self):
        if not hasattr(self, "etc_line_flux_mode") or not hasattr(self, "etc_line_flux"):
            return
        mode = str(self.etc_line_flux_mode.currentData() or "integrated")
        if mode == "rayleigh":
            suffix = " R"
            note = (
                "Optional emission-line surface brightness in Rayleighs. "
                "Values are converted to cgs using each line wavelength."
            )
        elif mode == "surface":
            suffix = " x10^-14 /arcsec²"
            note = (
                "Optional line surface flux in 10^-14 erg s^-1 cm^-2 arcsec^-2."
            )
        else:
            suffix = " x10^-14"
            note = (
                "Optional integrated line flux in 10^-14 erg s^-1 cm^-2 "
                "within the measurement aperture."
            )
        for spin in self.etc_line_flux.values():
            spin.setSuffix(suffix)
        if hasattr(self, "etc_line_note"):
            self.etc_line_note.setText(note)

    def _sync_peak_counts_control(self):
        if hasattr(self, "etc_peak_counts") and hasattr(self, "etc_use_peak_counts"):
            self.etc_peak_counts.setEnabled(self.etc_use_peak_counts.isChecked())

    def _set_technical_columns(self, shown: bool):
        for col in self.TECHNICAL_COLUMNS:
            self.etc_table.setColumnHidden(col, not bool(shown))

    @staticmethod
    def _plan_row_key(row) -> tuple[str, str, str]:
        if row is None:
            return ("", "", "")
        return (
            str(getattr(row, "name", "") or "").strip(),
            str(getattr(row, "ra", "") or "").strip(),
            str(getattr(row, "dec", "") or "").strip(),
        )

    def _lookup_target_vmag(self):
        name = self.etc_target_name.text().strip()
        if not name:
            QMessageBox.information(
                self, "Target required", "Enter or select a named target first."
            )
            return

        self.etc_btn_lookup_mag.setEnabled(False)
        self.etc_btn_lookup_mag.setText("Looking up…")
        self._photometry_revision += 1
        revision = self._photometry_revision
        worker = PhotometryWorker(name)
        self._photometry_workers.add(worker)

        def _finish(value):
            try:
                if getattr(self, "_closing_after_work", False) or self.etc_target_name.text().strip() != name or revision != self._photometry_revision:
                    return
                mag = self._finite_float(value)
                if mag is None:
                    QMessageBox.information(
                        self,
                        "V magnitude unavailable",
                        f"No usable Johnson V magnitude was returned for {name}. "
                        "Enter a catalogue magnitude manually and select its band.",
                    )
                    return
                self._updating_target_fields = True
                try:
                    self.etc_ref_mag.setValue(mag)
                    self._set_reference_band("Johnson V")
                    self._magnitude_is_user_valid = True
                    self._manual_photometry = True
                finally:
                    self._updating_target_fields = False
                self.etc_summary.setText(
                    f"Loaded Johnson V = {mag:.3f} mag for {name}. "
                    "Press Calculate."
                )
            finally:
                self.etc_btn_lookup_mag.setEnabled(True)
                self.etc_btn_lookup_mag.setText("Look Up V")

        def _fail(message):
            self.etc_btn_lookup_mag.setEnabled(True)
            self.etc_btn_lookup_mag.setText("Look Up V")
            if revision == self._photometry_revision and not getattr(self, "_closing_after_work", False):
                QMessageBox.warning(self, "Photometry lookup failed", message)

        def _cleanup():
            self._photometry_workers.discard(worker)
            worker.deleteLater()

        worker.completed.connect(_finish)
        worker.finished.connect(lambda *_: _cleanup())
        worker.failed.connect(_fail)
        worker.start()

    def _on_manual_magnitude_changed(self, _value):
        if not self._updating_target_fields:
            self._magnitude_is_user_valid = _value > self.etc_ref_mag.minimum()
        self._mark_photometry_override()

    def _mark_photometry_override(self):
        # A manually supplied magnitude does not change a planned sky position.
        if not self._updating_target_fields:
            self._manual_photometry = True
            self._photometry_revision += 1

    def _show_magnitude_required(self):
        self._results = []
        self.etc_table.setRowCount(0)
        self.detail.clear()
        self.etc_summary.setText(
            "Enter a catalogue magnitude and choose its input band to calculate exposures."
        )
        if hasattr(self, "etc_highlights"):
            self.etc_highlights.setText("Exposure results will appear here.")
        self.etc_btn_copy.setEnabled(False)

    def _mark_manual_target(self):
        if self._updating_target_fields or not hasattr(self, "etc_target_selector"):
            return
        if self.etc_target_selector.count() <= 0:
            return
        self._photometry_revision += 1
        blocker = QSignalBlocker(self.etc_target_selector)
        try:
            self.etc_target_selector.setCurrentIndex(0)
        finally:
            del blocker
        self.epoch.setCurrentIndex(0)
        self.etc_target_selector.setToolTip(
            "Manual / unplanned target mode. Enter any object name, magnitude, and band."
        )

    def _validate_optional_color(self):
        if not self.etc_use_color.isChecked():
            return
        primary = str(self.etc_ref_band.currentData() or "")
        secondary = str(self.etc_color_band.currentData() or "")
        if primary == secondary:
            raise ValueError(
                "The optional color constraint must use a different second photometric band."
            )

    def refresh_planner_targets(self, preferred_row=None):
        if not hasattr(self, "etc_target_selector"):
            return

        plan = list(getattr(self.parent_window, "plan", []) or [])
        current_key = self.etc_target_selector.currentData()
        preferred_key = self._plan_row_key(preferred_row) if preferred_row is not None else None
        desired_key = preferred_key or current_key
        selected_row = None

        blocker = QSignalBlocker(self.etc_target_selector)
        try:
            self.etc_target_selector.clear()
            self.etc_target_selector.setEnabled(True)
            self.etc_target_selector.addItem("Manual / unplanned target", None)

            if not plan:
                self.etc_target_selector.setCurrentIndex(0)
                self.etc_target_selector.setToolTip(
                    "No planner target is required. Enter any target manually below."
                )
                if current_key is not None:
                    self._mark_results_stale()
                return

            selected_combo_index = 0
            for plan_index, row in enumerate(plan):
                name = str(getattr(row, "name", "") or "").strip()
                if not name:
                    name = "Unnamed Target"

                mag = self._finite_float(getattr(row, "vmag", None))
                mag_text = f"V={mag:.2f}" if mag is not None else "V unavailable"
                display = f"{plan_index + 1}. {name}  ({mag_text})"
                key = self._plan_row_key(row)
                self.etc_target_selector.addItem(display, key)
                self.etc_target_selector.setItemData(
                    self.etc_target_selector.count() - 1,
                    f"RA {getattr(row, 'ra', '—')}  |  Dec {getattr(row, 'dec', '—')}",
                    Qt.ToolTipRole,
                )
                if desired_key and key == desired_key:
                    selected_combo_index = self.etc_target_selector.count() - 1
                    selected_row = row

            if selected_row is None and desired_key:
                # Coordinates may have been resolved since the last plan. Only
                # reuse a unique name match; never guess between duplicates.
                matches = [(i, row) for i, row in enumerate(plan) if self._plan_row_key(row)[0] == desired_key[0]]
                if len(matches) == 1:
                    selected_combo_index, selected_row = matches[0][0] + 1, matches[0][1]
            self.etc_target_selector.setCurrentIndex(selected_combo_index)
        finally:
            del blocker
        if selected_row is None and current_key is not None:
            self._mark_results_stale()
        if selected_row is not None and not (self._manual_photometry and current_key == desired_key):
            mag = self._finite_float(selected_row.vmag)
            if (self.etc_target_name.text() != selected_row.name or
                (mag is not None and (not self._magnitude_is_user_valid or abs(self.etc_ref_mag.value()-mag) > .0005)) or
                (mag is None and self._magnitude_is_user_valid)):
                self.set_target(selected_row.name, selected_row.vmag, planner_row=selected_row)

    def _row_for_selector_key(self, key):
        if not key:
            return None
        for row in list(getattr(self.parent_window, "plan", []) or []):
            if self._plan_row_key(row) == tuple(key):
                return row
        return None

    def _select_planner_target(self, row=None, name: str = ""):
        if not hasattr(self, "etc_target_selector") or not self.etc_target_selector.isEnabled():
            return

        desired = self._plan_row_key(row) if row is not None else None
        if desired is None and name:
            for candidate in list(getattr(self.parent_window, "plan", []) or []):
                if str(getattr(candidate, "name", "") or "").strip() == str(name).strip():
                    desired = self._plan_row_key(candidate)
                    break
        if desired is None:
            return

        for i in range(self.etc_target_selector.count()):
            if self.etc_target_selector.itemData(i) == desired:
                blocker = QSignalBlocker(self.etc_target_selector)
                try:
                    self.etc_target_selector.setCurrentIndex(i)
                finally:
                    del blocker
                return

    def _on_planner_target_changed(self, _index: int):
        key = self.etc_target_selector.currentData()
        row = self._row_for_selector_key(key)
        if row is None:
            self.epoch.setCurrentIndex(0)
            self.etc_target_selector.setToolTip(
                "Manual / unplanned target mode. Enter any object name, magnitude, and band."
            )
            return

        self.set_target(row.name, row.vmag, planner_row=row)
        if self._finite_float(row.vmag) is None:
            msg = (
                f"{row.name} has no usable planner V magnitude. Enter a "
                "catalogue magnitude and choose its input band manually."
            )
            self.etc_target_selector.setToolTip(msg)
            if self.parent_window is not None:
                self.parent_window.statusBar().showMessage(msg, 5000)
        else:
            self.etc_target_selector.setToolTip(
                "Choose any target currently listed in the observing planner."
            )

    def set_target(self, name: str = "", vmag=None, planner_row=None):
        self._photometry_revision += 1
        self._manual_photometry = False
        self._mark_results_stale()
        self._updating_target_fields = True
        try:
            if name or planner_row is not None:
                self.etc_target_name.setText(str(name))
            mag = self._finite_float(vmag)
            if mag is not None:
                self.etc_ref_mag.setValue(mag)
                self._set_reference_band("Johnson V")
                self._magnitude_is_user_valid = True
            elif planner_row is not None:
                self._magnitude_is_user_valid = False
                self.etc_ref_mag.setValue(self.etc_ref_mag.minimum())
                self._show_magnitude_required()
            self._select_planner_target(row=planner_row, name=name)
        finally:
            self._updating_target_fields = False

    def _simple_values(self):
        cond_key = str(self.etc_conditions.currentData() or "typical")
        fwhm, airmass = self.profile[cond_key+"Width"], self.profile[cond_key+"Air"]
        source_type = str(self.etc_source_type.currentData() or "star")
        return source_type, float(self.etc_snr.value()), float(fwhm), float(airmass)

    def _build_calculation_inputs(self):
        if not self._magnitude_is_user_valid:
            raise ValueError(
                "No usable target magnitude is available. Enter a catalogue magnitude "
                "and choose the corresponding input band."
            )
        binning = int(self.etc_binning.currentData() or 1)
        simple_mode = self.etc_tabs.currentIndex() == 0

        if simple_mode:
            source_type, snr, seeing, airmass = self._simple_values()
            d = self._defaults(self.etc_binning.currentData())
            aperture_m = d["aperture_m"]
            obstruction = d["obstruction_pct"] / 100.0
            throughput = d["throughput_pct"] / 100.0
            physical_scale = d["physical_pixel_scale_arcsec"]
            read_noise = d["read_noise_e"]
            gain = d["gain_e_per_adu"]
            adc_max = d["adc_max_adu"]
            dark_physical = d["dark_current_e_s_physical_pix"]
            full_well = d["full_well_e"]
            well_fraction = d["well_fraction_pct"] / 100.0
            min_exp = d["minimum_exposure_s"]
            ap_radius = 1.5
            max_broadband = self.profile["broad"]
            max_narrowband = self.profile["narrow"]
            spectrum_model = "blackbody" if source_type == "star" else "flat_fnu"
            temperature = 5800.0
            line_fluxes = {name: 0.0 for name in ("H-alpha", "H-beta", "OIII", "SII")}
            line_surface_fluxes = {name: 0.0 for name in line_fluxes}
            mode_desc = (
                f"Quick mode · {self.etc_conditions.currentText()} conditions · "
                f"{binning}x{binning}"
            )
        else:
            aperture_m = float(self.etc_aperture.value())
            obstruction = float(self.etc_obstruction.value()) / 100.0
            throughput = float(self.etc_throughput.value()) / 100.0
            physical_scale = float(self.etc_physical_pixel_scale.value())
            read_noise = float(self.etc_read_noise.value())
            gain = float(self.etc_gain.value())
            adc_max = float(self.etc_adc_max.value())
            dark_physical = float(self.etc_dark.value())
            full_well = float(self.etc_full_well.value())
            well_fraction = float(self.etc_well_fraction.value()) / 100.0
            min_exp = float(self.etc_min_exp.value())
            snr = float(self.etc_snr.value())
            airmass = float(self.etc_airmass.value())
            seeing = float(self.etc_seeing.value())
            ap_radius = float(self.etc_ap_radius.value())
            max_broadband = float(self.etc_max_broadband_sub.value())
            max_narrowband = float(self.etc_max_narrowband_sub.value())
            spectrum_model = str(self.etc_spectrum.currentData())
            temperature = float(self.etc_temperature.value())
            line_mode = str(self.etc_line_flux_mode.currentData() or "integrated")
            if line_mode == "rayleigh":
                line_surface_fluxes = {
                    name: core.rayleigh_to_erg_s_cm2_arcsec2(
                        float(spin.value()),
                        core.EXPOSURE_FILTERS[name].central_nm,
                    )
                    for name, spin in self.etc_line_flux.items()
                }
                line_fluxes = {name: 0.0 for name in line_surface_fluxes}
            else:
                raw_lines = {
                    name: float(spin.value()) * 1.0e-14
                    for name, spin in self.etc_line_flux.items()
                }
                if line_mode == "surface":
                    line_surface_fluxes = raw_lines
                    line_fluxes = {name: 0.0 for name in raw_lines}
                else:
                    line_fluxes = raw_lines
                    line_surface_fluxes = {name: 0.0 for name in raw_lines}
            mode_desc = f"Advanced mode · {binning}x{binning} binning"

        pixel_scale = physical_scale * binning
        dark_binned = dark_physical * (binning ** 2)

        rho = simple_mode or self.etc_profile.currentData() == "rho"
        if self.width_mode.currentIndex():
            seeing = self.width_input.value() * (pixel_scale if self.width_mode.currentIndex() == 2 else 1.)
        if self.epoch.currentIndex() > 0:
            row = self._row_for_selector_key(self.etc_target_selector.currentData())
            if row is None or not row.ra or not row.dec:
                raise ValueError("Select a resolved planner target to use an observing time.")
            coord = core.parse_radec(row.ra, row.dec)
            altitude = core.get_observer().altaz(self.epochs[self.epoch.currentIndex()-1], coord).alt.deg
            if not np.isfinite(altitude) or altitude <= 0:
                raise ValueError("Target is below the horizon at this time.")
            airmass = 1 / np.sin(np.deg2rad(altitude))
            if not getattr(self.parent_window, "_applied_min_alt", 0) <= altitude <= getattr(self.parent_window, "_applied_max_alt", 90):
                mode_desc += " · Outside altitude limits"
        if rho:
            # Use the saved precision rather than rounded, read-only display values.
            gain = self.profile[f"gain{binning}"]
            read_noise = self.profile[f"read{binning}"]
            dark_binned = self.profile[f"dark{binning}"]
            mode_desc += " · RHO" + (" (edited)" if self.profile != DEFAULTS else "")
            if binning != 3:
                mode_desc += " · Provisional 1×1" if binning == 1 else " · Uncalibrated 2×2"
        else:
            mode_desc += " · Custom (zero bias)"
        mode_desc += f" · FWHM {seeing:.2f}″ · X {airmass:.2f}"
        cfg = core.ExposureCalculatorConfig(
            bias_adu=self.profile[f"bias{binning}"] if rho else 0.,
            sky_adu_s_pix={k: self.profile["sky"+k] for k in SKY if self.profile["sky"+k] >= 0}
                          if rho and binning == 3 else None,
            peak_multiplier=self.profile["peak"] if rho else 1.,
            aperture_m=aperture_m,
            central_obstruction_fraction=obstruction,
            base_system_throughput=throughput,
            pixel_scale_arcsec=pixel_scale,
            read_noise_e=read_noise,
            gain_e_per_adu=gain,
            adc_max_adu=adc_max,
            binning_factor=binning,
            dark_current_e_s_pix=dark_binned,
            full_well_e=full_well,
            saturation_fraction=well_fraction,
            seeing_fwhm_arcsec=seeing,
            aperture_radius_fwhm=ap_radius,
            max_subexposure_s=max_broadband,
            max_narrowband_subexposure_s=max_narrowband,
            minimum_practical_exposure_s=min_exp,
            desired_peak_counts_adu=(
                float(self.etc_peak_counts.value())
                if self.etc_use_peak_counts.isChecked() else None
            ),
        )
        self._validate_optional_color()

        source_geometry = str(self.etc_source_geometry.currentData() or "point")
        if (
            source_geometry != "extended"
            and not simple_mode
            and self.etc_line_flux_mode.currentData() in {"surface", "rayleigh"}
            and any(float(spin.value()) > 0.0 for spin in self.etc_line_flux.values())
        ):
            raise ValueError(
                "Emission-line surface flux requires Extended / diffuse source geometry."
            )

        ref_mag = float(self.etc_ref_mag.value())
        second_mag = (
            float(self.etc_color_mag.value())
            if self.etc_use_color.isChecked() else None
        )
        measurement_area = None

        if source_geometry == "extended":
            if self.etc_extended_input.currentData() == "integrated":
                major = float(self.etc_major_axis.value())
                minor = float(self.etc_minor_axis.value())
                measurement_area = np.pi * major * minor / 4.0
                if measurement_area <= 0.0:
                    raise ValueError("Extended-source angular dimensions must be positive.")
                sb_offset = 2.5 * np.log10(measurement_area)
                ref_mag += sb_offset
                if second_mag is not None:
                    second_mag += sb_offset
            else:
                measurement_area = float(self.etc_surface_area.value())

        target = core.ExposureTarget(
            reference_mag_ab=ref_mag,
            reference_band=str(self.etc_ref_band.currentData() or "Johnson V"),
            spectrum_model=spectrum_model,
            effective_temperature_k=temperature,
            target_snr=snr,
            airmass=airmass,
            line_fluxes_erg_s_cm2=line_fluxes,
            line_surface_fluxes_erg_s_cm2_arcsec2=line_surface_fluxes,
            peak_line_factor=(
                float(self.etc_peak_line_factor.value())
                if hasattr(self, "etc_peak_line_factor") else 1.0
            ),
            second_reference_mag=second_mag,
            second_reference_band=(
                str(self.etc_color_band.currentData() or "")
                if self.etc_use_color.isChecked() else None
            ),
            source_type=source_geometry,
            measurement_area_arcsec2=measurement_area,
            peak_surface_brightness_mag_arcsec2=(
                float(self.etc_peak_surface_mag.value())
                if (
                    source_geometry == "extended"
                    and self.etc_use_peak_surface.isChecked()
                )
                else None
            ),
        )
        return cfg, target, mode_desc

    def calculate(self):
        try:
            cfg, target, mode_desc = self._build_calculation_inputs()
            self._results = core.calculate_exposure_times(cfg, target)
            for mode in CONDITIONS:
                # Compare delivered image widths at the same airmass and signal target.
                scenario = replace(cfg, seeing_fwhm_arcsec=self.profile[mode+"Width"])
                for result, sample in zip(self._results, core.calculate_exposure_times(scenario, target)):
                    result[mode] = sample["total_time_s"]
            band = core.get_reference_magnitude_band(target.reference_band)
            count_text = (
                f" · peak target: {cfg.desired_peak_counts_adu:,.0f} ADU"
                if cfg.desired_peak_counts_adu is not None
                else " · no peak-count target"
            )
            if target.source_type == "extended":
                if self.etc_extended_input.currentData() == "integrated":
                    source_desc = (
                        f"integrated {self.etc_ref_mag.value():.3f} mag over "
                        f"{target.measurement_area_arcsec2:g} arcsec² "
                        f"(mean {target.reference_mag_ab:.3f} mag/arcsec²)"
                    )
                else:
                    source_desc = (
                        f"surface brightness {self.etc_ref_mag.value():.3f} mag/arcsec² "
                        f"over {target.measurement_area_arcsec2:g} arcsec²"
                    )
            else:
                source_desc = f"input {self.etc_ref_mag.value():.3f} mag"

            color_desc = ""
            if target.second_reference_mag is not None and target.second_reference_band:
                color_band = core.get_reference_magnitude_band(target.second_reference_band)
                unit = (
                    "mag/arcsec²"
                    if target.source_type == "extended"
                    and self.etc_extended_input.currentData() == "surface"
                    else "mag"
                )
                color_desc = (
                    f" · second band: {self.etc_color_mag.value():.3f} {unit} "
                    f"in {color_band.display_name}"
                )
            obstruction_note = (
                " · ⚠ central obstruction currently assumed 0%"
                if cfg.central_obstruction_fraction <= 0.0
                else ""
            )
            self.etc_summary.setText(
                f"{mode_desc} · {source_desc} in {band.display_name}"
                f"{color_desc} · S/N target: {target.target_snr:g}{count_text}"
                f"{obstruction_note}"
            )
            self._populate_results()
            self.etc_btn_copy.setEnabled(True)
            if self.etc_workspace._compact:
                self.etc_workspace.verticalScrollBar().setValue(self.etc_workspace.splitter.widget(1).y())
        except Exception as exc:
            self._mark_results_stale()
            QMessageBox.critical(self, "Exposure calculation failed", str(exc))

    def _populate_results(self):
        self.etc_highlights.setText("Source throughput is modeled. Verify raw counts with a test frame.")
        self.etc_table.setRowCount(0)
        self.etc_table.setRowCount(len(self._results))
        for r, result in enumerate(self._results):
            n = int(result["suggested_n"])
            sub = float(result["suggested_subexposure_s"])
            sequence = "—" if n <= 0 or not np.isfinite(sub) else f"{n} x {self._fmt_seconds(sub)}"
            values = [
                result["filter"],
                f'{result["central_nm"]:.1f} / {result["width_nm"]:.1f} nm',
                f'{result["estimated_ab_mag"]:.2f}',
                self._fmt_rate(result["source_rate_e_s"]),
                self._fmt_rate(result["sky_rate_e_s"]),
                self._fmt_seconds(result["total_time_s"]),
                sequence,
                self._fmt_counts(result.get("predicted_peak_counts_adu", float("nan"))),
                self._fmt_seconds(result["saturation_time_s"]),
                result["notes"] or "",
                self._fmt_counts(result["net_peak_adu"]),
                self._fmt_counts(result["background_adu"]),
                self._fmt_counts(result["headroom_adu"]),
                result["sky_model"],
                *(self._fmt_seconds(result[k]) for k in CONDITIONS),
            ]
            for c, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if c == 7:
                    target_counts = result.get("desired_peak_counts_adu")
                    count_time = result.get("count_target_time_s")
                    try:
                        finite_count_time = np.isfinite(float(count_time))
                    except Exception:
                        finite_count_time = False
                    if target_counts is not None and finite_count_time:
                        achieved_snr = result.get("achieved_snr")
                        snr_text = ""
                        try:
                            if np.isfinite(float(achieved_snr)):
                                snr_text = f"; expected stacked S/N: {float(achieved_snr):.1f}"
                        except Exception:
                            pass
                        item.setToolTip(
                            f"Target: {float(target_counts):,.0f} ADU; "
                            f"nominal time to target: {self._fmt_seconds(float(count_time))}"
                            f"{snr_text}"
                        )
                elif c == 9 and value:
                    item.setToolTip(str(value))
                self.etc_table.setItem(r, c, item)
        self.etc_table.resizeRowsToContents()
        self.etc_table.setCurrentCell(0, 0)
        self._show_detail()

    def _show_detail(self, *_):
        index = self.etc_table.currentRow()
        if not 0 <= index < len(self._results):
            self.detail.clear()
            return
        row = self._results[index]
        times = "  ·  ".join(f"{self.profile[k+'Width']:g}″ → {self._fmt_seconds(row[k])}" for k in CONDITIONS)
        counts = (f"Net {row['net_peak_adu']:,.0f} + background {row['background_adu']:,.0f} ADU · "
                  f"Safety margin {row['headroom_adu']:,.0f} ADU · S/N {row['achieved_snr']:.1f}"
                  if row["suggested_n"] else "No usable exposure")
        self.detail.setText(f"{row['filter']} · {row['sky_model']} sky · {counts}\n"
                            f"Total at fixed airmass by FWHM · {times}\n{row['notes']}")

    def reject(self):
        if not self._embedded:
            super().reject()

    def closeEvent(self, event):
        if defer_close(self, event, list(self._photometry_workers)):
            return
        event.accept()

    def copy_results(self):
        if not self._results:
            QMessageBox.information(self, "No results", "Calculate exposure times first.")
            return
        headers = [
            self.etc_table.horizontalHeaderItem(c).text()
            for c in range(self.etc_table.columnCount())
        ]
        lines = ["\t".join(headers)]
        for r in range(self.etc_table.rowCount()):
            lines.append("\t".join(
                self.etc_table.item(r, c).text() if self.etc_table.item(r, c) else ""
                for c in range(self.etc_table.columnCount())
            ))
        QGuiApplication.clipboard().setText("\n".join(lines))
        if self.parent_window is not None:
            self.parent_window.statusBar().showMessage("Exposure results copied.", 3000)
