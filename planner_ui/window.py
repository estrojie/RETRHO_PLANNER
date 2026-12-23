# main.py
from __future__ import annotations
import os
from typing   import List
from datetime import date
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg as FigureCanvas,
)

from PySide6.QtCore    import (
    Qt, QDate, QTimer, QSignalBlocker, QSettings, QUrl
)
from PySide6.QtGui     import (
    QAction, QDesktopServices,
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QGroupBox, QFormLayout, QLabel, QPushButton, QTabWidget, QFileDialog,
    QTableWidget, QTableWidgetItem, QMessageBox, QLineEdit, QSpinBox,
    QAbstractItemView, QComboBox, QDoubleSpinBox, QDateEdit, QCheckBox, QSizePolicy, QHeaderView,
    QScrollArea, QGridLayout, QProgressDialog,
)


import planner_core as core
import iers_support
import updater
from rho_version import APP_VERSION

from ephemeris_dialog import EphemerisDialog
from planner_ui.common import (fit_window_to_screen, configure_interactive_widgets,
    style_toolbar_button, style_primary_button, std_icon, copy_figure_to_clipboard, defer_close)
from planner_ui.workers import (PlanRow, PlanWorker, FinderWorker, SkyConditionsWorker,
    UpdateCheckWorker, UpdateDownloadWorker)
from planner_ui.inspectors import AltitudeInspectorDialog, FinderInspectorDialog
from planner_ui.exposure import ExposureCalculatorDialog

class MainWindow(QMainWindow):
    def __init__(self):
        self._alt_dialog       = None
        self._finder_dialog_fov1 = None
        self._finder_dialog_fov2 = None
        self._exposure_dialog    = None
        self._ephemeris_dialog   = None
        super().__init__()

        self.setWindowTitle("RETRHO Planner — 2.0 development")
        fit_window_to_screen(self, 1350, 850, min_w=720, min_h=500)
        self.statusBar().showMessage("Ready")

        self.plan:            List[PlanRow] = []
        self._finder_workers: set = set()
        self._plan_workers: set = set()
        self._sky_workers: set = set()
        self._update_workers: set = set()
        self._update_check_in_progress = False
        self._update_progress_dialog = None
        self._sky_request_id = 0
        self._finder_request_id = 0
        self._plan_request_id = 0
        self._planning_active = False
        self._applied_min_alt = core.DEFAULT_MIN_ALT_DEG
        self._applied_max_alt = core.DEFAULT_MAX_ALT_DEG
        self._finder_pending = False
        self._sky_pending = False

        self._last_coords: list = []
        self._last_names:  list = []
        self._selected_row      = None
        self._open_finder_dialog_request = None

        self._raw_finder: dict = {}

        self._roll_debounce = QTimer(self)
        self._roll_debounce.setSingleShot(True)
        self._roll_debounce.setInterval(400)
        self._roll_debounce.timeout.connect(self._apply_roll_from_cache)

        self._finder_fov_debounce = QTimer(self)
        self._finder_fov_debounce.setSingleShot(True)
        self._finder_fov_debounce.setInterval(500)
        self._finder_fov_debounce.timeout.connect(self.refresh_finders_for_selected)

        self._finder_select_debounce = QTimer(self)
        self._finder_select_debounce.setSingleShot(True)
        self._finder_select_debounce.setInterval(350)
        self._finder_select_debounce.timeout.connect(self._start_finder_for_current_row)

        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(10)

        session = self._build_left_panel()
        targets = self._build_center_panel()
        altitude, finders = self._build_right_panel()

        header = QHBoxLayout()
        title = QLabel("RETRHO Planner")
        title.setStyleSheet("font-size: 21px; font-weight: 650; color:#f3f5f7;")
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(self.btn_ephemeris)
        header.addWidget(self.btn_exposure)
        layout.addLayout(header)

        self.lbl_session = QLabel("")
        self.lbl_session.setWordWrap(True)
        self.lbl_session.setToolTip("Applied session; edits in Session and sky take effect after Apply session settings.")
        self.lbl_session.setStyleSheet("color:#b6c9dd; padding: 4px 0;")
        layout.addWidget(self.lbl_session)
        self.workspace = QTabWidget()
        self.workspace.setDocumentMode(True)
        self.workspace.addTab(targets, "Targets")
        self.workspace.addTab(altitude, "Altitude")
        self.workspace.addTab(finders, "Finder charts")
        self.workspace.addTab(session, "Session and sky")
        self.workspace.currentChanged.connect(self._on_workspace_changed)
        layout.addWidget(self.workspace, 1)

        self._build_help_menu()

        QTimer.singleShot(0, self._restore_ui_settings)

        self._bind_altitude_click()
        self._bind_finder_clicks()

        # Apply local defaults immediately. Packaged CI self-tests must remain
        # strictly offline/background-free; otherwise their repeated
        # app.processEvents() calls can fire the delayed weather timer and leave
        # a network QThread alive while the test is trying to close the window.
        configure_interactive_widgets(self)
        self.apply_date_location(initial=True)
        self._self_test_mode = (
            os.environ.get("RHO_PLANNER_SELF_TEST") == "1"
        )
        if not self._self_test_mode:
            QTimer.singleShot(250, self.refresh_sky)

        self._update_timer = QTimer(self)
        self._update_timer.setInterval(6 * 60 * 60 * 1000)
        self._update_timer.timeout.connect(
            lambda: self.check_for_updates(interactive=False)
        )

        settings = QSettings("RETRHO", "RHOPlanner")
        auto_updates = str(
            settings.value("updates/auto_check", "true")
        ).lower() in {"1", "true", "yes"}
        self.action_auto_updates.setChecked(auto_updates)

        if not self._self_test_mode:
            self._update_timer.start()
            if auto_updates:
                QTimer.singleShot(
                    1500, lambda: self.check_for_updates(interactive=False)
                )

    def _build_help_menu(self):
        help_menu = self.menuBar().addMenu("&Help")

        action_check = QAction("Check for Updates…", self)
        action_check.triggered.connect(
            lambda: self.check_for_updates(interactive=True)
        )
        help_menu.addAction(action_check)

        self.action_auto_updates = QAction(
            "Automatically Check for Updates", self
        )
        self.action_auto_updates.setCheckable(True)
        self.action_auto_updates.setChecked(True)
        self.action_auto_updates.toggled.connect(
            self._set_automatic_update_checks
        )
        help_menu.addAction(self.action_auto_updates)

        help_menu.addSeparator()

        action_releases = QAction("View GitHub Releases", self)
        action_releases.triggered.connect(
            lambda: QDesktopServices.openUrl(QUrl(updater.RELEASES_PAGE))
        )
        help_menu.addAction(action_releases)

        action_about = QAction("About RHO Planner", self)
        action_about.triggered.connect(self._show_about_dialog)
        help_menu.addAction(action_about)

    def _set_automatic_update_checks(self, enabled: bool):
        settings = QSettings("RETRHO", "RHOPlanner")
        settings.setValue("updates/auto_check", bool(enabled))

    def _show_about_dialog(self):
        QMessageBox.about(
            self,
            "About RHO Planner",
            (
                "<b>RHO Planner</b><br>"
                f"Version {APP_VERSION}<br><br>"
                "Observation planning, finder-chart inspection, and exposure "
                "time tools for Rosemary Hill Observatory.<br><br>"
                "Updates are distributed through the RETRHO_PLANNER GitHub "
                "releases page."
            ),
        )

    def check_for_updates(self, interactive: bool = True):
        if self._update_check_in_progress:
            if interactive:
                self.statusBar().showMessage(
                    "An update check is already running.", 3000
                )
            return

        self._update_check_in_progress = True
        if interactive:
            self.statusBar().showMessage("Checking GitHub for updates…")

        worker = UpdateCheckWorker(APP_VERSION)
        self._update_workers.add(worker)

        def _cleanup():
            self._update_check_in_progress = False
            self._update_workers.discard(worker)
            worker.deleteLater()

        worker.result_ready.connect(
            lambda info: self._on_update_check_finished(info, interactive)
        )
        worker.failed.connect(
            lambda message: self._on_update_check_failed(message, interactive)
        )
        worker.finished.connect(_cleanup)
        worker.start()

    def _on_update_check_failed(self, message: str, interactive: bool):
        if interactive:
            QMessageBox.warning(
                self,
                "Update Check Failed",
                "RHO Planner could not check GitHub for updates.\n\n"
                f"{message}",
            )
        else:
            self.statusBar().showMessage(
                "Automatic update check could not reach GitHub.", 4000
            )

    def _on_update_check_finished(self, info, interactive: bool):
        if not info.comparison_supported:
            if interactive:
                QMessageBox.information(
                    self,
                    "Development Build",
                    (
                        f"This copy is version {APP_VERSION}, which is a "
                        "development build. Automatic replacement is disabled "
                        "for development builds.\n\n"
                        f"Latest public release: {info.tag_name}"
                    ),
                )
            return

        if not info.update_available:
            if interactive:
                QMessageBox.information(
                    self,
                    "RHO Planner is Up to Date",
                    (
                        f"You are running RHO Planner {APP_VERSION}.\n"
                        f"The latest GitHub release is {info.tag_name}."
                    ),
                )
            return

        box = QMessageBox(self)
        box.setWindowTitle("RHO Planner Update Available")
        box.setIcon(QMessageBox.Information)
        box.setText(
            f"<b>RHO Planner {info.latest_version} is available.</b><br>"
            f"You are currently running version {APP_VERSION}."
        )
        release_notes = (info.body or "").strip()
        if release_notes:
            if len(release_notes) > 1400:
                release_notes = release_notes[:1400].rstrip() + "…"
            box.setInformativeText(release_notes)

        update_button = box.addButton("Update Now", QMessageBox.AcceptRole)
        later_button = box.addButton("Later", QMessageBox.RejectRole)
        release_button = box.addButton(
            "View Release", QMessageBox.ActionRole
        )
        box.setDefaultButton(update_button)
        box.exec()

        clicked = box.clickedButton()
        if clicked is release_button:
            QDesktopServices.openUrl(QUrl(info.html_url))
            return
        if clicked is not update_button:
            return

        self._begin_update_download(info)

    def _begin_update_download(self, info):
        ok, reason = updater.can_self_install()
        if not ok:
            box = QMessageBox(self)
            box.setWindowTitle("Manual Update Required")
            box.setIcon(QMessageBox.Information)
            box.setText(
                "This RHO Planner installation cannot replace itself automatically."
            )
            box.setInformativeText(reason)
            release_button = box.addButton(
                "Open Release Page", QMessageBox.AcceptRole
            )
            box.addButton("Close", QMessageBox.RejectRole)
            box.exec()
            if box.clickedButton() is release_button:
                QDesktopServices.openUrl(QUrl(info.html_url))
            return

        dialog = QProgressDialog(
            f"Downloading {info.asset_name}…", "Cancel", 0, 100, self
        )
        dialog.setWindowTitle("Updating RHO Planner")
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.setMinimumDuration(0)
        dialog.setValue(0)
        self._update_progress_dialog = dialog

        worker = UpdateDownloadWorker(info)
        self._update_workers.add(worker)
        worker.progress.connect(dialog.setValue)

        # requests streaming cannot be safely interrupted mid-request. Cancel
        # hides the dialog and leaves the current installation untouched.
        dialog.canceled.connect(dialog.hide)

        def _cleanup():
            self._update_workers.discard(worker)
            worker.deleteLater()

        worker.result_ready.connect(
            lambda path: self._on_update_download_finished(path, info)
        )
        worker.failed.connect(self._on_update_download_failed)
        worker.finished.connect(_cleanup)
        worker.start()

    def _on_update_download_failed(self, message: str):
        dialog = self._update_progress_dialog
        self._update_progress_dialog = None
        if dialog is not None:
            dialog.close()
            dialog.deleteLater()
        QMessageBox.warning(
            self,
            "Update Download Failed",
            (
                "The update could not be downloaded and verified. "
                "Your current installation was not changed.\n\n"
                f"{message}"
            ),
        )

    def _on_update_download_finished(self, path, info):
        dialog = self._update_progress_dialog
        self._update_progress_dialog = None
        if dialog is not None:
            dialog.setValue(100)
            dialog.close()
            dialog.deleteLater()

        try:
            updater.launch_installer(path)
        except Exception as exc:
            box = QMessageBox(self)
            box.setWindowTitle("Automatic Update Failed")
            box.setIcon(QMessageBox.Warning)
            box.setText(
                "The update was downloaded and verified, but RHO Planner "
                "could not start the replacement helper."
            )
            box.setInformativeText(str(exc))
            release_button = box.addButton(
                "Open Release Page", QMessageBox.AcceptRole
            )
            box.addButton("Close", QMessageBox.RejectRole)
            box.exec()
            if box.clickedButton() is release_button:
                QDesktopServices.openUrl(QUrl(info.html_url))
            return

        QMessageBox.information(
            self,
            "Update Ready",
            (
                f"RHO Planner {info.latest_version} was downloaded and "
                "verified. The planner will now close, install the update, "
                "and restart."
            ),
        )
        QApplication.instance().quit()

    def _restore_ui_settings(self):
        settings = QSettings("RETRHO", "RHOPlanner")
        geometry = settings.value("v2/geometry")
        if geometry is not None:
            try:
                self.restoreGeometry(geometry)
            except Exception:
                pass

        # Qt restores window geometry across monitors, but honor current work area.
        screen = self.screen()
        if screen is not None and not self.isMaximized():
            geom = screen.availableGeometry()
            self.resize(min(self.width(), geom.width()-24), min(self.height(), geom.height()-40))
            if not geom.contains(self.frameGeometry().topLeft()):
                self.move(geom.topLeft())
        self._finder_splitter.setSizes([290, 840])

        try:
            self.in_fov1.setValue(int(settings.value("finder/fov1_w", self._default_fov1)))
            self.in_fov1_h.setValue(int(settings.value("finder/fov1_h", self._default_fov1)))
            self.in_fov2.setValue(int(settings.value("finder/fov2_w", self._default_fov2)))
            self.in_fov2_h.setValue(int(settings.value("finder/fov2_h", self._default_fov2)))
            self.in_roll.setValue(float(settings.value("finder/roll", 0.0)))
            self.in_survey.setCurrentText(str(settings.value("finder/survey", self._default_survey)))
            self.in_flip_horizontal.setChecked(
                str(settings.value("finder/flip_h", "false")).lower() in {"1", "true", "yes"}
            )
            self.in_flip_vertical.setChecked(
                str(settings.value("finder/flip_v", "false")).lower() in {"1", "true", "yes"}
            )
        except Exception:
            pass

    def _save_ui_settings(self):
        settings = QSettings("RETRHO", "RHOPlanner")
        settings.setValue("v2/geometry", self.saveGeometry())
        settings.setValue("finder/fov1_w", self.in_fov1.value())
        settings.setValue("finder/fov1_h", self.in_fov1_h.value())
        settings.setValue("finder/fov2_w", self.in_fov2.value())
        settings.setValue("finder/fov2_h", self.in_fov2_h.value())
        settings.setValue("finder/roll", self.in_roll.value())
        settings.setValue("finder/survey", self.in_survey.currentText())
        settings.setValue("finder/flip_h", self.in_flip_horizontal.isChecked())
        settings.setValue("finder/flip_v", self.in_flip_vertical.isChecked())
        settings.setValue(
            "updates/auto_check", self.action_auto_updates.isChecked()
        )

    def _build_left_panel(self) -> QWidget:
        left   = QWidget()
        left.setObjectName("mainPanel")
        left_l = QVBoxLayout(left)
        left_l.setContentsMargins(6, 6, 6, 6)
        left_l.setSpacing(10)

        # Planning setup
        plan_box  = QGroupBox("Planning Setup")
        plan_form = QFormLayout(plan_box)
        plan_form.setContentsMargins(10, 8, 10, 8)
        plan_form.setVerticalSpacing(8)

        self.date_edit = QDateEdit()
        self.date_edit.setCalendarPopup(True)
        self.date_edit.setDate(QDate.currentDate())

        site = core.get_site_config()
        self._default_site    = site
        self._default_min_alt = int(core.DEFAULT_MIN_ALT_DEG)
        self._default_max_alt = int(core.DEFAULT_MAX_ALT_DEG)
        self._default_fov1    = int(core.DEFAULT_FOV1_ARCMIN)
        self._default_fov2    = int(core.DEFAULT_FOV2_ARCMIN)
        self._default_roll    = 0.0
        self._default_survey  = "DSS"
        self._default_flip_horizontal = False
        self._default_flip_vertical = False

        self.lat_spin    = QDoubleSpinBox(); self.lat_spin.setRange(-90.0, 90.0);     self.lat_spin.setDecimals(6);   self.lat_spin.setValue(site.lat)
        self.lon_spin    = QDoubleSpinBox(); self.lon_spin.setRange(-180.0, 180.0);   self.lon_spin.setDecimals(6);   self.lon_spin.setValue(site.lon)
        self.height_spin = QDoubleSpinBox(); self.height_spin.setRange(-500.0,9000.0);self.height_spin.setDecimals(1);self.height_spin.setValue(site.height_m)

        self.tz_combo = QComboBox()
        self.tz_combo.setEditable(True)
        self.tz_combo.addItems(["US/Eastern", "US/Central", "US/Mountain", "US/Pacific", "UTC"])
        self.tz_combo.setCurrentText(site.timezone)

        self.btn_apply = QPushButton("Apply session settings")
        self.btn_apply.setIcon(std_icon(self, "SP_DialogApplyButton"))
        self.btn_apply.clicked.connect(self.apply_date_location)
        style_primary_button(self.btn_apply)

        self.btn_reset = QPushButton("Reset defaults")
        self.btn_reset.clicked.connect(self.reset_defaults)

        plan_form.addRow("Date:",            self.date_edit)
        plan_form.addRow("Latitude (deg):",  self.lat_spin)
        plan_form.addRow("Longitude (deg):", self.lon_spin)
        plan_form.addRow("Elevation (m):",   self.height_spin)
        plan_form.addRow("Timezone (IANA):", self.tz_combo)
        btn_row = QWidget(); br_l = QHBoxLayout(btn_row); br_l.setContentsMargins(0,0,0,0); br_l.setSpacing(8)
        br_l.addWidget(self.btn_apply); br_l.addWidget(self.btn_reset)
        plan_form.addRow(btn_row)

        sky_box  = QGroupBox("Sky Conditions")
        sky_form = QFormLayout(sky_box)
        sky_form.setContentsMargins(10, 8, 10, 8)
        sky_form.setVerticalSpacing(8)

        self.lbl_sunset    = QLabel("—")
        self.lbl_moon_alt  = QLabel("—")
        self.lbl_moon_illum = QLabel("—")
        self.lbl_cloud_now  = QLabel("—")
        self.lbl_cloud_next = QLabel("—")
        self.lbl_iers_status = QLabel(iers_support.status_message())
        self.lbl_iers_status.setWordWrap(True)
        self.lbl_iers_status.setToolTip(
            "IERS Earth-orientation data used for sunset, Moon, and altitude calculations. "
            "Offline/stale tables may reduce pointing accuracy."
        )

        sky_form.addRow("Sunset (plan date):",   self.lbl_sunset)
        sky_form.addRow("Moon alt (20:00 plan date):", self.lbl_moon_alt)
        sky_form.addRow("Moon illum (20:00 plan date):", self.lbl_moon_illum)
        sky_form.addRow("Current cloud cover:", self.lbl_cloud_now)
        sky_form.addRow("Current cloud (+1 hr):", self.lbl_cloud_next)
        sky_form.addRow("Earth orientation:", self.lbl_iers_status)

        btn_refresh = QPushButton("Refresh")
        btn_refresh.setIcon(std_icon(self, "SP_BrowserReload"))
        btn_refresh.clicked.connect(self.refresh_sky)

        settings_box  = QGroupBox("Finder setup")
        settings_form = QFormLayout(settings_box)
        settings_form.setContentsMargins(10, 8, 10, 8)
        settings_form.setVerticalSpacing(8)

        self.in_min_alt = QSpinBox();   self.in_min_alt.setRange(0, 90);   self.in_min_alt.setValue(int(core.DEFAULT_MIN_ALT_DEG))
        self.in_max_alt = QSpinBox();   self.in_max_alt.setRange(0, 90);   self.in_max_alt.setValue(int(core.DEFAULT_MAX_ALT_DEG))
        self.in_fov1    = QSpinBox();   self.in_fov1.setRange(1, 180);     self.in_fov1.setValue(core.DEFAULT_FOV1_ARCMIN)
        self.in_fov1_h  = QSpinBox();   self.in_fov1_h.setRange(1, 180);   self.in_fov1_h.setValue(core.DEFAULT_FOV1_ARCMIN)
        self.in_fov2    = QSpinBox();   self.in_fov2.setRange(1, 180);     self.in_fov2.setValue(core.DEFAULT_FOV2_ARCMIN)
        self.in_fov2_h  = QSpinBox();   self.in_fov2_h.setRange(1, 180);   self.in_fov2_h.setValue(core.DEFAULT_FOV2_ARCMIN)

        def _fov_pair(width_spin, height_spin):
            holder = QWidget()
            row = QHBoxLayout(holder)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            row.addWidget(width_spin)
            row.addWidget(QLabel("×"))
            row.addWidget(height_spin)
            row.addWidget(QLabel("arcmin"))
            return holder

        fov1_pair = _fov_pair(self.in_fov1, self.in_fov1_h)
        fov2_pair = _fov_pair(self.in_fov2, self.in_fov2_h)
        for spin in (self.in_fov1, self.in_fov1_h, self.in_fov2, self.in_fov2_h):
            spin.valueChanged.connect(
                lambda _value: self._finder_settings_changed()
            )

        self.in_roll = QDoubleSpinBox()
        self.in_roll.setRange(-360.0, 360.0)
        self.in_roll.setDecimals(1)
        self.in_roll.setSingleStep(1.0)
        self.in_roll.setSuffix("°")
        self.in_roll.setValue(0.0)
        self.in_roll.valueChanged.connect(lambda _: self._roll_debounce.start())

        self.in_survey = QComboBox()
        self.in_survey.addItems(["DSS", "DSS2 Red", "DSS2 Blue", "Pan-STARRS"])
        self.in_survey.setCurrentText("DSS")
        self.in_survey.setToolTip("Survey used for finder charts. Pan-STARRS is deeper but not full-sky.")
        self.in_survey.currentIndexChanged.connect(self._finder_settings_changed)

        self.in_flip_horizontal = QCheckBox("Horizontal")
        self.in_flip_vertical = QCheckBox("Vertical")
        self.in_flip_horizontal.toggled.connect(lambda _on: self._apply_roll_from_cache())
        self.in_flip_vertical.toggled.connect(lambda _on: self._apply_roll_from_cache())
        flip_row = QWidget()
        flip_l = QHBoxLayout(flip_row)
        flip_l.setContentsMargins(0, 0, 0, 0)
        flip_l.setSpacing(10)
        flip_l.addWidget(self.in_flip_horizontal)
        flip_l.addWidget(self.in_flip_vertical)
        flip_l.addStretch(1)

        plan_form.insertRow(5, "Min altitude (°):", self.in_min_alt)
        plan_form.insertRow(6, "Max altitude (°):", self.in_max_alt)
        settings_form.addRow("Finder FOV1 (W × H):",   fov1_pair)
        settings_form.addRow("Finder FOV2 (W × H):",   fov2_pair)
        settings_form.addRow("Finder roll:",           self.in_roll)
        settings_form.addRow("Finder source:",         self.in_survey)
        settings_form.addRow("Flip finder:",            flip_row)
        self.btn_update_finders = QPushButton("Update Finder Charts")
        self.btn_update_finders.setIcon(std_icon(self, "SP_BrowserReload"))
        self.btn_update_finders.clicked.connect(self.refresh_finders_for_selected)
        style_toolbar_button(self.btn_update_finders)
        settings_form.addRow(self.btn_update_finders)

        left_l.addWidget(plan_box)
        left_l.addWidget(sky_box)
        left_l.addWidget(btn_refresh)
        self.finder_settings = settings_box

        self.btn_ephemeris = QPushButton("Ephemeris")
        self.btn_ephemeris.setToolTip(
            "Generate a topocentric JPL Horizons ephemeris for Solar System targets."
        )
        self.btn_ephemeris.clicked.connect(self.open_ephemeris_generator)
        style_primary_button(self.btn_ephemeris)

        self.btn_exposure = QPushButton("Exposure calculator")
        self.btn_exposure.setToolTip(
            "Estimate exposure times and saturation-safe subexposures for all RHO filters."
        )
        self.btn_exposure.clicked.connect(self.open_exposure_calculator)
        style_primary_button(self.btn_exposure)
        left_l.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(left)
        # Two columns at desktop widths without a mandatory 3-pane layout.
        # Session content is bounded, with vertical scrolling on small displays.
        left.setMaximumWidth(780)
        scroll.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
        return scroll

    def _build_center_panel(self) -> QWidget:
        center   = QWidget()
        center.setObjectName("mainPanel")
        center_l = QVBoxLayout(center)
        center_l.setContentsMargins(6, 6, 6, 6)
        center_l.setSpacing(10)

        tabs = QTabWidget()
        tabs.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        tabs.addTab(self._build_manual_tab(),  "Manual Entry")
        tabs.addTab(self._build_upload_tab(), "Upload Target List")

        self.tbl = QTableWidget(0, 7)
        self.tbl.setHorizontalHeaderLabels([
            "Name", "RA", "Dec", "Priority", "Vmag", "Altitude Windows", "Notes"
        ])
        self.tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tbl.itemSelectionChanged.connect(self.on_row_selected)
        self.tbl.currentCellChanged.connect(
            lambda *_: self.on_row_selected()
        )
        self.tbl.setAlternatingRowColors(True)
        self.tbl.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.tbl.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.tbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.tbl.setWordWrap(False)
        try: self.tbl.setTextElideMode(Qt.ElideRight)
        except Exception: pass

        hh = self.tbl.horizontalHeader()
        hh.setStretchLastSection(True)
        hh.setSectionResizeMode(QHeaderView.Interactive)
        for col, width in enumerate([155, 100, 100, 65, 65, 185, 260]):
            self.tbl.setColumnWidth(col, width)

        btn_bar   = QWidget()
        btn_bar_l = QHBoxLayout(btn_bar)
        btn_bar_l.setContentsMargins(0, 0, 0, 0)
        btn_bar_l.setSpacing(10)

        self.btn_plan = QPushButton("Plan Observations")
        self.btn_plan.setIcon(std_icon(self, "SP_MediaPlay"))
        self.btn_plan.clicked.connect(self.plan_observations)
        style_primary_button(self.btn_plan)

        self.btn_remove = QPushButton("Remove Selected")
        self.btn_remove.clicked.connect(self.remove_selected)

        self.btn_clear = QPushButton("Clear Plan")
        self.btn_clear.clicked.connect(self.clear_plan)

        btn_bar_l.addWidget(self.btn_plan)
        btn_bar_l.addWidget(self.btn_remove)
        btn_bar_l.addWidget(self.btn_clear)
        btn_bar_l.addStretch(1)

        self.lbl_plan_progress = QLabel("")
        self.lbl_plan_progress.setStyleSheet("color:#aeb7c4;")
        self.lbl_plan_progress.setWordWrap(True)

        center_l.addWidget(tabs)
        self.lbl_targets = QLabel("0 targets · Enter names or coordinates, or import a target list.")
        self.lbl_targets.setWordWrap(True)
        center_l.addWidget(self.lbl_targets)
        center_l.addWidget(self.tbl, 1)
        center_l.addWidget(self.lbl_plan_progress)
        center_l.addWidget(btn_bar)
        return center

    def _build_right_panel(self) -> QWidget:
        right   = QWidget()
        right.setObjectName("mainPanel")
        right_l = QVBoxLayout(right)
        right_l.setContentsMargins(6, 6, 6, 6)
        right_l.setSpacing(10)



        card_css = """
        QWidget#plotCard {
            border:1px solid #343a46;
            border-radius:10px;
            background-color:rgba(21,23,28,0.45);
        }
        QLabel#plotCardTitle {
            border:none;
            background:transparent;
            color:#eef2f7;
            font-weight:600;
            padding:1px 2px 3px 2px;
        }
        """

        alt_container = QWidget()
        alt_container.setObjectName("plotCard")
        alt_container.setStyleSheet(card_css)
        alt_l = QVBoxLayout(alt_container)
        alt_l.setContentsMargins(10, 10, 10, 10); alt_l.setSpacing(8)
        alt_title = QLabel("Altitude Plot")
        alt_title.setObjectName("plotCardTitle")
        alt_title.setToolTip("Selected observing date and location")
        alt_l.addWidget(alt_title)

        alt_btn_row   = QWidget()
        alt_btn_row_l = QHBoxLayout(alt_btn_row)
        alt_btn_row_l.setContentsMargins(0, 0, 0, 0); alt_btn_row_l.setSpacing(8)

        self.btn_open_alt = QPushButton("Inspect altitude / airmass")
        style_toolbar_button(self.btn_open_alt)
        style_primary_button(self.btn_open_alt)
        self.btn_open_alt.clicked.connect(self.open_altitude_inspector)
        self.btn_open_alt.setEnabled(False)

        self.btn_copy_alt = QPushButton("Copy plot")
        style_toolbar_button(self.btn_copy_alt)
        self.btn_copy_alt.setIcon(std_icon(self, "SP_DialogSaveButton"))
        self.btn_copy_alt.clicked.connect(self.copy_altitude_plot)
        self.btn_copy_alt.setEnabled(False)

        alt_btn_row_l.addWidget(self.btn_open_alt)
        alt_btn_row_l.addWidget(self.btn_copy_alt)
        alt_btn_row_l.addStretch(1)
        alt_l.addWidget(alt_btn_row)

        self.alt_canvas = FigureCanvas(
            core.placeholder_figure(
                "Altitude plot will appear after observations are planned.",
                figsize=(7.8, 4.9),
            )
        )
        alt_l.addWidget(self.alt_canvas, 1)
        self.alt_canvas.setMinimumSize(0, 0)

        finder_container = QWidget()
        finder_container.setObjectName("plotCard")
        finder_container.setStyleSheet(card_css)
        finder_l = QVBoxLayout(finder_container)
        finder_l.setContentsMargins(10, 10, 10, 10); finder_l.setSpacing(8)
        finder_title = QLabel("Finder Charts")
        finder_title.setObjectName("plotCardTitle")
        finder_title.setToolTip("Finder charts for the selected target")
        finder_l.addWidget(finder_title)

        finder_btn_row   = QWidget()
        finder_btn_row_l = QGridLayout(finder_btn_row)
        finder_btn_row_l.setContentsMargins(0, 0, 0, 0)
        finder_btn_row_l.setHorizontalSpacing(8)
        finder_btn_row_l.setVerticalSpacing(6)

        self.btn_open_fov1 = QPushButton("Inspect FOV1")
        style_toolbar_button(self.btn_open_fov1)
        style_primary_button(self.btn_open_fov1)
        self.btn_open_fov1.clicked.connect(lambda: self.open_finder_inspector(1))
        self.btn_open_fov1.setEnabled(False)

        self.btn_copy_fov1 = QPushButton("Copy FOV1")
        style_toolbar_button(self.btn_copy_fov1)
        self.btn_copy_fov1.setIcon(std_icon(self, "SP_DialogSaveButton"))
        self.btn_copy_fov1.clicked.connect(lambda: self.copy_finder_plot(1))
        self.btn_copy_fov1.setEnabled(False)

        self.btn_open_fov2 = QPushButton("Inspect FOV2")
        style_toolbar_button(self.btn_open_fov2)
        style_primary_button(self.btn_open_fov2)
        self.btn_open_fov2.clicked.connect(lambda: self.open_finder_inspector(2))
        self.btn_open_fov2.setEnabled(False)

        self.btn_copy_fov2 = QPushButton("Copy FOV2")
        style_toolbar_button(self.btn_copy_fov2)
        self.btn_copy_fov2.setIcon(std_icon(self, "SP_DialogSaveButton"))
        self.btn_copy_fov2.clicked.connect(lambda: self.copy_finder_plot(2))
        self.btn_copy_fov2.setEnabled(False)

        finder_btn_row_l.addWidget(self.btn_open_fov1, 0, 0)
        finder_btn_row_l.addWidget(self.btn_copy_fov1, 0, 1)
        finder_btn_row_l.addWidget(self.btn_open_fov2, 1, 0)
        finder_btn_row_l.addWidget(self.btn_copy_fov2, 1, 1)
        finder_btn_row_l.setColumnStretch(0, 1)
        finder_btn_row_l.setColumnStretch(1, 1)
        finder_l.addWidget(finder_btn_row)

        self.finder_tabs     = QTabWidget()
        self.finder_canvas_1 = FigureCanvas(
            core.placeholder_figure(
                "Select a planned target to generate Finder FOV1.",
                figsize=(7.8, 6.3),
            )
        )
        self.finder_canvas_2 = FigureCanvas(
            core.placeholder_figure(
                "Select a planned target to generate Finder FOV2.",
                figsize=(7.8, 6.3),
            )
        )
        self.finder_tabs.addTab(self.finder_canvas_1, "FOV1")
        self.finder_tabs.addTab(self.finder_canvas_2, "FOV2")
        finder_l.addWidget(self.finder_tabs, 1)

        settings_scroll = QScrollArea()
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setWidget(self.finder_settings)
        settings_scroll.setMinimumWidth(230)
        self._finder_splitter = QSplitter(Qt.Horizontal)
        self._finder_splitter.addWidget(settings_scroll)
        self._finder_splitter.addWidget(finder_container)
        self._finder_splitter.setChildrenCollapsible(False)
        self._finder_splitter.setStretchFactor(0, 0)
        self._finder_splitter.setStretchFactor(1, 1)
        right_l.addWidget(self._finder_splitter, 1)
        return alt_container, right

    def _set_plot_action_state(self, altitude: bool, fov1: bool, fov2: bool):
        self.btn_open_alt.setEnabled(bool(altitude))
        self.btn_copy_alt.setEnabled(bool(altitude))
        self.btn_open_fov1.setEnabled(bool(fov1))
        self.btn_copy_fov1.setEnabled(bool(fov1))
        self.btn_open_fov2.setEnabled(bool(fov2))
        self.btn_copy_fov2.setEnabled(bool(fov2))

    def _build_manual_tab(self) -> QWidget:
        w = QWidget(); l = QVBoxLayout(w); l.setSpacing(10)
        box  = QGroupBox("Add Target")
        form = QFormLayout(box); form.setVerticalSpacing(8)

        self.in_name = QLineEdit()
        self.in_name.setPlaceholderText("e.g. Copernicus / 55 Cnc")
        self.in_ra = QLineEdit()
        self.in_ra.setPlaceholderText("e.g. 08:52:35.8 or 133.1492")
        self.in_dec = QLineEdit()
        self.in_dec.setPlaceholderText("e.g. +28:19:51 or 28.3308")
        self.in_pr = QSpinBox()
        self.in_pr.setRange(1, 5)
        self.in_pr.setValue(3)
        self.in_pr.setToolTip("Observation priority: 1 is highest, 5 is lowest.")

        pair = QWidget()
        grid = QGridLayout(pair)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.addWidget(QLabel("Name"), 0, 0)
        grid.addWidget(self.in_name, 0, 1)
        grid.addWidget(QLabel("Priority"), 0, 2)
        grid.addWidget(self.in_pr, 0, 3)
        grid.addWidget(QLabel("RA (h:m:s / deg)"), 1, 0)
        grid.addWidget(self.in_ra, 1, 1)
        grid.addWidget(QLabel("Dec (d:m:s / deg)"), 1, 2)
        grid.addWidget(self.in_dec, 1, 3)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        form.addRow(pair)
        self.btn_add = QPushButton("Add target")
        self.btn_add.clicked.connect(self.add_manual)
        style_primary_button(self.btn_add)
        form.addRow(self.btn_add)
        l.addWidget(box)
        return w

    def _build_upload_tab(self) -> QWidget:
        w = QWidget(); l = QVBoxLayout(w); l.setSpacing(10)
        btn = QPushButton("Choose CSV/XLSX…")
        self.btn_upload = btn
        btn.setIcon(std_icon(self, "SP_DialogOpenButton"))
        btn.clicked.connect(self.upload_file)
        self.lbl_upload = QLabel("No file loaded.")
        self.lbl_upload.setWordWrap(True)
        l.addWidget(btn); l.addWidget(self.lbl_upload); l.addStretch(1)
        return w

    def open_ephemeris_generator(self):
        if self._ephemeris_dialog is not None and self._ephemeris_dialog.isVisible():
            self._ephemeris_dialog.raise_()
            self._ephemeris_dialog.activateWindow()
            return

        dlg = EphemerisDialog(
            self,
            site=core.get_site_config(),
            planning_date=core.get_planning_date(),
            min_alt_deg=self._applied_min_alt,
            max_alt_deg=self._applied_max_alt,
            finder_fov_w_arcmin=int(self.in_fov2.value()),
            finder_fov_h_arcmin=int(self.in_fov2_h.value()),
            finder_mode=self.in_survey.currentText(),
            finder_roll_deg=float(self.in_roll.value()),
            finder_flip_horizontal=self.in_flip_horizontal.isChecked(),
            finder_flip_vertical=self.in_flip_vertical.isChecked(),
        )
        self._ephemeris_dialog = dlg
        dlg.finished.connect(
            lambda _: setattr(self, "_ephemeris_dialog", None)
        )
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def open_exposure_calculator(self):
        row = self._selected_row
        name = row.name if row is not None else ""
        mag = row.vmag if row is not None else None

        if self._exposure_dialog is not None and self._exposure_dialog.isVisible():
            self._exposure_dialog.refresh_planner_targets()
            self._exposure_dialog.raise_()
            self._exposure_dialog.activateWindow()
            return

        dlg = ExposureCalculatorDialog(self, target_name=name, target_vmag=mag)
        self._exposure_dialog = dlg
        dlg.finished.connect(lambda _: setattr(self, "_exposure_dialog", None))
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _refresh_open_exposure_targets(self, preferred_row=None):
        """Keep an open calculator synchronized with planner-list changes."""
        dlg = self._exposure_dialog
        if dlg is not None and dlg.isVisible():
            dlg.refresh_planner_targets(preferred_row=preferred_row)

    def refresh_sky(self):
        # Each request captures the site/date that created it. Older responses
        # are discarded if the user changes settings while a request is running.
        self._sky_request_id += 1
        request_id = self._sky_request_id
        site = core.get_site_config()
        planning_date = core.get_planning_date()

        if self._sky_workers:
            self._sky_pending = True
            return
        self._sky_pending = False
        for label in (self.lbl_sunset, self.lbl_moon_alt, self.lbl_moon_illum, self.lbl_cloud_now, self.lbl_cloud_next):
            label.setText("Updating…")
        self.statusBar().showMessage("Refreshing sky conditions…")
        worker = SkyConditionsWorker(request_id, site, planning_date)
        self._sky_workers.add(worker)

        def _finished(result_id, cond):
            if result_id != self._sky_request_id:
                return

            sunset = cond.get("sunset_local")
            self.lbl_sunset.setText(
                sunset.strftime("%Y-%m-%d %H:%M") if sunset else "unavailable"
            )
            self.lbl_sunset.setToolTip(cond.get("sunset_error", ""))

            moon_alt = cond.get("moon_alt_deg")
            self.lbl_moon_alt.setText(
                f"{moon_alt:.1f}°" if moon_alt is not None else "unavailable"
            )
            self.lbl_moon_alt.setToolTip(cond.get("moon_alt_error", ""))

            illum = cond.get("moon_illum_frac")
            self.lbl_moon_illum.setText(
                f"{illum*100:.1f}%" if illum is not None else "unavailable"
            )
            self.lbl_moon_illum.setToolTip(cond.get("moon_illum_error", ""))

            if cond.get("weather_pending"):
                return
            cloud_now = cond.get("cloud_now_pct")
            self.lbl_cloud_now.setText(
                f"{cloud_now:.0f}%" if cloud_now is not None else "unavailable"
            )

            cloud_next = cond.get("cloud_next_pct")
            self.lbl_cloud_next.setText(
                f"{cloud_next:.0f}%" if cloud_next is not None else "unavailable"
            )
            self.lbl_cloud_now.setToolTip(cond.get("cloud_now_valid") or cond.get("cloud_error", ""))
            self.lbl_cloud_next.setToolTip(cond.get("cloud_next_valid") or cond.get("cloud_error", ""))
            self.statusBar().showMessage("Sky conditions updated.")

        def _failed(result_id, message):
            if result_id == self._sky_request_id:
                for label in (self.lbl_sunset, self.lbl_moon_alt, self.lbl_moon_illum, self.lbl_cloud_now, self.lbl_cloud_next):
                    if label.text() == "Updating…":
                        label.setText("unavailable")
                        label.setToolTip(message)
                self.statusBar().showMessage(
                    f"Sky conditions unavailable: {message}", 5000
                )

        def cleanup():
            self._sky_workers.discard(worker)
            worker.deleteLater()
            if self._sky_pending and not getattr(self, "_closing_after_work", False):
                self.refresh_sky()

        worker.completed.connect(_finished)
        worker.failed.connect(_failed)
        worker.finished.connect(cleanup)
        worker.start()

    def apply_date_location(self, initial: bool = False):
        try:
            self.statusBar().showMessage("Applying site/date…")
            qd = self.date_edit.date()
            if self._planning_active:
                return
            selected_date = date(qd.year(), qd.month(), qd.day())

            tz = self.tz_combo.currentText().strip()
            if not tz:
                raise ValueError("Timezone cannot be blank (example: US/Eastern).")
            ZoneInfo(tz)   # validate early
            if self.in_max_alt.value() <= self.in_min_alt.value():
                raise ValueError("Max altitude must be above min altitude.")
            core.set_planning_date(selected_date)
            core.set_site(float(self.lat_spin.value()), float(self.lon_spin.value()),
                          float(self.height_spin.value()), tz,
                          name=core.DEFAULT_SITE_NAME if (abs(self.lat_spin.value()-core.DEFAULT_LAT)<1e-6 and abs(self.lon_spin.value()-core.DEFAULT_LON)<1e-6) else None)
            self._applied_min_alt = float(self.in_min_alt.value())
            self._applied_max_alt = float(self.in_max_alt.value())
            self.lbl_session.setText(f"{selected_date:%Y-%m-%d}  ·  {tz}  ·  {self.lat_spin.value():.4f}°, {self.lon_spin.value():.4f}°  ·  altitude {self.in_min_alt.value()}–{self.in_max_alt.value()}°")
            if not initial:
                self.refresh_sky()

            if not initial and self.plan:
                self.plan_observations()
            else:
                self.statusBar().showMessage("Ready")
        except Exception as e:
            self.statusBar().showMessage("Apply failed.")
            QMessageBox.critical(self, "Apply failed", str(e))

    def reset_defaults(self):
        self.date_edit.setDate(QDate.currentDate())
        self.lat_spin.setValue(self._default_site.lat)
        self.lon_spin.setValue(self._default_site.lon)
        self.height_spin.setValue(self._default_site.height_m)
        self.tz_combo.setCurrentText(self._default_site.timezone)
        self.in_min_alt.setValue(self._default_min_alt)
        self.in_max_alt.setValue(self._default_max_alt)
        self.in_fov1.setValue(self._default_fov1)
        self.in_fov1_h.setValue(self._default_fov1)
        self.in_fov2.setValue(self._default_fov2)
        self.in_fov2_h.setValue(self._default_fov2)
        self.in_roll.setValue(self._default_roll)
        self.in_survey.setCurrentText(self._default_survey)
        self.in_flip_horizontal.setChecked(self._default_flip_horizontal)
        self.in_flip_vertical.setChecked(self._default_flip_vertical)
        self.apply_date_location(initial=False)

    def add_manual(self):
        if self._planning_active:
            return
        try:
            name = self.in_name.text().strip()
            ra   = self.in_ra.text().strip()
            dec  = self.in_dec.text().strip()
            pr   = int(self.in_pr.value())
            if not (name or (ra and dec)):
                raise ValueError("Enter a name (SIMBAD) or provide RA/Dec.")
            if bool(ra) != bool(dec):
                raise ValueError("Enter both RA and Dec or leave both blank.")
            if ra and dec:
                core.parse_radec(ra, dec)
            candidate_key = (
                name.strip().lower(),
                ra.strip().lower(),
                dec.strip().lower(),
            )
            for existing in self.plan:
                existing_key = (
                    str(existing.name).strip().lower(),
                    str(existing.ra).strip().lower(),
                    str(existing.dec).strip().lower(),
                )
                if existing_key == candidate_key:
                    raise ValueError("This target is already in the observing plan.")

            row = PlanRow(name=name, ra=ra, dec=dec, priority=pr)
            self.plan.append(row)
            self._append_table_row(row)
            self._invalidate_results()
            self._update_target_count()
            self._refresh_open_exposure_targets(preferred_row=row)
            self.in_name.clear()
            self.in_ra.clear()
            self.in_dec.clear()
            self.in_pr.setValue(3)
            self.statusBar().showMessage(f"Added target: {name or 'Unnamed'}")
        except Exception as e:
            self.statusBar().showMessage("Invalid target.")
            QMessageBox.critical(self, "Invalid target", str(e))

    def upload_file(self):
        if self._planning_active:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open target list", "",
                                              "Data Files (*.csv *.xlsx)")
        if not path:
            return
        try:
            self.statusBar().showMessage("Loading target list…")
            df = core.load_targets_from_file(path)
            self.lbl_upload.setText(f"Loaded {len(df)} rows from:\n{path}")
            for _, r in df.iterrows():
                vmag_val = r.get("vmag", np.nan)
                row = PlanRow(
                    name     = str(r["name"]),
                    ra       = str(r["ra"]),
                    dec      = str(r["dec"]),
                    priority = int(r["priority"]),
                    vmag     = "N/A" if pd.isna(vmag_val) else str(vmag_val),
                )
                self.plan.append(row)
                self._append_table_row(row)
            self._invalidate_results()
            self._update_target_count()
            self._refresh_open_exposure_targets()
            self.statusBar().showMessage(f"Loaded {len(df)} targets.")
        except Exception as e:
            self.statusBar().showMessage("Upload failed.")
            QMessageBox.critical(self, "Upload failed", str(e))

    def clear_plan(self):
        if self._planning_active:
            return
        self._finder_request_id += 1
        self._plan_request_id += 1
        self._finder_select_debounce.stop()
        self.plan = []
        self.tbl.setRowCount(0)
        self._update_target_count()
        self._last_coords = []
        self._last_names  = []
        self._selected_row = None
        self._raw_finder  = {}
        self._invalidate_finders()
        for dlg in (self._finder_dialog_fov1, self._finder_dialog_fov2, self._alt_dialog):
            if dlg is not None:
                dlg.close()
        self._refresh_open_exposure_targets()
        self._set_altitude_fig(
            core.placeholder_figure(
                "Altitude plot will appear after observations are planned.",
                figsize=(7.8, 4.9),
            )
        )
        self._set_plot_action_state(False, False, False)
        self._set_finder_figs(
            core.placeholder_figure(
                "Select a planned target to generate Finder FOV1.",
                figsize=(7.8, 6.3),
            ),
            core.placeholder_figure(
                "Select a planned target to generate Finder FOV2.",
                figsize=(7.8, 6.3),
            ),
        )
        self.statusBar().showMessage("Plan cleared.")

    def remove_selected(self):
        if self._planning_active:
            return
        idxs = self.tbl.selectionModel().selectedRows()
        if not idxs:
            QMessageBox.information(self, "No selection", "Select rows to remove.")
            return
        rows  = sorted({idx.row() for idx in idxs}, reverse=True)
        names = [self.plan[r].name for r in rows if 0 <= r < len(self.plan)]

        msg = (f"Remove '{names[0]}' from the plan?"
               if len(rows) == 1
               else f"Remove these {len(rows)} targets?\n\n" + "\n".join(names[:10]))
        if QMessageBox.question(self, "Remove target(s)", msg) != QMessageBox.Yes:
            return

        self._finder_select_debounce.stop()
        self._finder_request_id += 1
        for r in rows:
            if 0 <= r < len(self.plan):
                self.plan.pop(r)
                self.tbl.removeRow(r)

        self._selected_row = None
        self._invalidate_finders()
        self._invalidate_results()
        self._update_target_count()
        self._refresh_open_exposure_targets()
        self.statusBar().showMessage(f"Removed {len(rows)} target(s).")

        if not self.plan:
            self._last_coords = []; self._last_names = []
            self._raw_finder  = {}
            self._set_altitude_fig(
                core.placeholder_figure(
                    "Altitude plot will appear after observations are planned.",
                    figsize=(7.8, 4.9),
                )
            )
            self._set_plot_action_state(False, False, False)
            self._set_finder_figs(
                core.placeholder_figure(
                    "Select a planned target to generate Finder FOV1.",
                    figsize=(7.8, 6.3),
                ),
                core.placeholder_figure(
                    "Select a planned target to generate Finder FOV2.",
                    figsize=(7.8, 6.3),
                ),
            )
            return

        # Removing a target invalidates altitude windows/plots. Recompute the
        # remaining plan immediately; this is local for already-resolved rows.
        self.plan_observations()

    def _set_planning_controls(self, enabled):
        for widget in (self.btn_plan, self.btn_remove, self.btn_clear,
                       self.btn_add, self.btn_upload, self.btn_apply, self.btn_reset,
                       self.date_edit, self.tz_combo, self.lat_spin, self.lon_spin,
                       self.height_spin, self.in_min_alt, self.in_max_alt):
            widget.setEnabled(enabled)

    def _update_target_count(self):
        self.lbl_targets.setText(f"{len(self.plan)} targets · Priority 1 is highest. Select a row for finder charts.")

    def _invalidate_results(self):
        self._last_coords = []
        self._last_names = []
        self._set_altitude_fig(core.placeholder_figure("Run Plan Observations to refresh altitude windows."))
        self._set_plot_action_state(False, False, False)
        for i, row in enumerate(self.plan):
            row.visible_windows = "—"
            item = self.tbl.item(i, 5)
            if item is not None:
                item.setText("—")
                item.setToolTip("")
        if self._alt_dialog is not None:
            self._alt_dialog.close()

    def _invalidate_finders(self):
        self._finder_request_id += 1
        self._raw_finder.clear()
        self._open_finder_dialog_request = None
        for worker in self._finder_workers:
            worker.requestInterruption()
        self._set_plot_action_state(self.btn_open_alt.isEnabled(), False, False)
        if self._selected_row is None:
            msg = "Select a target in the Targets tab."
        else:
            msg = f"Finder charts for {self._selected_row.name or 'target'} are not ready."
        self._set_finder_figs(core.placeholder_figure(msg), core.placeholder_figure(msg))

    def _on_workspace_changed(self, index):
        if index == 2 and self._selected_row is not None and not self._raw_finder:
            self._finder_select_debounce.start()

    def plan_observations(self):
        if self._planning_active:
            return
        if not self.plan:
            QMessageBox.information(self, "No targets", "Add at least one target.")
            return
        min_alt = self._applied_min_alt
        max_alt = self._applied_max_alt
        if max_alt <= min_alt:
            QMessageBox.warning(self, "Settings", "Max altitude must be > min altitude.")
            return

        self._plan_request_id += 1
        request_id = self._plan_request_id
        self._planning_active = True
        self.btn_plan.setEnabled(False)
        self.btn_remove.setEnabled(False)
        self.btn_clear.setEnabled(False)
        self._set_planning_controls(False)
        self._invalidate_results()
        self.lbl_plan_progress.setText("Starting planner…")
        self.statusBar().showMessage("Planning observations…")

        plan_snapshot = [
            PlanRow(
                name=row.name, ra=row.ra, dec=row.dec, priority=row.priority,
                vmag=row.vmag, visible_windows=row.visible_windows, notes=row.notes,
            )
            for row in self.plan
        ]
        worker = PlanWorker(
            request_id,
            plan_snapshot,
            min_alt,
            max_alt,
            core.get_site_config(),
            core.get_planning_date(),
        )
        self._plan_workers.add(worker)
        worker.progress.connect(
            lambda current, total, message:
                self._on_plan_progress(request_id, current, total, message)
        )
        worker.completed.connect(self.on_plan_finished)
        worker.failed.connect(self.on_plan_failed)

        def _cleanup():
            self._plan_workers.discard(worker)
            worker.deleteLater()
            if request_id == self._plan_request_id:
                self._planning_active = False
                self._set_planning_controls(True)

        worker.finished.connect(lambda *_: _cleanup())
        worker.start()

    def _on_plan_progress(self, request_id: int, current: int, total: int, message: str):
        if request_id != self._plan_request_id:
            return
        self.lbl_plan_progress.setText(f"{message}  ({current}/{total})")
        self.statusBar().showMessage(f"{message}  ({current}/{total})")

    def on_plan_failed(self, request_id: int, msg: str):
        if getattr(self, "_closing_after_work", False):
            return
        if request_id != self._plan_request_id:
            return
        self.lbl_plan_progress.setText("")
        self.statusBar().showMessage("Planning failed.")
        QMessageBox.critical(self, "Planning failed", msg)

    def on_plan_finished(self, request_id, updated_plan, altitude_fig, coords, names):
        if getattr(self, "_closing_after_work", False):
            return
        if request_id != self._plan_request_id:
            return
        previous_name = self._selected_row.name if self._selected_row else None
        self._selected_row = None
        self._invalidate_finders()
        self.plan = updated_plan
        self._last_coords = coords
        self._last_names  = names
        self._raw_finder  = {}

        with QSignalBlocker(self.tbl):
            self.tbl.setRowCount(0)
            for row in self.plan:
                self._append_table_row(row)
        self._update_target_count()

        if altitude_fig is not None:
            self._set_altitude_fig(altitude_fig)
            self._set_plot_action_state(True, False, False)
        else:
            self._set_altitude_fig(core.placeholder_figure("No targets resolved; check the Notes column."))
            self._set_plot_action_state(False, False, False)

        self.lbl_plan_progress.setText("")
        if self.tbl.rowCount() > 0:
            index = next((i for i, row in enumerate(self.plan) if row.name == previous_name), 0)
            self.tbl.selectRow(index)
            self.on_row_selected()

        preferred = self.plan[0] if self.plan else None
        self._refresh_open_exposure_targets(preferred_row=preferred)
        self.statusBar().showMessage("Planning complete.")

    def _finder_settings_changed(self, *_):
        if self._selected_row is not None:
            self._invalidate_finders()
            self._finder_fov_debounce.start()

    def refresh_finders_for_selected(self):
        if self._selected_row is not None:
            self._finder_request_id += 1
            self._raw_finder.clear()
            self._set_plot_action_state(self.btn_open_alt.isEnabled(), False, False)
            self._start_finder_for_current_row()

    def on_row_selected(self):
        r = self.tbl.currentRow()
        if r < 0:
            idxs = self.tbl.selectionModel().selectedRows()
            r = idxs[0].row() if idxs else -1
        if r < 0 or r >= len(self.plan):
            if self._selected_row is not None:
                self._selected_row = None
                self._invalidate_finders()
            return
        if self._selected_row is self.plan[r]:
            return
        self._selected_row = self.plan[r]
        self._invalidate_finders()
        # Existing inspector is tied to one target; close it before a new target loads.
        for dialog in (self._finder_dialog_fov1, self._finder_dialog_fov2):
            if dialog is not None:
                dialog.close()
        if self.workspace.currentIndex() == 2:
            self._finder_select_debounce.start()

    def _start_finder_for_current_row(self):
        row = self._selected_row
        if row is None:
            return
        if not (row.ra and row.dec) or row.ra == "—" or row.dec == "—":
            self.statusBar().showMessage("Resolve this target with Plan Observations first.")
            return
        if self._finder_workers:
            self._finder_pending = True
            for worker in self._finder_workers:
                worker.requestInterruption()
            return
        self._finder_pending = False

        fov1_w = int(self.in_fov1.value())
        fov1_h = int(self.in_fov1_h.value())
        fov2_w = int(self.in_fov2.value())
        fov2_h = int(self.in_fov2_h.value())
        mode = self.in_survey.currentText()
        roll = float(self.in_roll.value())

        self.statusBar().showMessage(f"Generating finder charts for {row.name}…")
        self._set_single_finder_fig(
            1,
            core.placeholder_figure(
                f"Loading Finder FOV1 for {row.name}…", figsize=(7.8, 6.3)
            ),
        )
        self._set_single_finder_fig(
            2,
            core.placeholder_figure(
                f"Loading Finder FOV2 for {row.name}…", figsize=(7.8, 6.3)
            ),
        )
        self._set_plot_action_state(self.btn_open_alt.isEnabled(), False, False)
        self._finder_request_id += 1
        req_id = self._finder_request_id

        worker = FinderWorker(
            req_id, row.name, row.ra, row.dec,
            fov1_w, fov1_h, fov2_w, fov2_h, mode, roll_deg=roll,
            flip_horizontal=self.in_flip_horizontal.isChecked(),
            flip_vertical=self.in_flip_vertical.isChecked(),
        )
        self._finder_workers.add(worker)
        worker.completed.connect(self.on_finder_finished)
        worker.failed.connect(self.on_finder_failed)

        def _cleanup():
            self._finder_workers.discard(worker)
            worker.deleteLater()
            if self._finder_pending and not getattr(self, "_closing_after_work", False):
                self._start_finder_for_current_row()

        worker.finished.connect(lambda *_: _cleanup())
        worker.start()

    def on_finder_failed(self, request_id: int, msg: str):
        if getattr(self, "_closing_after_work", False):
            return
        if request_id != self._finder_request_id:
            return
        self.statusBar().showMessage(f"Finder chart failed: {msg}", 7000)
        self._set_single_finder_fig(
            1, core.placeholder_figure("Finder FOV1 unavailable. Try Update Finder Charts.")
        )
        self._set_single_finder_fig(
            2, core.placeholder_figure("Finder FOV2 unavailable. Try Update Finder Charts.")
        )
        self._set_plot_action_state(self.btn_open_alt.isEnabled(), False, False)

    def on_finder_finished(
        self,
        request_id, fig1, fig2,
        data1, wcs1, data2, wcs2,
        coord, lbl1, lbl2,
        fov1_w, fov1_h, fov2_w, fov2_h,
    ):
        if request_id != self._finder_request_id or getattr(self, "_closing_after_work", False):
            return

        self._raw_finder[1] = (
            data1, wcs1, coord, lbl1, int(fov1_w), int(fov1_h)
        )
        self._raw_finder[2] = (
            data2, wcs2, coord, lbl2, int(fov2_w), int(fov2_h)
        )

        self._set_finder_figs(fig1, fig2)
        self._apply_roll_from_cache()
        self._set_plot_action_state(
            self.btn_open_alt.isEnabled(),
            data1 is not None and wcs1 is not None,
            data2 is not None and wcs2 is not None,
        )

        if self._open_finder_dialog_request is not None:
            dlg = self._open_finder_dialog_request
            if isinstance(dlg, FinderInspectorDialog):
                which  = dlg.which_fov
                raw    = self._raw_finder.get(which, (None, None, None, "", 90, 90))
                fig    = self.finder_canvas_1.figure if which == 1 else self.finder_canvas_2.figure
                if raw[0] is not None:
                    data, wcs, center, label, fw, fh = raw
                    fig = core.render_finder_figure_from_data(center, self._selected_row.name, data, wcs, fw, label, self.in_roll.value(), fov_h_arcmin=fh, flip_horizontal=self.in_flip_horizontal.isChecked(), flip_vertical=self.in_flip_vertical.isChecked())
                else:
                    fig = core.placeholder_figure("Finder unavailable.")
                dlg.set_figure(fig, *raw)
            self._open_finder_dialog_request = None

        self.statusBar().showMessage("Finder charts updated." if data1 is not None and data2 is not None else "Some finder charts unavailable; retry or select another survey.")

    def _apply_roll_from_cache(self):
        roll = float(self.in_roll.value())
        row  = self._selected_row
        name = row.name if row else ""

        fig1 = fig2 = None
        for which in (1, 2):
            raw = self._raw_finder.get(which)
            if raw is None:
                continue
            data, wcs, coord, lbl, fov_w, fov_h = raw
            if data is None or wcs is None or coord is None:
                continue
            try:
                fig = core.render_finder_figure_from_data(
                    coord, name, data, wcs, fov_w, lbl, roll_deg=roll,
                    fov_h_arcmin=fov_h,
                    flip_horizontal=self.in_flip_horizontal.isChecked(),
                    flip_vertical=self.in_flip_vertical.isChecked())
                if which == 1:
                    fig1 = fig
                else:
                    fig2 = fig
            except Exception:
                pass
        if fig1 is not None:
            self._set_single_finder_fig(1, fig1)
        if fig2 is not None:
            self._set_single_finder_fig(2, fig2)

    def open_altitude_inspector(self):
        if not self._last_coords:
            QMessageBox.information(self, "No altitude plot", "Plan at least one target first.")
            return
        if self._alt_dialog is not None and self._alt_dialog.isVisible():
            self._alt_dialog.raise_(); self._alt_dialog.activateWindow()
            return
        dlg = AltitudeInspectorDialog(self, self._last_coords, self._last_names,
                                      self._applied_min_alt, self._applied_max_alt)
        self._alt_dialog = dlg
        dlg.finished.connect(lambda _: setattr(self, "_alt_dialog", None))
        dlg.show(); dlg.raise_(); dlg.activateWindow()

    def open_finder_inspector(self, which_fov: int):
        existing = self._finder_dialog_fov1 if which_fov == 1 else self._finder_dialog_fov2
        if existing is not None and existing.isVisible():
            existing.raise_(); existing.activateWindow()
            return

        raw    = self._raw_finder.get(which_fov, (None, None, None, "", 90, 90))
        data, wcs, coord, lbl, fov_w, fov_h = raw
        roll   = float(self.in_roll.value())
        row    = self._selected_row
        name   = row.name if row else ""

        if data is not None and wcs is not None and coord is not None:
            fig = core.render_finder_figure_from_data(
                coord, name, data, wcs, fov_w, lbl, roll_deg=roll,
                fov_h_arcmin=fov_h,
                flip_horizontal=self.in_flip_horizontal.isChecked(),
                flip_vertical=self.in_flip_vertical.isChecked(),
            )
        else:
            fig = core.placeholder_figure(
                f"Finder FOV{which_fov} is not available yet.",
                figsize=(7.8, 6.3),
            )

        dlg = FinderInspectorDialog(
            self, fig, which_fov,
            raw_data=data, raw_wcs=wcs, raw_coord=coord,
            raw_survey=lbl, raw_fov_w=fov_w, raw_fov_h=fov_h,
        )
        if which_fov == 1:
            self._finder_dialog_fov1 = dlg
            dlg.finished.connect(lambda _: setattr(self, "_finder_dialog_fov1", None))
        else:
            self._finder_dialog_fov2 = dlg
            dlg.finished.connect(lambda _: setattr(self, "_finder_dialog_fov2", None))

        dlg.show(); dlg.raise_(); dlg.activateWindow()

    def copy_altitude_plot(self):
        if self.alt_canvas is None or self.alt_canvas.figure is None:
            QMessageBox.information(self, "No altitude plot", "No plot to copy yet.")
            return
        copy_figure_to_clipboard(self.alt_canvas.figure, self, "Altitude plot copied.")

    def copy_finder_plot(self, which_fov: int):
        canvas = self.finder_canvas_1 if which_fov == 1 else self.finder_canvas_2
        if canvas is None or canvas.figure is None:
            QMessageBox.information(self, "No finder chart", "No finder chart to copy yet.")
            return
        copy_figure_to_clipboard(canvas.figure, self, f"Finder FOV{which_fov} copied.")

    def _bind_altitude_click(self):
        self.alt_canvas.mpl_connect("button_press_event",
                                    lambda e: self.open_altitude_inspector())

    def _bind_finder_clicks(self):
        self.finder_canvas_1.mpl_connect("button_press_event",
                                          lambda e: self.open_finder_inspector(1))
        self.finder_canvas_2.mpl_connect("button_press_event",
                                          lambda e: self.open_finder_inspector(2))

    def closeEvent(self, event):
        self._finder_select_debounce.stop()
        self._finder_fov_debounce.stop()
        self._roll_debounce.stop()
        self._update_timer.stop()
        self._finder_pending = self._sky_pending = False
        try:
            self._save_ui_settings()
        except Exception:
            pass
        workers = (
            list(self._finder_workers)
            + list(self._plan_workers)
            + list(self._sky_workers)
            + list(self._update_workers)
        )
        for dlg in (self._finder_dialog_fov1, self._finder_dialog_fov2, self._exposure_dialog, self._ephemeris_dialog):
            if dlg is not None:
                workers.extend(list(getattr(dlg, "_id_workers", [])))
                workers.extend(list(getattr(dlg, "_photometry_workers", [])))
                workers.extend([getattr(dlg, "_worker", None), getattr(dlg, "_finder_worker", None)])
        if defer_close(self, event, workers):
            return
        event.accept()

    def _set_altitude_fig(self, fig):
        parent = self.alt_canvas.parentWidget()
        layout = parent.layout()
        layout.removeWidget(self.alt_canvas)
        try: core.plt.close(self.alt_canvas.figure)
        except Exception: pass
        self.alt_canvas.deleteLater()
        self.alt_canvas = FigureCanvas(fig)
        self.alt_canvas.setMinimumSize(0, 0)
        layout.addWidget(self.alt_canvas, 1)
        self._bind_altitude_click()

    def _set_single_finder_fig(self, which_fov: int, fig):
        if which_fov == 1:
            old_canvas = self.finder_canvas_1
            tab_label = "FOV1"
        else:
            old_canvas = self.finder_canvas_2
            tab_label = "FOV2"

        index = self.finder_tabs.indexOf(old_canvas)
        if index < 0:
            index = 0 if which_fov == 1 else min(1, self.finder_tabs.count())
        try:
            core.plt.close(old_canvas.figure)
        except Exception:
            pass
        self.finder_tabs.removeTab(index)
        old_canvas.deleteLater()

        new_canvas = FigureCanvas(fig)
        new_canvas.setMinimumSize(0, 0)
        self.finder_tabs.insertTab(index, new_canvas, tab_label)
        if which_fov == 1:
            self.finder_canvas_1 = new_canvas
            new_canvas.mpl_connect(
                "button_press_event", lambda e: self.open_finder_inspector(1)
            )
        else:
            self.finder_canvas_2 = new_canvas
            new_canvas.mpl_connect(
                "button_press_event", lambda e: self.open_finder_inspector(2)
            )

    def _set_finder_figs(self, fig1, fig2):
        try: core.plt.close(self.finder_canvas_1.figure)
        except Exception: pass
        try: core.plt.close(self.finder_canvas_2.figure)
        except Exception: pass

        index = max(0, self.finder_tabs.currentIndex())
        self.finder_tabs.clear()
        self.finder_canvas_1.deleteLater()
        self.finder_canvas_2.deleteLater()
        self.finder_canvas_1 = FigureCanvas(fig1)
        self.finder_canvas_2 = FigureCanvas(fig2)
        self.finder_tabs.addTab(self.finder_canvas_1, "FOV1")
        self.finder_tabs.addTab(self.finder_canvas_2, "FOV2")
        self.finder_tabs.setCurrentIndex(index)
        self._bind_finder_clicks()

    def _append_table_row(self, row: PlanRow):
        r = self.tbl.rowCount()
        self.tbl.insertRow(r)
        vals = [row.name, row.ra, row.dec, str(row.priority),
                row.vmag, row.visible_windows,
                row.notes.strip() if row.notes else ""]
        for c, v in enumerate(vals):
            it = QTableWidgetItem(v)
            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            if c in (5, 6) and str(v).strip():
                it.setToolTip(str(v))
            self.tbl.setItem(r, c, it)
