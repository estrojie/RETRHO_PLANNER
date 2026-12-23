"""Qt dialog for generating JPL Horizons ephemerides."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from PySide6.QtCore import QThread, Signal, Qt, QTimer, QSignalBlocker
from PySide6.QtGui import QFont, QGuiApplication, QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGridLayout, QSplitter,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

from astropy.coordinates import SkyCoord
import astropy.units as u

import ephemeris
import planner_core as core
from planner_ui.common import fit_window_to_screen, configure_interactive_widgets, defer_close, AdaptiveWorkspace
from matplotlib.figure import Figure


class EphemerisWorker(QThread):
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, request: ephemeris.EphemerisRequest):
        super().__init__()
        self.request = request

    def run(self):
        try:
            result = ephemeris.query_horizons_ephemeris(self.request)
            if not self.isInterruptionRequested():
                self.completed.emit(result)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(str(exc))


class EphemerisFinderWorker(QThread):
    completed = Signal(object, str)
    failed = Signal(str)

    def __init__(
        self,
        *,
        target_name: str,
        epoch_label: str,
        ra_deg: float,
        dec_deg: float,
        fov_w_arcmin: int,
        fov_h_arcmin: int,
        mode: str,
        roll_deg: float,
        flip_horizontal: bool,
        flip_vertical: bool,
    ):
        super().__init__()
        self.target_name = str(target_name)
        self.epoch_label = str(epoch_label)
        self.ra_deg = float(ra_deg)
        self.dec_deg = float(dec_deg)
        self.fov_w_arcmin = int(fov_w_arcmin)
        self.fov_h_arcmin = int(fov_h_arcmin)
        self.mode = str(mode)
        self.roll_deg = float(roll_deg)
        self.flip_horizontal = bool(flip_horizontal)
        self.flip_vertical = bool(flip_vertical)

    def run(self):
        try:
            coord = SkyCoord(
                self.ra_deg * u.deg,
                self.dec_deg * u.deg,
                frame="icrs",
            )
            data, wcs, survey_label = core.fetch_finder_raw(
                coord,
                self.fov_w_arcmin,
                self.mode,
                fov_h_arcmin=self.fov_h_arcmin,
            )
            if self.isInterruptionRequested():
                return
            if data is None or wcs is None:
                raise RuntimeError(
                    "No finder image was returned for this position and survey."
                )

            display_name = f"{self.target_name} — {self.epoch_label}"
            fig = core.render_finder_figure_from_data(
                coord,
                display_name,
                data,
                wcs,
                self.fov_w_arcmin,
                survey_label,
                self.roll_deg,
                fov_h_arcmin=self.fov_h_arcmin,
                flip_horizontal=self.flip_horizontal,
                flip_vertical=self.flip_vertical,
            )
            if not self.isInterruptionRequested():
                self.completed.emit(fig, survey_label)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(str(exc))


class EphemerisDialog(QDialog):
    TYPE_OPTIONS = (
        ("Automatic", None),
        ("Small body (asteroid/comet)", "smallbody"),
        ("Major body / satellite / spacecraft", None),
    )

    TABLE_COLUMNS = (
        ("Local time", "time_local"),
        ("RA", "ra_hms"),
        ("Dec", "dec_dms"),
        ("Alt (deg)", "alt_deg"),
        ("Az (deg)", "az_deg"),
        ("Airmass", "airmass"),
        ("V mag", "v_mag"),
        ("Sky motion (arcsec/min)", "sky_motion_arcsec_min"),
        ("Moon sep. (deg)", "moon_separation_deg"),
        ("Moon illum. (%)", "moon_illumination_pct"),
        ("Solar elong. (deg)", "solar_elongation_deg"),
    )

    def __init__(
        self,
        parent=None,
        *,
        site,
        planning_date,
        min_alt_deg: float,
        max_alt_deg: float,
        finder_fov_w_arcmin: int = 20,
        finder_fov_h_arcmin: int = 20,
        finder_mode: str = "DSS",
        finder_roll_deg: float = 0.0,
        finder_flip_horizontal: bool = False,
        finder_flip_vertical: bool = False,
        embedded: bool = False,
    ):
        super().__init__(parent, Qt.Widget if embedded else Qt.Dialog)
        self._embedded = embedded
        self.setWindowTitle("JPL Horizons Ephemeris Generator")
        if not embedded:
            self.setWindowFlags(self.windowFlags() | Qt.WindowMinimizeButtonHint | Qt.WindowMaximizeButtonHint | Qt.WindowCloseButtonHint)
            self.setSizeGripEnabled(True)
            fit_window_to_screen(self, 1450, 900, min_w=680, min_h=480)

        self.site = site
        self.planning_date = planning_date
        self.min_alt_deg = float(min_alt_deg)
        self.max_alt_deg = float(max_alt_deg)
        self.finder_fov_w_arcmin = int(finder_fov_w_arcmin)
        self.finder_fov_h_arcmin = int(finder_fov_h_arcmin)
        self.finder_mode = str(finder_mode)
        self.finder_roll_deg = float(finder_roll_deg)
        self.finder_flip_horizontal = bool(finder_flip_horizontal)
        self.finder_flip_vertical = bool(finder_flip_vertical)
        self._worker = None
        self._finder_worker = None
        self._result = None
        self._query_revision = 0
        self._finder_revision = 0
        self._finder_pending = False
        self._epoch_key = None
        self._shutdown = False
        self._finder_timer = QTimer(self)
        self._finder_timer.setSingleShot(True)
        self._finder_timer.setInterval(450)
        self._finder_timer.timeout.connect(self.generate_finder_chart)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Top-left: request/data-entry area.
        setup = QGroupBox("Ephemeris Request")
        setup_layout = QVBoxLayout(setup)
        setup_layout.setContentsMargins(10, 10, 10, 10)
        setup_layout.setSpacing(8)

        intro = QLabel(
            "Generate a topocentric JPL Horizons ephemeris for the planner's "
            "active observatory and observing night. Times are shown in the "
            "site timezone and cover 17:00–07:00."
        )
        intro.setWordWrap(True)
        setup_layout.addWidget(intro)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

        self.target_edit = QLineEdit()
        self.target_edit.setPlaceholderText(
            "e.g. 433 Eros, 1 Ceres, Mars, C/2023 A3"
        )

        self.type_combo = QComboBox()
        for label, value in self.TYPE_OPTIONS:
            self.type_combo.addItem(label, value)

        self.step_spin = QSpinBox()
        self.step_spin.setRange(1, 60)
        self.step_spin.setValue(5)
        self.step_spin.setSuffix(" min")

        site_text = (
            f"{self.site.name} — "
            f"{self.site.lat:.6f}°, {self.site.lon:.6f}°, "
            f"{self.site.height_m:.0f} m"
        )
        self.site_label = QLabel(site_text)
        self.site_label.setWordWrap(True)

        self.date_label = QLabel(
            f"{self.planning_date.isoformat()} 17:00 → "
            f"{(self.planning_date + pd.Timedelta(days=1)).isoformat()} 07:00 "
            f"({self.site.timezone})"
        )
        self.date_label.setWordWrap(True)

        form.addRow("Target:", self.target_edit)
        form.addRow("Target type:", self.type_combo)
        form.addRow("Sampling:", self.step_spin)
        form.addRow("Observatory:", self.site_label)
        form.addRow("Night:", self.date_label)
        setup_layout.addLayout(form)

        actions = QHBoxLayout()
        self.generate_btn = QPushButton("Generate Ephemeris")
        self.generate_btn.clicked.connect(self.generate)
        self.generate_btn.setProperty("primaryButton", True)
        self.generate_btn.setCursor(Qt.PointingHandCursor)

        self.export_btn = QPushButton("Export CSV…")
        self.export_btn.clicked.connect(self.export_csv)
        self.export_btn.setEnabled(False)

        actions.addWidget(self.generate_btn)
        actions.addWidget(self.export_btn)
        actions.addStretch(1)
        setup_layout.addLayout(actions)

        self.status_label = QLabel(
            "Enter a Solar System target and generate an ephemeris."
        )
        self.status_label.setWordWrap(True)
        setup_layout.addWidget(self.status_label)
        setup_layout.addStretch(1)

        # Top-right: altitude plot.
        altitude_box = QGroupBox("Altitude")
        altitude_layout = QVBoxLayout(altitude_box)
        altitude_layout.setContentsMargins(8, 8, 8, 8)
        altitude_layout.setSpacing(6)

        altitude_tools = QHBoxLayout()
        self.copy_altitude_btn = QPushButton("Copy Altitude Plot")
        self.copy_altitude_btn.clicked.connect(self.copy_altitude_plot)
        self.copy_altitude_btn.setEnabled(False)
        altitude_tools.addWidget(self.copy_altitude_btn)
        altitude_tools.addStretch(1)
        altitude_layout.addLayout(altitude_tools)

        self.canvas = FigureCanvas(self._empty_figure())
        self.canvas.setMinimumSize(0, 0)
        altitude_layout.addWidget(self.canvas, 1)

        # Bottom-left: ephemeris table.
        table_box = QGroupBox("Ephemeris Table")
        table_layout = QVBoxLayout(table_box)
        table_layout.setContentsMargins(8, 8, 8, 8)
        table_layout.setSpacing(6)

        table_tools = QHBoxLayout()
        table_tools.addWidget(QLabel("Log image cadence:"))
        self.copy_cadence_combo = QComboBox()
        for minutes in (5, 10, 15, 30, 60):
            self.copy_cadence_combo.addItem(f"{minutes} min", minutes)
        self.copy_cadence_combo.setCurrentText("15 min")
        self.copy_cadence_combo.setToolTip(
            "Sampling used only for the copied observing-log image. "
            "The on-screen table and CSV keep the full ephemeris sampling."
        )
        table_tools.addWidget(self.copy_cadence_combo)

        self.copy_table_btn = QPushButton("Copy Readable Table")
        self.copy_table_btn.clicked.connect(self.copy_table_image)
        self.copy_table_btn.setEnabled(False)
        table_tools.addWidget(self.copy_table_btn)
        table_tools.addStretch(1)
        table_layout.addLayout(table_tools)

        self.table = QTableWidget(0, len(self.TABLE_COLUMNS))
        self.table.setHorizontalHeaderLabels([c[0] for c in self.TABLE_COLUMNS])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.itemSelectionChanged.connect(self._on_epoch_selection_changed)
        self.table.setAlternatingRowColors(True)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        header = self.table.horizontalHeader()
        for col in range(len(self.TABLE_COLUMNS)):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        header.setStretchLastSection(False)
        table_layout.addWidget(self.table, 1)

        # Bottom-right: epoch-specific finder chart.
        finder_box = QGroupBox("Finder Chart")
        finder_layout = QVBoxLayout(finder_box)
        finder_layout.setContentsMargins(8, 8, 8, 8)
        finder_layout.setSpacing(6)

        self.finder_epoch_label = QLabel(
            "Select an ephemeris row to choose the finder-chart epoch."
        )
        self.finder_epoch_label.setWordWrap(True)
        finder_layout.addWidget(self.finder_epoch_label)

        finder_tools = QHBoxLayout()
        self.generate_finder_btn = QPushButton("Refresh finder")
        self.generate_finder_btn.clicked.connect(self.generate_finder_chart)
        self.generate_finder_btn.setEnabled(False)
        self.copy_finder_btn = QPushButton("Copy Finder Chart")
        self.copy_finder_btn.clicked.connect(self.copy_finder_chart)
        self.copy_finder_btn.setEnabled(False)
        finder_tools.addWidget(self.generate_finder_btn)
        finder_tools.addWidget(self.copy_finder_btn)
        finder_tools.addStretch(1)
        finder_layout.addLayout(finder_tools)

        self.finder_canvas = FigureCanvas(self._empty_finder_figure())
        self.finder_canvas.setMinimumSize(0, 0)
        finder_layout.addWidget(self.finder_canvas, 1)

        left = QSplitter(Qt.Vertical)
        right = QSplitter(Qt.Vertical)
        for splitter, panels in ((left, (setup, table_box)), (right, (altitude_box, finder_box))):
            splitter.setChildrenCollapsible(False)
            for panel in panels:
                splitter.addWidget(panel)
            splitter.setStretchFactor(0, 1)
            splitter.setStretchFactor(1, 1)
        left.setSizes([290, 360])
        right.setSizes([310, 340])
        self._workspace = AdaptiveWorkspace(left, right, threshold=1060,
                                            wide_height=660, compact_height=1320)
        root.addWidget(self._workspace, 1)
        if not embedded:
            close_btn = QPushButton("Close")
            close_btn.clicked.connect(self.close)
            root.addWidget(close_btn, alignment=Qt.AlignRight)
        configure_interactive_widgets(self)
        if self._embedded:
            for button in self.findChildren(QPushButton):
                button.setAutoDefault(False)
                button.setDefault(False)

    def stop_pending(self):
        self._shutdown = True
        self._finder_timer.stop()
        self._finder_pending = False
        self._query_revision += 1
        self._finder_revision += 1

    def update_session(self, site, planning_date, min_alt, max_alt):
        new = (site, planning_date, float(min_alt), float(max_alt))
        if new == (self.site, self.planning_date, self.min_alt_deg, self.max_alt_deg):
            return
        self.site, self.planning_date, self.min_alt_deg, self.max_alt_deg = new
        self.site_label.setText(f"{site.name} — {site.lat:.6f}°, {site.lon:.6f}°, {site.height_m:.0f} m")
        self.date_label.setText(f"{planning_date.isoformat()} 17:00 → {(planning_date + pd.Timedelta(days=1)).isoformat()} 07:00 ({site.timezone})")
        self._query_revision += 1
        if self._worker is not None:
            self._worker.requestInterruption()
        self._clear_results()
        self.status_label.setText("Session changed. Generate an ephemeris for the new observing night.")

    def update_finder_settings(self, width, height, mode, roll, flip_h, flip_v):
        new = (width, height, mode, roll, flip_h, flip_v)
        if new == (self.finder_fov_w_arcmin, self.finder_fov_h_arcmin, self.finder_mode,
                   self.finder_roll_deg, self.finder_flip_horizontal, self.finder_flip_vertical):
            return
        (self.finder_fov_w_arcmin, self.finder_fov_h_arcmin, self.finder_mode,
         self.finder_roll_deg, self.finder_flip_horizontal, self.finder_flip_vertical) = new
        self._on_epoch_selection_changed(force=True)

    def activate_workspace(self):
        if self._selected_row() is not None and not self.copy_finder_btn.isEnabled() and self._finder_worker is None:
            self._finder_timer.start()

    def _clear_results(self):
        self._result = None
        with QSignalBlocker(self.table):
            self.table.setRowCount(0)
        self._set_plot(self._empty_figure())
        self._on_epoch_selection_changed(force=True)
        self.export_btn.setEnabled(False)
        self.copy_table_btn.setEnabled(False)
        self.copy_altitude_btn.setEnabled(False)

    @staticmethod
    def _empty_finder_figure():
        fig = Figure(figsize=(7.0, 5.0), facecolor="#111720")
        ax = fig.subplots()
        ax.text(
            0.5,
            0.5,
            "Select an ephemeris row.",
            ha="center",
            va="center", color="#a6b7ca", wrap=True,
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    @staticmethod
    def _empty_figure():
        fig = Figure(figsize=(8.5, 3.4), facecolor="#111720")
        ax = fig.subplots()
        ax.text(
            0.5, 0.5,
            "Generate an ephemeris to view altitude.",
            ha="center", va="center", color="#a6b7ca", wrap=True, transform=ax.transAxes,
        )
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    def _request(self):
        id_type = self.type_combo.currentData()
        return ephemeris.EphemerisRequest(
            target=self.target_edit.text().strip(),
            planning_date=self.planning_date,
            site_lat_deg=self.site.lat,
            site_lon_deg=self.site.lon,
            site_elevation_m=self.site.height_m,
            timezone_name=self.site.timezone,
            step_minutes=int(self.step_spin.value()),
            id_type=id_type,
        )

    def generate(self):
        if self._worker is not None or self._shutdown:
            return

        try:
            request = self._request()
            request.validate()
        except Exception as exc:
            QMessageBox.warning(self, "Invalid Ephemeris Request", str(exc))
            return

        self._query_revision += 1
        revision = self._query_revision
        self._clear_results()
        for control in (self.target_edit, self.type_combo, self.step_spin):
            control.setEnabled(False)
        self.generate_btn.setEnabled(False)
        self.generate_btn.setText("Querying JPL Horizons…")
        self.export_btn.setEnabled(False)
        self.copy_table_btn.setEnabled(False)
        self.copy_altitude_btn.setEnabled(False)
        self.generate_finder_btn.setEnabled(False)
        self.copy_finder_btn.setEnabled(False)
        self.status_label.setText(
            f"Querying JPL Horizons for {request.target!r}. "
            "This requires an internet connection."
        )

        worker = EphemerisWorker(request)
        self._worker = worker
        worker.completed.connect(lambda frame: self._query_finished(frame) if revision == self._query_revision and not self._shutdown else None)
        worker.failed.connect(lambda message: self._query_failed(message) if revision == self._query_revision and not self._shutdown else None)
        worker.finished.connect(self._worker_finished)
        worker.start()

    def _worker_finished(self):
        for control in (self.target_edit, self.type_combo, self.step_spin):
            control.setEnabled(True)
        self.generate_btn.setEnabled(True)
        self.generate_btn.setText("Generate Ephemeris")
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.deleteLater()

    def _query_failed(self, message: str):
        self.status_label.setText(
            f"Horizons query failed: {message}. Retry or try a numeric designation and target type.")

    def _query_finished(self, frame):
        self._result = frame.copy()
        with QSignalBlocker(self.table):
            self._populate_table(frame)
        self._set_plot(self._build_altitude_figure(frame))
        self.export_btn.setEnabled(True)
        self.copy_table_btn.setEnabled(True)
        self.copy_altitude_btn.setEnabled(True)
        self._select_default_epoch()
        self._on_epoch_selection_changed()

        windows = ephemeris.altitude_windows(
            frame,
            self.min_alt_deg,
            self.max_alt_deg,
        )
        target = str(frame.iloc[0]["target"]) if len(frame) else self.target_edit.text()
        if windows:
            window_text = "; ".join(
                f"{a.strftime('%H:%M')}–{b.strftime('%H:%M')}"
                for a, b in windows
            )
            self.status_label.setText(
                f"{target}: {len(frame)} samples. Within the planner altitude "
                f"limits ({self.min_alt_deg:.0f}°–{self.max_alt_deg:.0f}°): "
                f"{window_text}."
            )
        else:
            self.status_label.setText(
                f"{target}: {len(frame)} samples. The target does not enter "
                f"the planner altitude range of {self.min_alt_deg:.0f}°–"
                f"{self.max_alt_deg:.0f}° during this night."
            )

    @staticmethod
    def _display_value(column: str, value) -> str:
        if column == "time_local":
            try:
                return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M")
            except Exception:
                return str(value)
        if column in {"ra_hms", "dec_dms"}:
            return str(value)
        try:
            number = float(value)
            if not np.isfinite(number):
                return "—"
            if column == "v_mag":
                return f"{number:.2f}"
            if column in {"airmass"}:
                return f"{number:.3f}"
            if "motion" in column:
                return f"{number:.3f}"
            return f"{number:.2f}"
        except Exception:
            text = str(value).strip()
            return text if text else "—"

    def _populate_table(self, frame):
        self.table.setRowCount(len(frame))
        for r, (_, row) in enumerate(frame.iterrows()):
            for c, (_, column) in enumerate(self.TABLE_COLUMNS):
                value = row.get(column, "")
                item = QTableWidgetItem(self._display_value(column, value))
                self.table.setItem(r, c, item)


    def _select_default_epoch(self):
        if self._result is None or self._result.empty:
            return

        alt = pd.to_numeric(
            self._result["alt_deg"], errors="coerce"
        ).to_numpy(dtype=float)
        finite = np.isfinite(alt)
        allowed = (
            finite
            & (alt >= self.min_alt_deg)
            & (alt <= self.max_alt_deg)
        )
        candidates = np.flatnonzero(allowed)
        if len(candidates):
            row = int(candidates[np.argmax(alt[candidates])])
        else:
            candidates = np.flatnonzero(finite)
            row = int(candidates[np.argmax(alt[candidates])]) if len(candidates) else 0

        row = max(0, min(row, self.table.rowCount() - 1))
        self.table.setCurrentCell(row, 0)
        self.table.selectRow(row)
        item = self.table.item(row, 0)
        if item is not None:
            self.table.scrollToItem(item)

    def _selected_row(self):
        if self._result is None or self._result.empty:
            return None
        row = self.table.currentRow()
        if row < 0 or row >= len(self._result) or not self.table.selectionModel().selectedRows():
            return None
        return self._result.iloc[row]

    def _on_epoch_selection_changed(self, force=False):
        row = self._selected_row()
        key = (self._query_revision, self.table.currentRow()) if row is not None else None
        if key == self._epoch_key and not force:
            return
        self._epoch_key = key
        self._finder_revision += 1
        self._finder_timer.stop()
        self._finder_pending = False
        self.copy_finder_btn.setEnabled(False)
        self._set_finder_plot(self._empty_finder_figure())
        if self._finder_worker is not None:
            self._finder_worker.requestInterruption()
        if self._result is not None and self.canvas.figure.axes:
            ax = self.canvas.figure.axes[0]
            for artist in list(ax.lines):
                if artist.get_gid() == "selected-epoch":
                    artist.remove()
            if row is not None:
                cursor = ax.axvline(pd.Timestamp(row["time_local"]).to_pydatetime(), color="#82baf7", lw=2, alpha=.85)
                cursor.set_gid("selected-epoch")
            self.canvas.draw_idle()
        if row is None:
            self.finder_epoch_label.setText("Select an ephemeris row to choose the finder epoch.")
            self.generate_finder_btn.setEnabled(False)
            return
        timestamp = pd.Timestamp(row["time_local"])
        ra, dec = str(row.get("ra_hms", "")), str(row.get("dec_dms", ""))
        alt = self._display_value("alt_deg", row.get("alt_deg", np.nan))
        self.finder_epoch_label.setText(f"{timestamp:%Y-%m-%d %H:%M %Z} · RA {ra} · Dec {dec} · Alt {alt}°")
        try:
            valid = np.isfinite(float(row["ra_deg"])) and np.isfinite(float(row["dec_deg"]))
        except (ValueError, TypeError, KeyError):
            valid = False
        self.generate_finder_btn.setEnabled(bool(valid))
        if valid and self.isVisible() and not self._shutdown:
            self._finder_timer.start()

    def generate_finder_chart(self):
        if self._shutdown:
            return
        self._finder_timer.stop()
        row = self._selected_row()
        if row is None:
            return
        try:
            ra_deg, dec_deg = float(row["ra_deg"]), float(row["dec_deg"])
            if not np.isfinite(ra_deg) or not np.isfinite(dec_deg):
                return
        except (TypeError, ValueError, KeyError):
            return
        self._finder_revision += 1
        revision = self._finder_revision
        if self._finder_worker is not None:
            self._finder_worker.requestInterruption()
            self._finder_pending = True
            return
        self._finder_pending = False
        timestamp = pd.Timestamp(row["time_local"])
        epoch_label = timestamp.strftime("%Y-%m-%d %H:%M %Z")
        target = str(row.get("target", "")).strip() or self.target_edit.text().strip()
        self.generate_finder_btn.setText("Loading finder…")
        self.copy_finder_btn.setEnabled(False)
        self.finder_epoch_label.setText(f"Loading {self.finder_mode} finder for {target} at {epoch_label}…")
        worker = EphemerisFinderWorker(
            target_name=target, epoch_label=epoch_label,
            ra_deg=ra_deg, dec_deg=dec_deg,
            fov_w_arcmin=self.finder_fov_w_arcmin, fov_h_arcmin=self.finder_fov_h_arcmin,
            mode=self.finder_mode, roll_deg=self.finder_roll_deg,
            flip_horizontal=self.finder_flip_horizontal, flip_vertical=self.finder_flip_vertical)
        self._finder_worker = worker
        worker.completed.connect(lambda fig, survey: self._finder_finished(fig, survey, target, epoch_label)
                                 if revision == self._finder_revision and not self._shutdown else None)
        worker.failed.connect(lambda message: self._finder_failed(message)
                              if revision == self._finder_revision and not self._shutdown else None)
        worker.finished.connect(self._finder_worker_finished)
        worker.start()

    def _finder_finished(self, figure, survey_label: str, target: str, epoch_label: str):
        if self._shutdown:
            return
        self._set_finder_plot(figure)
        self.copy_finder_btn.setEnabled(True)
        self.finder_epoch_label.setText(f"{target} at {epoch_label} — {survey_label}; FOV {self.finder_fov_w_arcmin}′ × {self.finder_fov_h_arcmin}′")

    def _finder_failed(self, message: str):
        self.finder_epoch_label.setText(f"Finder unavailable: {message}. Refresh to retry.")
        self.copy_finder_btn.setEnabled(False)
        self._set_finder_plot(self._empty_finder_figure())

    def _finder_worker_finished(self):
        worker = self._finder_worker
        self._finder_worker = None
        if worker is not None:
            worker.deleteLater()
        self.generate_finder_btn.setText("Refresh finder")
        if self._finder_pending and not self._shutdown:
            self.generate_finder_chart()

    def _set_finder_plot(self, figure):
        parent = self.finder_canvas.parentWidget()
        layout = parent.layout()
        layout.removeWidget(self.finder_canvas)
        try:
            plt.close(self.finder_canvas.figure)
        except Exception:
            pass
        self.finder_canvas.deleteLater()
        self.finder_canvas = FigureCanvas(figure)
        self.finder_canvas.setMinimumSize(0, 0)
        layout.addWidget(self.finder_canvas, 1)

    def _copy_figure(
        self,
        figure,
        success_message: str,
        *,
        export_size_inches: tuple[float, float],
        export_dpi: int = 220,
    ):
        """Copy a figure at a stable export size, independent of window geometry."""
        original_size = tuple(float(v) for v in figure.get_size_inches())
        try:
            figure.set_size_inches(*export_size_inches, forward=False)
            try:
                figure.tight_layout()
            except Exception:
                pass
            buf = BytesIO()
            figure.savefig(
                buf,
                format="png",
                dpi=int(export_dpi),
                bbox_inches="tight",
            )
            image = QImage.fromData(buf.getvalue(), "PNG")
            if image.isNull():
                raise RuntimeError("Failed to create clipboard image.")
            QGuiApplication.clipboard().setPixmap(QPixmap.fromImage(image))
            self.status_label.setText(success_message)
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Clipboard Error",
                f"Could not copy image.\n\n{exc}",
            )
        finally:
            try:
                figure.set_size_inches(*original_size, forward=False)
                figure.canvas.draw_idle()
            except Exception:
                pass

    def _log_export_rows(self) -> list[int]:
        """Choose readable rows for the clipboard image without changing raw data."""
        if self._result is None or self._result.empty:
            return []

        requested_minutes = int(self.copy_cadence_combo.currentData() or 15)
        times = pd.DatetimeIndex(self._result["time_local"])
        if len(times) <= 1:
            return [0]

        # Select rows nearest to a regular cadence anchored at the first sample.
        start = times[0]
        stop = times[-1]
        wanted = pd.date_range(
            start=start,
            end=stop,
            freq=f"{requested_minutes}min",
        )
        time_ns = times.asi8
        selected = []
        for target in wanted:
            target_ns = pd.Timestamp(target).value
            pos = int(np.searchsorted(time_ns, target_ns))
            choices = []
            if 0 <= pos < len(times):
                choices.append(pos)
            if 0 <= pos - 1 < len(times):
                choices.append(pos - 1)
            if choices:
                best = min(
                    choices,
                    key=lambda idx: abs(int(time_ns[idx]) - int(target_ns)),
                )
                if not selected or best != selected[-1]:
                    selected.append(best)

        if selected and selected[-1] != len(times) - 1:
            selected.append(len(times) - 1)
        return selected or list(range(len(times)))

    def _build_log_table_export_widget(self):
        rows = self._log_export_rows()
        export_table = QTableWidget(
            len(rows),
            self.table.columnCount(),
            self,
        )
        export_table.setAttribute(Qt.WA_DontShowOnScreen, True)
        export_table.setHorizontalHeaderLabels(
            [label for label, _column in self.TABLE_COLUMNS]
        )
        export_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        export_table.setAlternatingRowColors(True)
        export_table.setWordWrap(False)
        export_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        export_table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        export_table.verticalHeader().setVisible(False)

        font = QFont(export_table.font())
        font.setPointSize(max(10, font.pointSize() + 2))
        export_table.setFont(font)
        header_font = QFont(font)
        header_font.setBold(True)
        export_table.horizontalHeader().setFont(header_font)

        for export_r, source_r in enumerate(rows):
            for c in range(self.table.columnCount()):
                source = self.table.item(source_r, c)
                export_table.setItem(
                    export_r,
                    c,
                    QTableWidgetItem(source.text() if source is not None else ""),
                )

        export_table.resizeColumnsToContents()
        export_table.resizeRowsToContents()

        for c in range(export_table.columnCount()):
            export_table.setColumnWidth(
                c,
                max(96, min(export_table.columnWidth(c) + 20, 320)),
            )
        for r in range(export_table.rowCount()):
            export_table.setRowHeight(r, max(30, export_table.rowHeight(r) + 6))

        width = (
            export_table.frameWidth() * 2
            + sum(export_table.columnWidth(c) for c in range(export_table.columnCount()))
            + 6
        )
        height = (
            export_table.frameWidth() * 2
            + export_table.horizontalHeader().height()
            + sum(export_table.rowHeight(r) for r in range(export_table.rowCount()))
            + 6
        )
        export_table.resize(int(width), int(height))
        export_table.ensurePolished()
        return export_table, int(width), int(height), rows

    def copy_table_image(self):
        if self._result is None or self._result.empty:
            return
        export_table = None
        try:
            export_table, width, height, rows = self._build_log_table_export_widget()
            pixmap = QPixmap(width, height)
            pixmap.fill(Qt.transparent)
            export_table.render(pixmap)
            if pixmap.isNull():
                raise RuntimeError("Failed to render the ephemeris log table.")
            QGuiApplication.clipboard().setPixmap(pixmap)
            cadence = int(self.copy_cadence_combo.currentData() or 15)
            self.status_label.setText(
                f"Readable ephemeris table copied ({len(rows)} rows at "
                f"approximately {cadence}-minute cadence)."
            )
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Clipboard Error",
                f"Could not copy the ephemeris table.\n\n{exc}",
            )
        finally:
            if export_table is not None:
                export_table.deleteLater()

    def copy_altitude_plot(self):
        if self._result is None or self._result.empty:
            return
        export_fig = self._build_altitude_figure(
            self._result,
            figsize=(11.0, 5.5),
        )
        try:
            self._copy_figure(
                export_fig,
                "Altitude plot copied at full export size.",
                export_size_inches=(11.0, 5.5),
            )
        finally:
            plt.close(export_fig)

    def copy_finder_chart(self):
        if not self.copy_finder_btn.isEnabled():
            return
        self._copy_figure(
            self.finder_canvas.figure,
            "Finder chart copied at full export size.",
            export_size_inches=(8.0, 8.0),
        )

    def _build_altitude_figure(self, frame, figsize=(8.5, 3.4)):
        fig = Figure(figsize=figsize)
        ax = fig.subplots()
        fig.patch.set_facecolor("#111720")
        ax.set_facecolor("#111720")
        ax.tick_params(colors="#c4d2e1")
        for spine in ax.spines.values():
            spine.set_color("#64758a")
        ax.xaxis.label.set_color("#c4d2e1")
        ax.yaxis.label.set_color("#c4d2e1")
        ax.title.set_color("#e0eaf6")
        times = pd.DatetimeIndex(frame["time_local"])
        alt = pd.to_numeric(frame["alt_deg"], errors="coerce").to_numpy(dtype=float)

        ax.plot(times.to_pydatetime(), alt, linewidth=2, color="#82baf7")
        ax.axhline(
            self.min_alt_deg,
            linestyle="--",
            linewidth=1,
            label=f"Min altitude {self.min_alt_deg:.0f}°",
        )
        ax.axhline(
            self.max_alt_deg,
            linestyle="--",
            linewidth=1,
            label=f"Max altitude {self.max_alt_deg:.0f}°",
        )
        ax.fill_between(
            times.to_pydatetime(),
            self.min_alt_deg,
            self.max_alt_deg,
            alpha=0.08,
        )
        ax.set_ylim(0, 90)
        ax.set_ylabel("Altitude (deg)")
        ax.set_xlabel(f"Local time ({self.site.timezone})")
        target = str(frame.iloc[0]["target"]) if len(frame) else "Target"
        ax.set_title(f"{target} — topocentric altitude")
        ax.xaxis.set_major_formatter(
            mdates.DateFormatter("%H:%M", tz=ZoneInfo(self.site.timezone))
        )
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", facecolor="#18212d", labelcolor="#e0eaf6")
        fig.autofmt_xdate(rotation=0)
        fig.tight_layout()
        return fig

    def _set_plot(self, figure):
        parent = self.canvas.parentWidget()
        layout = parent.layout()
        layout.removeWidget(self.canvas)
        try:
            plt.close(self.canvas.figure)
        except Exception:
            pass
        self.canvas.deleteLater()
        self.canvas = FigureCanvas(figure)
        self.canvas.setMinimumSize(0, 0)
        layout.addWidget(self.canvas)

    def export_csv(self):
        if self._result is None or self._result.empty:
            QMessageBox.information(self, "No Ephemeris", "Generate an ephemeris first.")
            return

        target = str(self._result.iloc[0]["target"]).strip() or "ephemeris"
        safe_target = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_"
            for ch in target
        ).strip("_")
        suggested = f"{safe_target}_{self.planning_date.isoformat()}_ephemeris.csv"

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Ephemeris CSV",
            suggested,
            "CSV files (*.csv)",
        )
        if not path:
            return

        export = self._result.copy()
        export["time_local"] = pd.DatetimeIndex(export["time_local"]).astype(str)
        export["time_utc"] = pd.DatetimeIndex(export["time_utc"]).astype(str)
        export.to_csv(Path(path), index=False)
        self.status_label.setText(f"Exported ephemeris to {path}")

    def reject(self):
        if not self._embedded:
            super().reject()

    def closeEvent(self, event):
        self.stop_pending()
        if defer_close(self, event, [self._worker, self._finder_worker]):
            return
        event.accept()
