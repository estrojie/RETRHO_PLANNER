# main.py
from __future__ import annotations
import re

import numpy as np

from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavigationToolbar,
)
from matplotlib.patches import Rectangle

from PySide6.QtCore    import (
    Qt, QSize, QTimer, QSignalBlocker
)
from PySide6.QtGui     import (
    QTextDocument, QFont,
)
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel, QPushButton, QMessageBox, QSpinBox,
    QAbstractItemView, QDoubleSpinBox, QDialog,
    QListWidget, QListWidgetItem, QCheckBox, QGridLayout, QSlider,
)

from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.wcs import WCS

import planner_core as core

from planner_ui.common import (fit_window_to_screen, configure_interactive_widgets,
    style_toolbar_button, std_icon, copy_figure_to_clipboard, defer_close)
from planner_ui.workers import StarIdWorker

class AltitudeInspectorDialog(QDialog):
    def __init__(self, parent, coords, names, min_alt, max_alt):
        super().__init__(parent)
        self.setWindowTitle("Altitude/Airmass Inspector")
        fit_window_to_screen(self, 1100, 650, min_w=720, min_h=500)

        self.coords = list(coords)
        self.names  = list(names)
        self.site = core.get_site_config()
        self.planning_date = core.get_planning_date()
        self.min_alt = float(min_alt)
        self.max_alt = float(max_alt)
        self.max_selected_objects = 5
        self._updating_selection  = False

        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(12)

        controls  = QWidget()
        cl        = QVBoxLayout(controls)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(10)

        self.chk_airmass = QCheckBox("Show Airmass (instead of Altitude)")
        self.chk_airmass.stateChanged.connect(self._replot)
        self.chk_utc = QCheckBox("Show UTC (instead of local time)")
        self.chk_utc.stateChanged.connect(self._replot)

        self.listw = QListWidget()
        self.listw.setSelectionMode(QAbstractItemView.MultiSelection)
        for nm in self.names:
            it = QListWidgetItem(nm)
            self.listw.addItem(it)
        self.listw.itemSelectionChanged.connect(self._on_selection_changed)

        lbl = QLabel("Objects to display (max 5):")

        btn_first5 = QPushButton("Select First 5")
        btn_first5.clicked.connect(self._select_first_five)

        btn_none = QPushButton("Unselect All")
        btn_none.clicked.connect(self._unselect_all)

        self.btn_copy_plot = QPushButton("Copy Plot")
        style_toolbar_button(self.btn_copy_plot)
        self.btn_copy_plot.setIcon(std_icon(self, "SP_DialogSaveButton"))
        self.btn_copy_plot.clicked.connect(
            lambda: copy_figure_to_clipboard(self.canvas.figure, self, "Altitude plot copied."))

        cl.addWidget(self.chk_airmass)
        cl.addWidget(self.chk_utc)
        cl.addWidget(lbl)
        cl.addWidget(btn_first5)
        cl.addWidget(btn_none)
        cl.addWidget(self.btn_copy_plot)
        cl.addWidget(self.listw, 1)
        controls.setMinimumWidth(180)
        controls.setMaximumWidth(250)

        plot_w = QWidget()
        plot_l = QVBoxLayout(plot_w)
        plot_l.setContentsMargins(0, 0, 0, 0)
        self.canvas  = None
        self.toolbar = None
        root.addWidget(controls)
        root.addWidget(plot_w, 1)
        self._plot_widget = plot_w
        self._plot_layout = plot_l

        configure_interactive_widgets(self)
        self._select_first_five()

    def _replace_plot(self, fig):
        if self.toolbar is not None:
            self._plot_layout.removeWidget(self.toolbar)
            self.toolbar.deleteLater()
        if self.canvas is not None:
            self._plot_layout.removeWidget(self.canvas)
            try: core.plt.close(self.canvas.figure)
            except Exception: pass
            self.canvas.deleteLater()
        self.canvas  = FigureCanvas(fig)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self._plot_layout.addWidget(self.toolbar)
        self._plot_layout.addWidget(self.canvas, 1)

    def _replot(self):
        selected = [self.listw.item(i).text()
                    for i in range(self.listw.count())
                    if self.listw.item(i).isSelected()]
        if not selected:
            self._replace_plot(core.placeholder_figure("Select at least one object."))
            return
        y_mode   = "airmass" if self.chk_airmass.isChecked() else "altitude"
        tz_mode  = "utc"     if self.chk_utc.isChecked()    else "local"
        fig = core.plot_altitudes(
            self.coords, self.names, self.min_alt, self.max_alt,
            y_mode=y_mode, only_names=selected, display_tz=tz_mode, site=self.site, planning_date=self.planning_date,
        )
        self._replace_plot(fig)

    def _on_selection_changed(self):
        if self._updating_selection:
            return
        self._enforce_selection_limit()
        self._replot()

    def _select_first_five(self):
        self._updating_selection = True
        blocker = QSignalBlocker(self.listw)
        try:
            for i in range(self.listw.count()):
                self.listw.item(i).setSelected(i < self.max_selected_objects)
        finally:
            del blocker
            self._updating_selection = False
        self._replot()

    def _unselect_all(self):
        self._updating_selection = True
        blocker = QSignalBlocker(self.listw)
        try:
            for i in range(self.listw.count()):
                self.listw.item(i).setSelected(False)
        finally:
            del blocker
            self._updating_selection = False
        self._replot()

    def _enforce_selection_limit(self):
        if self._updating_selection:
            return
        selected = [self.listw.item(i) for i in range(self.listw.count())
                    if self.listw.item(i).isSelected()]
        if len(selected) <= self.max_selected_objects:
            return
        self._updating_selection = True
        try:
            for it in selected[self.max_selected_objects:]:
                it.setSelected(False)
        finally:
            self._updating_selection = False
        QMessageBox.information(
            self, "Selection limit",
            f"You can display at most {self.max_selected_objects} objects at a time.")

class FinderInspectorDialog(QDialog):
    @staticmethod
    def _fmt_mag(value, band: str | None = None) -> str | None:
        if value is None:
            return None
        s = str(value).strip()
        if s.lower() in ("", "none", "nan", "masked", "--", "—"):
            return None
        band_s = str(band or "mag").strip() or "mag"
        try:
            fv = float(s)
            return f"{band_s}={fv:.2f}" if np.isfinite(fv) else None
        except Exception:
            return f"{band_s}={s}"

    @staticmethod
    def _fmt_vmag(v) -> str | None:
        return FinderInspectorDialog._fmt_mag(v, "V")

    @staticmethod
    def _fmt_sep(sep) -> str | None:
        if sep is None:
            return None
        try:
            fs = float(sep)
            if not np.isfinite(fs):
                return None
        except Exception:
            return None
        base = f"{fs:.1f}\""
        if fs >= 60.0:
            base += f" = {fs/60.0:.2f}′"
        return f"[{base}]"

    def _lw(self) -> float:
        return float(self.lw_spin.value())

    def _remove_artists(self, artists):
        for a in (artists or []):
            try: a.remove()
            except Exception: pass

    def _rebuild_numbering(self):
        n = 0
        for i in range(self.list_ident.count()):
            it   = self.list_ident.item(i)
            meta = it.data(Qt.UserRole) or {}
            if not meta.get("is_marker", False):
                continue
            n += 1
            nt  = meta.get("num_text")
            if nt is not None:
                try: nt.set_text(str(n))
                except Exception: pass
            txt2 = re.sub(r"^\s*\d+\.\s*", "", it.text())
            it.setText(f"{n}. {txt2}")
            it.setToolTip(it.text())
            it.setSizeHint(self._sizehint_for_text(it.text()))
        self._label_counter = n
        if self.canvas:
            self.canvas.draw_idle()

    def _draw_numbered_marker(self, ax, x, y, number: int):
        created = []
        p = ax.plot([x], [y], marker="o", markersize=max(4, int(self._lw() * 3)), linestyle="")[0]
        self._ann_artists.append(p)
        created.append(p)
        num_txt = ax.text(x, y, f"{number}", fontsize=10, fontweight="bold",
                          ha="left", va="bottom",
                          bbox=dict(boxstyle="round,pad=0.18", alpha=0.65))
        self._marker_labels.append(num_txt)
        created.append(num_txt)
        self._apply_annotation_opacity()
        return created, num_txt

    def _coord_from_click(self, ax, x: float, y: float) -> SkyCoord | None:
        wcs = getattr(ax, "_rho_wcs", None) or getattr(ax, "wcs", None)
        if wcs is None:
            return None
        try:
            c = wcs.pixel_to_world(float(x), float(y))
            if isinstance(c, SkyCoord) and np.isfinite(c.ra.deg) and np.isfinite(c.dec.deg):
                return c.icrs
        except Exception:
            pass
        return None

    def __init__(
        self,
        parent,
        initial_fig,
        which_fov:    int,
        raw_data:     np.ndarray | None = None,
        raw_wcs:      WCS | None        = None,
        raw_coord:    SkyCoord | None   = None,
        raw_survey:   str               = "",
        raw_fov_w:    int               = 90,
        raw_fov_h:    int | None        = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(f"Finder Inspector (FOV{which_fov})")
        fit_window_to_screen(self, 1250, 780, min_w=760, min_h=520)

        self.parent_window = parent
        self.which_fov     = which_fov

        self._raw_data   = raw_data
        self._raw_wcs    = raw_wcs
        self._raw_coord  = raw_coord
        self._raw_survey = raw_survey
        self._raw_fov_w  = int(raw_fov_w)
        self._raw_fov_h  = int(raw_fov_h if raw_fov_h is not None else raw_fov_w)

        self.mode         = None
        self._press_xy    = None
        self._rect_patch  = None
        self._circle_patch = None

        self._ann_artists  = []
        self._ann_texts    = []
        self._measure_markers = []
        self._measure_p1   = None
        self._measure_artist = None
        self._label_counter = 0
        self._pending_ident_item = None
        self._pending_ident_num  = None
        self._pending_ident_xy   = None
        self._marker_labels      = []
        self._free_line   = None
        self._free_xs     = []
        self._free_ys     = []
        self._id_workers  = set()
        self._target_x_artist = None

        self._roll_timer = QTimer(self)
        self._roll_timer.setSingleShot(True)
        self._roll_timer.setInterval(400)
        self._roll_timer.timeout.connect(self._apply_roll_from_cache)

        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(12)

        left    = QWidget()
        self.left_l = QVBoxLayout(left)
        self.left_l.setContentsMargins(0, 0, 0, 0)
        self.left_l.setSpacing(10)

        top  = QWidget()
        tl   = QGridLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setHorizontalSpacing(8)
        tl.setVerticalSpacing(6)

        self.fov_w_spin = QSpinBox()
        self.fov_w_spin.setRange(1, 180)
        self.fov_h_spin = QSpinBox()
        self.fov_h_spin.setRange(1, 180)
        if which_fov == 1:
            self.fov_w_spin.setValue(int(parent.in_fov1.value()))
            self.fov_h_spin.setValue(int(parent.in_fov1_h.value()))
        else:
            self.fov_w_spin.setValue(int(parent.in_fov2.value()))
            self.fov_h_spin.setValue(int(parent.in_fov2_h.value()))

        btn_apply_fov = QPushButton("Update FOV")
        style_toolbar_button(btn_apply_fov)
        btn_apply_fov.setIcon(std_icon(self, "SP_BrowserReload"))
        btn_apply_fov.clicked.connect(self._request_new_finder)

        self.lw_spin = QSpinBox()
        self.lw_spin.setRange(1, 12)
        self.lw_spin.setValue(2)

        self.roll_spin = QDoubleSpinBox()
        self.roll_spin.setRange(-360.0, 360.0)
        self.roll_spin.setDecimals(1)
        self.roll_spin.setSingleStep(1.0)
        self.roll_spin.setSuffix("°")
        self.roll_spin.setValue(float(parent.in_roll.value()) if hasattr(parent, "in_roll") else 0.0)
        self.roll_spin.valueChanged.connect(lambda _: self._roll_timer.start())

        self.btn_flip_h = QPushButton("Flip H")
        self.btn_flip_h.setCheckable(True)
        self.btn_flip_h.setChecked(
            bool(hasattr(parent, "in_flip_horizontal")
                 and parent.in_flip_horizontal.isChecked())
        )
        style_toolbar_button(self.btn_flip_h)
        self.btn_flip_h.toggled.connect(lambda _on: self._apply_roll_from_cache())

        self.btn_flip_v = QPushButton("Flip V")
        self.btn_flip_v.setCheckable(True)
        self.btn_flip_v.setChecked(
            bool(hasattr(parent, "in_flip_vertical")
                 and parent.in_flip_vertical.isChecked())
        )
        style_toolbar_button(self.btn_flip_v)
        self.btn_flip_v.toggled.connect(lambda _on: self._apply_roll_from_cache())

        self.btn_copy_plot = QPushButton("Copy Plot")
        style_toolbar_button(self.btn_copy_plot)
        self.btn_copy_plot.setIcon(std_icon(self, "SP_DialogSaveButton"))
        self.btn_copy_plot.clicked.connect(
            lambda: copy_figure_to_clipboard(self.canvas.figure, self,
                                             "Finder chart copied to clipboard."))

        tl.addWidget(QLabel("FOV W:"), 0, 0)
        tl.addWidget(self.fov_w_spin, 0, 1)
        tl.addWidget(QLabel("H:"), 0, 2)
        tl.addWidget(self.fov_h_spin, 0, 3)
        tl.addWidget(QLabel("arcmin"), 0, 4)
        tl.addWidget(btn_apply_fov, 0, 5)
        tl.addWidget(QLabel("Roll:"), 0, 6)
        tl.addWidget(self.roll_spin, 0, 7)
        tl.addWidget(self.btn_copy_plot, 0, 8)
        tl.addWidget(QLabel("Line thickness:"), 1, 0)
        tl.addWidget(self.lw_spin, 1, 1)
        tl.addWidget(self.btn_flip_h, 1, 2)
        tl.addWidget(self.btn_flip_v, 1, 3)
        tl.setColumnStretch(7, 1)
        self.left_l.addWidget(top)

        tools_box = QGroupBox("Tools")
        tools_l   = QGridLayout(tools_box)
        tools_l.setContentsMargins(10, 8, 10, 8)
        tools_l.setHorizontalSpacing(8)
        tools_l.setVerticalSpacing(6)

        def _mk(label, mode_name):
            b = QPushButton(label)
            b.setCheckable(True)
            b.toggled.connect(lambda on: self._set_mode(mode_name if on else None))
            return b

        self.btn_rect     = _mk("Draw Rectangle",    "rect")
        self.btn_circle   = _mk("Draw Circle",        "circle")
        self.btn_free     = _mk("Free Draw",          "free")
        self.btn_guide    = _mk("Mark Guide Star",    "guide")
        self.btn_measure  = _mk("Measure Separation", "measure")
        self.btn_identify = _mk("Identify Star",      "identify")

        # This is an overlay toggle, not a click/draw mode. The red X denotes
        # the requested sky coordinate (or chart center if none was provided).
        self.btn_target_x = QPushButton("Target X")
        self.btn_target_x.setCheckable(True)
        self.btn_target_x.setToolTip(
            "Toggle a small red X at the target's WCS coordinates. "
            "If no target coordinate was supplied, mark the chart center."
        )
        self.btn_target_x.toggled.connect(self._update_target_x)

        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setSingleStep(5)
        self.opacity_slider.setPageStep(10)
        self.opacity_slider.setValue(100)
        self.opacity_slider.setToolTip(
            "Opacity of the target X, shapes, freehand lines, measurements, "
            "and identified/guide-star annotations (0–100%)."
        )
        self.opacity_value = QLabel("100%")
        self.opacity_slider.valueChanged.connect(self._on_annotation_opacity_changed)

        self.btn_clear_ann = QPushButton("Clear Annotations")
        self.btn_clear_ann.setIcon(std_icon(self, "SP_TrashIcon"))
        self.btn_clear_ann.clicked.connect(
            lambda: self._clear_annotations(reset_target=True)
        )

        tool_buttons = (
            self.btn_rect, self.btn_circle, self.btn_free,
            self.btn_guide, self.btn_measure, self.btn_identify,
        )
        for i, w in enumerate(tool_buttons):
            tools_l.addWidget(w, i // 3, i % 3)
        tools_l.addWidget(self.btn_target_x, 2, 0)
        tools_l.addWidget(self.btn_clear_ann, 2, 1, 1, 2)
        tools_l.addWidget(QLabel("Annotation opacity:"), 3, 0)
        tools_l.addWidget(self.opacity_slider, 3, 1)
        tools_l.addWidget(self.opacity_value, 3, 2)
        tools_l.setColumnStretch(1, 1)
        self.left_l.addWidget(tools_box)

        plotw = QWidget()
        self.plot_layout = QVBoxLayout(plotw)
        self.plot_layout.setContentsMargins(0, 0, 0, 0)
        self.plot_layout.setSpacing(6)

        self.canvas   = None
        self.toolbar  = None
        self._cid_press = self._cid_move = self._cid_rel = self._cid_leave = None

        self.coord_readout = QLabel("Move the cursor over the finder chart to read RA and Dec")
        self.coord_readout.setAlignment(Qt.AlignCenter)
        self.coord_readout.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.coord_readout.setMinimumHeight(30)
        coord_font = QFont("Consolas", 10)
        self.coord_readout.setFont(coord_font)
        self.coord_readout.setStyleSheet(
            "QLabel { background:#11151b; color:#dbeafe; border:1px solid #354052; "
            "border-radius:5px; padding:5px 10px; }"
        )

        self._replace_plot(initial_fig)
        self.left_l.addWidget(plotw, 1)

        right   = QGroupBox("Identified / Labeled Objects")
        right_l = QVBoxLayout(right)
        right_l.setContentsMargins(10, 10, 10, 10)
        right_l.setSpacing(8)

        self.list_ident = QListWidget()
        self.list_ident.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list_ident.setWordWrap(True)
        self.list_ident.setUniformItemSizes(False)
        try:
            self.list_ident.setTextElideMode(Qt.ElideNone)
            f = self.list_ident.font()
            f.setFamily("Consolas")
            self.list_ident.setFont(f)
        except Exception:
            pass
        right_l.addWidget(self.list_ident, 1)

        btns    = QWidget()
        btns_l  = QHBoxLayout(btns)
        btns_l.setContentsMargins(0, 0, 0, 0)
        btns_l.setSpacing(10)

        btn_rm  = QPushButton("Remove Selected")
        btn_rm.setIcon(std_icon(self, "SP_TrashIcon"))
        btn_rm.clicked.connect(self._remove_selected_labels)

        btn_clr = QPushButton("Clear List")
        btn_clr.setIcon(std_icon(self, "SP_DialogResetButton"))
        btn_clr.clicked.connect(self._clear_list)

        btns_l.addWidget(btn_rm); btns_l.addWidget(btn_clr)
        right_l.addWidget(btns)

        right.setMinimumWidth(250)
        right.setMaximumWidth(360)
        root.addWidget(left,  1)
        root.addWidget(right, 0)
        root.setStretch(0, 5)
        root.setStretch(1, 1)

        configure_interactive_widgets(self)
        self._update_title_wcs_hint()

    def _on_annotation_opacity_changed(self, value: int) -> None:
        self.opacity_value.setText(f"{int(value)}%")
        self._apply_annotation_opacity()

    def _apply_annotation_opacity(self) -> None:
        """Update all user-created marks, including measurement and label boxes.

        Store the original label-box transparency so a second slider movement
        doesn't compound the previous alpha value.
        """
        opacity = self.opacity_slider.value() / 100.0
        artists = (
            list(self._ann_artists)
            + list(self._ann_texts)
            + list(self._marker_labels)
            + list(self._measure_markers)
        )
        if self._measure_artist is not None:
            if isinstance(self._measure_artist, (list, tuple)):
                artists.extend(self._measure_artist)
            else:
                artists.append(self._measure_artist)
        artists.extend(
            (self._rect_patch, self._circle_patch, self._free_line,
             self._target_x_artist)
        )

        seen = set()
        for artist in artists:
            if artist is None or id(artist) in seen:
                continue
            seen.add(id(artist))
            try:
                artist.set_alpha(opacity)
            except Exception:
                continue
            try:
                bbox = artist.get_bbox_patch()
                if bbox is not None:
                    if not hasattr(bbox, "_rho_base_alpha"):
                        original = bbox.get_alpha()
                        bbox._rho_base_alpha = 1.0 if original is None else original
                    bbox.set_alpha(bbox._rho_base_alpha * opacity)
            except (AttributeError, TypeError):
                pass

        if self.canvas is not None:
            self.canvas.draw_idle()

    def _update_target_x(self, _checked=None) -> None:
        """Keep one red X fixed to the target's displayed WCS coordinates."""
        if self._target_x_artist is not None:
            self._remove_artists([self._target_x_artist])
            self._target_x_artist = None

        ax = self._ax()
        if (ax is None or not self.btn_target_x.isChecked()):
            if self.canvas is not None:
                self.canvas.draw_idle()
            return

        wcs = getattr(ax, "_rho_wcs", None)
        shape = getattr(ax, "_rho_data_shape", None)
        xy = core.finder_target_pixel(wcs, self._raw_coord, shape)
        if xy is not None:
            self._target_x_artist = ax.plot(
                [xy[0]], [xy[1]], marker="x", linestyle="None",
                color="#ff4545", markersize=10, markeredgewidth=2.0,
                zorder=30,
            )[0]
            self._apply_annotation_opacity()
        elif self.canvas is not None:
            self.canvas.draw_idle()

    def _sizehint_for_text(self, txt: str) -> QSize:
        doc = QTextDocument()
        doc.setDefaultFont(self.list_ident.font())
        doc.setPlainText(str(txt))
        vw = max(180, self.list_ident.viewport().width() - 18)
        doc.setTextWidth(vw)
        return QSize(vw, max(22, int(doc.size().height()) + 10))

    def _add_list_item(self, txt: str, meta: dict | None = None) -> QListWidgetItem:
        it = QListWidgetItem(str(txt))
        it.setData(Qt.UserRole, meta or {})
        it.setToolTip(str(txt))
        it.setSizeHint(self._sizehint_for_text(txt))
        self.list_ident.addItem(it)
        return it

    def _replace_plot(self, fig):
        if self.toolbar is not None:
            self.plot_layout.removeWidget(self.toolbar)
            self.toolbar.deleteLater()
        if self.canvas is not None:
            self.plot_layout.removeWidget(self.canvas)
            for cid in (self._cid_press, self._cid_move, self._cid_rel, self._cid_leave):
                if cid is not None:
                    try: self.canvas.mpl_disconnect(cid)
                    except Exception: pass
            try: core.plt.close(self.canvas.figure)
            except Exception: pass
            self.canvas.deleteLater()

        try: self.plot_layout.removeWidget(self.coord_readout)
        except Exception: pass

        self.canvas  = FigureCanvas(fig)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.plot_layout.addWidget(self.toolbar)
        self.plot_layout.addWidget(self.coord_readout)
        self.plot_layout.addWidget(self.canvas, 1)
        self.coord_readout.setText("Move the cursor over the finder chart to read RA and Dec")
        self.coord_readout.setToolTip("")

        self._cid_press = self.canvas.mpl_connect("button_press_event",    self._on_press)
        self._cid_move  = self.canvas.mpl_connect("motion_notify_event",   self._on_move)
        self._cid_rel   = self.canvas.mpl_connect("button_release_event",  self._on_release)
        self._cid_leave = self.canvas.mpl_connect("figure_leave_event",    self._on_figure_leave)
        # Recompute the overlay after reprojecting, rolling, or flipping.
        self._target_x_artist = None
        self._update_target_x()

    def set_figure(self, fig, raw_data=None, raw_wcs=None, raw_coord=None,
                   raw_survey="", raw_fov_w=90, raw_fov_h=None):
        self._clear_annotations(reset_target=False)
        if raw_data is None:
            self._raw_data = self._raw_wcs = self._raw_coord = None
        else:
            self._raw_data   = raw_data
            self._raw_wcs    = raw_wcs
            self._raw_coord  = raw_coord
            self._raw_survey = raw_survey
            self._raw_fov_w  = int(raw_fov_w)
            self._raw_fov_h  = int(raw_fov_h if raw_fov_h is not None else raw_fov_w)
            self.fov_w_spin.setValue(self._raw_fov_w)
            self.fov_h_spin.setValue(self._raw_fov_h)
        self._replace_plot(fig)
        self._label_counter = 0
        self._update_title_wcs_hint()

    def _ax(self):
        if not self.canvas or not self.canvas.figure:
            return None
        axes = list(self.canvas.figure.axes)
        if not axes:
            return None
        for a in axes:
            w = getattr(a, "_rho_wcs", None) or getattr(a, "wcs", None)
            if w is None:
                continue
            try:
                if w.has_celestial:
                    return a
            except Exception:
                continue
        try:
            return max(axes, key=lambda a: a.get_position().width * a.get_position().height)
        except Exception:
            return axes[0]

    def _update_title_wcs_hint(self):
        ax   = self._ax()
        wcs  = getattr(ax, "_rho_wcs", None) if ax is not None else None
        roll = float(getattr(ax, "_rho_display_roll", 0.0)) if ax is not None else 0.0

        base = f"Finder Inspector (FOV{self.which_fov})"
        if wcs is not None:
            hint = f"  [WCS OK, roll={roll:.1f}°]" if abs(roll) > 1e-9 else "  [WCS OK]"
        else:
            hint = "  [No WCS — star ID disabled]"
        self.setWindowTitle(base + hint)

    def _set_mode(self, mode: str | None):
        self.mode      = mode
        self._press_xy = None
        self._rect_patch = self._circle_patch = None
        if mode != "measure":
            self._measure_p1 = None
        self._free_line = None
        self._free_xs   = []
        self._free_ys   = []

        mapping = {
            "rect":     self.btn_rect,
            "circle":   self.btn_circle,
            "free":     self.btn_free,
            "guide":    self.btn_guide,
            "measure":  self.btn_measure,
            "identify": self.btn_identify,
        }
        for m, btn in mapping.items():
            should = (mode == m)
            if btn.isChecked() != should:
                btn.blockSignals(True)
                btn.setChecked(should)
                btn.blockSignals(False)

    def _set_coord_readout_default(self):
        if hasattr(self, "coord_readout"):
            self.coord_readout.setText(
                "Move the cursor over the finder chart to read RA and Dec"
            )
            self.coord_readout.setToolTip("")

    def _update_coord_readout(self, event):
        if not hasattr(self, "coord_readout"):
            return
        ax = getattr(event, "inaxes", None)
        if (ax is None or self.canvas is None or
                ax.figure is not self.canvas.figure or
                event.xdata is None or event.ydata is None):
            self._set_coord_readout_default()
            return

        x, y = float(event.xdata), float(event.ydata)
        wcs = getattr(ax, "_rho_wcs", None) or getattr(ax, "wcs", None)
        text = core.format_finder_cursor(wcs, x, y, include_pixel=True)
        self.coord_readout.setText(text or f"Pixel x={x:.2f}, y={y:.2f}")

        c = self._coord_from_click(ax, x, y)
        if c is not None:
            self.coord_readout.setToolTip(
                f"ICRS decimal degrees:  RA={c.ra.deg:.8f}°,  Dec={c.dec.deg:+.8f}°"
            )
        else:
            self.coord_readout.setToolTip("")

    def _on_figure_leave(self, _event):
        self._set_coord_readout_default()

    def _on_press(self, event):
        ax = event.inaxes
        if ax is None or self.canvas is None or ax.figure is not self.canvas.figure:
            return
        if event.xdata is None or event.ydata is None:
            return
        x, y = float(event.xdata), float(event.ydata)

        if self.mode == "rect":
            self._press_xy   = (x, y)
            self._rect_patch = Rectangle((x, y), 0, 0, fill=False, linewidth=self._lw())
            ax.add_patch(self._rect_patch)
            self.canvas.draw_idle()

        elif self.mode == "circle":
            from matplotlib.patches import Circle
            self._press_xy     = (x, y)
            self._circle_patch = Circle((x, y), radius=0.0, fill=False, linewidth=self._lw())
            ax.add_patch(self._circle_patch)
            self.canvas.draw_idle()

        elif self.mode == "free":
            self._free_xs   = [x]; self._free_ys = [y]
            self._free_line = ax.plot(self._free_xs, self._free_ys, "-", linewidth=self._lw())[0]
            self.canvas.draw_idle()

        elif self.mode == "guide":
            self._place_marker(ax, x, y, label="Guide")
            self._set_mode(None)

        elif self.mode == "measure":
            if self._measure_p1 is None:
                self._clear_measure_artist()
                self._clear_measure_points()
                self._measure_p1 = (x, y)
                p = ax.plot([x], [y], marker="o",
                            markersize=max(4, int(self._lw() * 3)), linestyle="")[0]
                t = ax.text(x, y, " P1", fontsize=10)
                self._measure_markers.extend([p, t])
                self.canvas.draw_idle()
            else:
                p = ax.plot([x], [y], marker="o",
                            markersize=max(4, int(self._lw() * 3)), linestyle="")[0]
                t = ax.text(x, y, " P2", fontsize=10)
                self._measure_markers.extend([p, t])
                self._draw_measurement(ax, self._measure_p1, (x, y))
                self._measure_p1 = None
                self.canvas.draw_idle()

        elif self.mode == "identify":
            self._identify_at_click(ax, x, y)
        # Newly drawn marks inherit the current slider value immediately.
        self._apply_annotation_opacity()

    def _on_move(self, event):
        self._update_coord_readout(event)
        ax = event.inaxes
        if ax is None or self.canvas is None or ax.figure is not self.canvas.figure:
            return
        if event.xdata is None or event.ydata is None:
            return
        x, y = float(event.xdata), float(event.ydata)

        if self.mode == "rect" and self._press_xy and self._rect_patch:
            x0, y0 = self._press_xy
            self._rect_patch.set_width(x - x0)
            self._rect_patch.set_height(y - y0)
            self.canvas.draw_idle()

        elif self.mode == "circle" and self._press_xy and self._circle_patch:
            x0, y0 = self._press_xy
            self._circle_patch.set_radius(float(np.hypot(x - x0, y - y0)))
            self.canvas.draw_idle()

        elif self.mode == "free" and self._free_line is not None:
            self._free_xs.append(x); self._free_ys.append(y)
            self._free_line.set_data(self._free_xs, self._free_ys)
            self.canvas.draw_idle()

    def _on_release(self, event):
        if self.mode == "rect" and self._rect_patch is not None:
            self._ann_artists.append(self._rect_patch)
            self._rect_patch = None; self._press_xy = None
            self._set_mode(None)

        elif self.mode == "circle" and self._circle_patch is not None:
            self._ann_artists.append(self._circle_patch)
            self._circle_patch = None; self._press_xy = None
            self._set_mode(None)

        elif self.mode == "free" and self._free_line is not None:
            self._ann_artists.append(self._free_line)
            self._free_line = None; self._free_xs = []; self._free_ys = []
            self._set_mode(None)

    def _place_marker(self, ax, x, y, label=None, add_to_list=True, meta=None):
        if ax is None:
            return

        created_artists = []

        marker_num = None
        if add_to_list:
            self._label_counter += 1
            marker_num = self._label_counter

        p = ax.plot([x], [y], marker="o",
                    markersize=max(4, int(self._lw() * 3)), linestyle="")[0]
        self._ann_artists.append(p)
        created_artists.append(p)

        label_artist = None
        if label:
            label_artist = ax.text(x, y, f" {label}", fontsize=10)
            self._ann_texts.append(label_artist)
            created_artists.append(label_artist)

        num_artist = None
        if marker_num is not None:
            num_artist = ax.text(x, y, f"{marker_num}", fontsize=10,
                                 fontweight="bold", ha="left", va="bottom",
                                 bbox=dict(boxstyle="round,pad=0.18", alpha=0.65))
            self._marker_labels.append(num_artist)
            created_artists.append(num_artist)

        self._apply_annotation_opacity()

        if add_to_list:
            base_txt  = str(label) if label else "Marker"
            list_txt  = f"{marker_num}. {base_txt}" if marker_num is not None else base_txt
            it        = self._add_list_item(list_txt, meta={})
            it_meta   = {
                "is_marker": True,
                "artists":   created_artists,
                "num_text":  num_artist,
                "raw_meta":  meta or {},
            }
            it.setData(Qt.UserRole, it_meta)
            it.setToolTip(list_txt)
            it.setSizeHint(self._sizehint_for_text(list_txt))

    def _clear_measure_points(self):
        for a in list(self._measure_markers):
            try: a.remove()
            except Exception: pass
        self._measure_markers.clear()

    def _clear_measure_artist(self):
        if self._measure_artist is None:
            return
        artists = self._measure_artist if isinstance(self._measure_artist, tuple) \
                  else (self._measure_artist,)
        for a in artists:
            try: a.remove()
            except Exception: pass
        self._measure_artist = None

    def _draw_measurement(self, ax, p1, p2):
        if ax is None:
            return
        self._clear_measure_artist()
        x1, y1 = p1
        x2, y2 = p2
        dpix   = float(np.hypot(x2 - x1, y2 - y1))

        sky_txt = ""
        c1 = self._coord_from_click(ax, x1, y1)
        c2 = self._coord_from_click(ax, x2, y2)
        if c1 is not None and c2 is not None:
            try:
                sep    = c1.separation(c2)
                sep_as = sep.to(u.arcsec).value
                sep_am = sep.to(u.arcmin).value
                pa     = c1.position_angle(c2).to(u.deg).value
                sky_txt = f"{sep_as:.1f}\" ({sep_am:.2f}′), PA={pa:.1f}°"
            except Exception:
                pass

        line = ax.plot([x1, x2], [y1, y2], "-", linewidth=self._lw())[0]
        txt  = ax.text((x1 + x2) / 2.0, (y1 + y2) / 2.0,
                       f"{dpix:.1f}px\n{sky_txt}", fontsize=10,
                       ha="left", va="bottom",
                       bbox=dict(boxstyle="round,pad=0.25", alpha=0.6))
        self._measure_artist = (line, txt)
        self._apply_annotation_opacity()

    def _clear_annotations(self, reset_target: bool = True):
        if reset_target:
            self.btn_target_x.setChecked(False)
            self._update_target_x()
        ax = self._ax()
        if ax is None:
            return
        self._clear_measure_artist()
        self._clear_measure_points()
        for a in list(self._ann_artists):
            try: a.remove()
            except Exception: pass
        for t in list(self._ann_texts) + list(self._marker_labels):
            try: t.remove()
            except Exception: pass
        self._ann_artists.clear()
        self._ann_texts.clear()
        self._marker_labels.clear()
        self._label_counter  = 0
        self._measure_p1     = None
        self._pending_ident_item = None
        self._pending_ident_num  = None
        self._pending_ident_xy   = None
        if self.canvas:
            self.canvas.draw_idle()

    def _remove_selected_labels(self):
        for it in list(self.list_ident.selectedItems()):
            meta = it.data(Qt.UserRole) or {}
            if meta.get("is_marker", False):
                self._remove_artists(meta.get("artists", []))
            self.list_ident.takeItem(self.list_ident.row(it))
        self._rebuild_numbering()

    def _clear_list(self):
        for i in range(self.list_ident.count()):
            it   = self.list_ident.item(i)
            meta = it.data(Qt.UserRole) or {}
            if meta.get("is_marker", False):
                self._remove_artists(meta.get("artists", []))
        self.list_ident.clear()
        self._label_counter = 0
        self._marker_labels.clear()
        self._ann_artists.clear()
        self._ann_texts.clear()
        if self.canvas:
            self.canvas.draw_idle()

    def _identify_at_click(self, ax, x, y):
        if self._id_workers:
            self.parent_window.statusBar().showMessage("Wait for the current catalogue lookup to finish.")
            return
        coord = self._coord_from_click(ax, x, y)
        if coord is None:
            QMessageBox.information(
                self, "Identify",
                "Could not convert click to sky coordinates.\n"
                "Is there a valid WCS attached to this chart?",
            )
            return

        self._label_counter += 1
        num = self._label_counter
        pending_text = f"{num}. Finding the brightest nearby catalogue source…"
        item = QListWidgetItem(pending_text)
        item.setToolTip(pending_text)
        item.setSizeHint(self._sizehint_for_text(pending_text))
        item.setData(
            Qt.UserRole,
            {"is_marker": True, "artists": [], "num_text": None, "raw_meta": {}},
        )
        self.list_ident.addItem(item)

        ax0, click_x, click_y = ax, float(x), float(y)

        try:
            self.parent_window.statusBar().showMessage(
                "Searching Gaia, Tycho-2, and SIMBAD for the brightest nearby source…"
            )
        except Exception:
            pass

        worker = StarIdWorker(coord, radius_arcsec=30.0)
        self._id_workers.add(worker)

        def _cleanup():
            self._id_workers.discard(worker)
            worker.deleteLater()

        def _item_still_exists() -> bool:
            try:
                return not getattr(self, "_closing_after_work", False) and self._ax() is ax0 and self.list_ident.row(item) >= 0
            except Exception:
                return False

        def _best_marker_xy(meta_payload: dict) -> tuple[float, float]:
            best_coord = meta_payload.get("coord") if isinstance(meta_payload, dict) else None
            wcs = getattr(ax0, "_rho_wcs", None) or getattr(ax0, "wcs", None)
            if best_coord is not None and wcs is not None:
                try:
                    mx, my = wcs.world_to_pixel(best_coord)
                    mx, my = float(mx), float(my)
                    if np.isfinite(mx) and np.isfinite(my):
                        return mx, my
                except Exception:
                    pass
            return click_x, click_y

        def _finish(text_block: str, meta_payload: dict):
            if not _item_still_exists():
                return
            mx, my = _best_marker_xy(meta_payload)
            artists, num_artist = self._draw_numbered_marker(ax0, mx, my, num)
            meta = item.data(Qt.UserRole) or {}
            meta.update({
                "artists": artists,
                "num_text": num_artist,
                "raw_meta": meta_payload,
            })
            item.setData(Qt.UserRole, meta)
            full_text = f"{num}. {text_block}"
            item.setText(full_text)
            item.setToolTip(full_text)
            item.setSizeHint(self._sizehint_for_text(full_text))
            if self.canvas:
                self.canvas.draw_idle()

        def _on_result(res):
            try:
                if not res.get("ok", False):
                    ra_s = coord.ra.to_string(
                        unit=u.hour, sep=":", precision=3, pad=True,
                    )
                    dec_s = coord.dec.to_string(
                        unit=u.deg, sep=":", precision=2,
                        alwayssign=True, pad=True,
                    )
                    _finish(
                        f"Unknown — {res.get('msg', 'no catalogue match within 30″')}\n"
                        f"RA {ra_s}    Dec {dec_s}",
                        {"ok": False, "coord": coord},
                    )
                    try:
                        self.parent_window.statusBar().showMessage("Identify: no match.")
                    except Exception:
                        pass
                    return

                main_id = str(res.get("main_id", "Unknown")).strip() or "Unknown"
                mag_txt = self._fmt_mag(
                    res.get("mag", res.get("vmag")),
                    res.get("mag_band", "V"),
                )
                sep_txt = self._fmt_sep(res.get("sep_arcsec"))
                catalog = str(res.get("catalog", "")).strip()
                cbest = res.get("coord")

                extras = [value for value in (mag_txt, sep_txt) if value]
                line1 = main_id
                if extras:
                    line1 += "    " + "    ".join(extras)
                if catalog and catalog.lower() not in main_id.lower():
                    line1 += f"    ({catalog})"

                lines = [line1]
                if res.get("partial"):
                    lines.append("Some catalogues unavailable; identification is best-effort.")
                if cbest is not None:
                    ra_s = cbest.ra.to_string(
                        unit=u.hour, sep=":", precision=3, pad=True,
                    )
                    dec_s = cbest.dec.to_string(
                        unit=u.deg, sep=":", precision=2,
                        alwayssign=True, pad=True,
                    )
                    lines.append(f"RA {ra_s}    Dec {dec_s}")

                n_candidates = int(res.get("candidate_count", 1) or 1)
                selection_radius = res.get("selection_radius_arcsec")
                if n_candidates > 1:
                    try:
                        radius_text = f" within {float(selection_radius):.0f}″"
                    except Exception:
                        radius_text = ""
                    lines.append(
                        f"Brightest match{radius_text}; "
                        f"{n_candidates} distinct nearby catalogue sources considered"
                    )

                _finish("\n".join(lines), res)
                try:
                    self.parent_window.statusBar().showMessage(
                        f"Identify complete: {main_id}"
                    )
                except Exception:
                    pass
            except Exception as exc:
                _on_failed(str(exc))

        def _on_failed(message: str):
            try:
                ra_s = coord.ra.to_string(unit=u.hour, sep=":", precision=3, pad=True)
                dec_s = coord.dec.to_string(
                    unit=u.deg, sep=":", precision=2, alwayssign=True, pad=True,
                )
                _finish(
                    f"Catalogue query failed\nRA {ra_s}    Dec {dec_s}",
                    {"ok": False, "coord": coord, "error": str(message)},
                )
            except Exception:
                _finish(
                    "Catalogue query failed",
                    {"ok": False, "coord": coord, "error": str(message)},
                )
            QMessageBox.warning(self, "Query failed", str(message))
            try:
                self.parent_window.statusBar().showMessage("Identify query failed.")
            except Exception:
                pass

        worker.completed.connect(_on_result)
        worker.finished.connect(_cleanup)
        worker.failed.connect(_on_failed)
        worker.start()

    def _apply_roll_from_cache(self):
        if self._raw_data is None or self._raw_wcs is None or self._raw_coord is None:
            self._request_new_finder()
            return

        new_roll = float(self.roll_spin.value())
        row      = getattr(self.parent_window, "_selected_row", None)
        name     = row.name if row else ""

        try:
            fig = core.render_finder_figure_from_data(
                self._raw_coord, name,
                self._raw_data, self._raw_wcs,
                self._raw_fov_w, self._raw_survey,
                roll_deg=new_roll,
                fov_h_arcmin=self._raw_fov_h,
                flip_horizontal=self.btn_flip_h.isChecked(),
                flip_vertical=self.btn_flip_v.isChecked(),
            )
            self._clear_annotations(reset_target=False)
            self._replace_plot(fig)
            self._update_title_wcs_hint()
            try: self.parent_window.in_roll.blockSignals(True)
            except Exception: pass
            try: self.parent_window.in_roll.setValue(new_roll)
            except Exception: pass
            try: self.parent_window.in_roll.blockSignals(False)
            except Exception: pass
            try:
                self.parent_window.in_flip_horizontal.blockSignals(True)
                self.parent_window.in_flip_vertical.blockSignals(True)
                self.parent_window.in_flip_horizontal.setChecked(self.btn_flip_h.isChecked())
                self.parent_window.in_flip_vertical.setChecked(self.btn_flip_v.isChecked())
            except Exception:
                pass
            finally:
                try: self.parent_window.in_flip_horizontal.blockSignals(False)
                except Exception: pass
                try: self.parent_window.in_flip_vertical.blockSignals(False)
                except Exception: pass
            try:
                self.parent_window._apply_roll_from_cache()
            except Exception:
                pass
        except Exception as e:
            QMessageBox.warning(self, "Roll update failed", str(e))

    def _request_new_finder(self):
        if self.parent_window._selected_row is None:
            QMessageBox.information(self, "No target", "Select a target first.")
            return
        new_fov_w = int(self.fov_w_spin.value())
        new_fov_h = int(self.fov_h_spin.value())
        new_roll = float(self.roll_spin.value())

        try:
            roll_blocker = QSignalBlocker(self.parent_window.in_roll)
            self.parent_window.in_roll.setValue(new_roll)
            del roll_blocker
        except Exception:
            pass

        try:
            if self.which_fov == 1:
                bw = QSignalBlocker(self.parent_window.in_fov1)
                bh = QSignalBlocker(self.parent_window.in_fov1_h)
                self.parent_window.in_fov1.setValue(new_fov_w)
                self.parent_window.in_fov1_h.setValue(new_fov_h)
            else:
                bw = QSignalBlocker(self.parent_window.in_fov2)
                bh = QSignalBlocker(self.parent_window.in_fov2_h)
                self.parent_window.in_fov2.setValue(new_fov_w)
                self.parent_window.in_fov2_h.setValue(new_fov_h)
            del bw, bh
            self.parent_window._finder_fov_debounce.stop()
        except Exception:
            pass

        self.parent_window._open_finder_dialog_request = self
        self.parent_window.refresh_finders_for_selected()

    def closeEvent(self, event):
        self._roll_timer.stop()
        try:
            if self.parent_window._open_finder_dialog_request is self:
                self.parent_window._open_finder_dialog_request = None
        except Exception:
            pass
        if defer_close(self, event, list(self._id_workers)):
            return
        event.accept()
