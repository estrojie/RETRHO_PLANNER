"""RETRHO Planner launcher and packaged smoke test."""
# main.py
import sys
import os



from PySide6.QtCore    import (
    Qt, QTimer
)
from PySide6.QtGui     import (
    QPalette,
)
from PySide6.QtWidgets import (
    QApplication, QTabWidget, QLineEdit, QComboBox, QSizePolicy, QAbstractSpinBox,
)


import planner_core as core
import iers_support

from planner_ui.common import apply_app_style
from planner_ui.window import MainWindow
from planner_ui.exposure import ExposureCalculatorDialog
from ephemeris_dialog import EphemerisDialog

if __name__ == "__main__":
    app = QApplication(sys.argv)
    apply_app_style(app)

    if os.environ.get("RHO_PLANNER_SELF_TEST") == "1":
        core.package_self_test()
        w = MainWindow()
        # Construction validates the cross-platform widget tree and the ETC
        # controls without entering the event loop or making network requests.
        if (
            not hasattr(w, "btn_plan")
            or not hasattr(w, "btn_ephemeris")
            or not hasattr(w, "open_ephemeris_generator")
            or not hasattr(w, "btn_update_finders")
            or not hasattr(w, "action_auto_updates")
        ):
            raise RuntimeError("Main-window UI self-test failed.")

        window_color = app.palette().color(QPalette.Window)
        if window_color.name().lower() != "#181a1f":
            raise RuntimeError(
                "Dark application fallback palette was not applied: "
                f"{window_color.name()}"
            )

        w.show()
        app.processEvents()

        etc = ExposureCalculatorDialog(w)
        etc.show()
        app.processEvents()

        if not etc.etc_target_selector.isEnabled():
            raise RuntimeError("Manual ETC target selector unexpectedly disabled.")
        if "Manual" not in etc.etc_target_selector.itemText(0):
            raise RuntimeError("Manual ETC target mode is missing.")
        if etc.etc_snr.buttonSymbols() != QAbstractSpinBox.UpDownArrows:
            raise RuntimeError("Spin-box arrow controls are not enabled.")
        if not (etc.windowFlags() & Qt.WindowMaximizeButtonHint):
            raise RuntimeError("Exposure calculator maximize control is missing.")

        def _check_visible_control_geometry(root):
            # Hidden tab-page widgets often retain Qt's tiny default geometry
            # until their page is shown. Only judge controls that are actually
            # laid out and visible to the window.
            for spin in root.findChildren(QAbstractSpinBox):
                if not spin.isVisibleTo(root):
                    continue
                if spin.height() < 28 or spin.width() < 40:
                    raise RuntimeError(
                        "Collapsed visible spin-box geometry detected: "
                        f"{spin.metaObject().className()} "
                        f"{spin.size().width()}x{spin.size().height()}"
                    )
            for edit in root.findChildren(QLineEdit):
                # Offscreen Qt on macOS can report temporary/nonsensical pixel
                # widths even for correctly expanding fields. Validate the
                # policy/minimums we control instead of treating the offscreen
                # raster geometry as a real Retina-window measurement.
                parent = edit.parentWidget()
                if isinstance(parent, (QAbstractSpinBox, QComboBox)):
                    continue
                if edit.minimumHeight() < 28:
                    raise RuntimeError(
                        "Standalone text-entry minimum height is too small: "
                        f"{edit.minimumHeight()}"
                    )
                if edit.minimumWidth() < 96:
                    raise RuntimeError(
                        "Standalone text-entry minimum width is too small: "
                        f"{edit.minimumWidth()}"
                    )
                if edit.sizePolicy().horizontalPolicy() != QSizePolicy.Expanding:
                    raise RuntimeError(
                        "Standalone text-entry field is not horizontally expanding."
                    )

        _check_visible_control_geometry(w)
        _check_visible_control_geometry(etc)

        # Exercise the Advanced page too so its controls receive a real layout
        # before checking geometry. Nested advanced tabs are visited as well.
        etc.etc_tabs.setCurrentIndex(1)
        app.processEvents()
        for tabs in etc.findChildren(QTabWidget):
            if tabs is etc.etc_tabs:
                continue
            original = tabs.currentIndex()
            for index in range(tabs.count()):
                tabs.setCurrentIndex(index)
                app.processEvents()
                _check_visible_control_geometry(etc)
            tabs.setCurrentIndex(original)
        _check_visible_control_geometry(etc)

        etc.close()

        eph = EphemerisDialog(
            w,
            site=core.get_site_config(),
            planning_date=core.get_planning_date(),
            min_alt_deg=float(w.in_min_alt.value()),
            max_alt_deg=float(w.in_max_alt.value()),
            finder_fov_w_arcmin=int(w.in_fov2.value()),
            finder_fov_h_arcmin=int(w.in_fov2_h.value()),
            finder_mode=w.in_survey.currentText(),
            finder_roll_deg=float(w.in_roll.value()),
            finder_flip_horizontal=w.in_flip_horizontal.isChecked(),
            finder_flip_vertical=w.in_flip_vertical.isChecked(),
        )
        eph.show()
        app.processEvents()
        if (
            not hasattr(eph, "copy_table_btn")
            or not hasattr(eph, "copy_altitude_btn")
            or not hasattr(eph, "generate_finder_btn")
            or not hasattr(eph, "copy_finder_btn")
            or not hasattr(eph, "canvas")
            or not hasattr(eph, "finder_canvas")
        ):
            raise RuntimeError("Ephemeris-dialog UI self-test failed.")
        if (
            eph.copy_table_btn.isEnabled()
            or eph.copy_altitude_btn.isEnabled()
            or eph.generate_finder_btn.isEnabled()
            or eph.copy_finder_btn.isEnabled()
        ):
            raise RuntimeError(
                "Ephemeris result actions should be disabled before a query."
            )
        if not (eph.windowFlags() & Qt.WindowMaximizeButtonHint):
            raise RuntimeError("Ephemeris maximize control is missing.")
        eph.close()

        if w._sky_workers or w._update_workers:
            raise RuntimeError(
                "Packaged UI self-test unexpectedly started a background "
                "network worker."
            )

        w.close()
        app.processEvents()
        sys.exit(0)

    w = MainWindow()
    w.show()

    # Runs after the window appears. Never block plotting or sky calculations
    # on IERS network access, and do not start networking in packaged self-tests.
    iers_support.start_background_refresh()
    w._iers_status_timer = QTimer(w)
    w._iers_status_timer.timeout.connect(
        lambda: w.lbl_iers_status.setText(iers_support.status_message())
    )
    w._iers_status_timer.start(2000)
    sys.exit(app.exec())
