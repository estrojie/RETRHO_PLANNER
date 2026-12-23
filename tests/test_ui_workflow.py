"""Offline Qt workflow checks at the same API/worker boundary as the desktop."""
import os
import time
import threading
import ephemeris
from unittest import TestCase
from unittest.mock import patch
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
import pandas as pd
import numpy as np
from PySide6.QtTest import QTest
from planner_ui.window import MainWindow
from planner_ui.workers import PlanRow
from planner_ui.common import apply_app_style
import planner_core as core


class UIWorkflowTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_app_style(cls.app)

    def setUp(self):
        self.env = patch.dict(os.environ, {"RHO_PLANNER_SELF_TEST": "1"})
        self.env.start()
        self.finder_mock = patch.object(core, "fetch_finder_raw", return_value=(None, None, ""))
        self.finder_mock.start()
        self.window = MainWindow()
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        self.window.close()
        self.app.processEvents()
        self.wait_for(lambda: not self.window._finder_workers and self.window._ephemeris_dialog._finder_worker is None)
        self.finder_mock.stop()
        self.env.stop()

    def wait_for(self, condition, timeout=8):
        end = time.monotonic() + timeout
        while not condition() and time.monotonic() < end:
            QTest.qWait(25)
        self.assertTrue(condition(), "background operation did not finish")

    def test_plan_controls_lock_then_unlock_and_failed_name_can_retry(self):
        w = self.window
        w.plan = [PlanRow("Offline star", "12:00:00", "+20:00:00", vmag="8"),
                  PlanRow("Unresolved", "", "", vmag="N/A")]
        for row in w.plan:
            w._append_table_row(row)
        with patch.object(core, "sesame_coordinates", side_effect=RuntimeError("offline")), \
             patch.object(core, "_get_simbad", side_effect=RuntimeError("offline")):
            w.plan_observations()
            self.assertFalse(w.btn_add.isEnabled())
            self.assertFalse(w.btn_upload.isEnabled())
            self.assertFalse(w.btn_apply.isEnabled())
            self.wait_for(lambda: not w._planning_active)
        self.assertTrue(w.btn_add.isEnabled())
        self.assertTrue(w.btn_open_alt.isEnabled())
        self.assertEqual(w.plan[1].ra, "")
        self.assertIn("Could not resolve", w.plan[1].notes)
        self.assertEqual(w.tbl.rowCount(), 2)
        w.clear_plan()
        self.assertEqual(w.tbl.rowCount(), 0)
        self.assertFalse(w.btn_open_alt.isEnabled())

    def test_selection_changes_invalidate_finders_before_debounce(self):
        w = self.window
        w.plan = [PlanRow("A", "12:00:00", "+20:00:00"), PlanRow("B", "13:00:00", "+21:00:00")]
        for row in w.plan:
            w._append_table_row(row)
        w.tbl.selectRow(0)
        w._raw_finder[1] = ("fake",)
        old_request = w._finder_request_id
        w.tbl.selectRow(1)
        self.assertIs(w._selected_row, w.plan[1])
        self.assertGreater(w._finder_request_id, old_request)
        self.assertFalse(w._raw_finder)
        self.assertFalse(w.btn_copy_fov1.isEnabled())

    def test_workspace_resizes_without_replacing_panels(self):
        w = self.window
        eph, etc = w._ephemeris_dialog, w._exposure_dialog
        self.assertEqual(w.workspace.count(), 4)
        self.assertFalse(eph.isWindow())
        self.assertFalse(etc.isWindow())
        originals = [w.workspace.widget(i) for i in range(4)]
        for width, height, orientation in ((760, 600, Qt.Vertical), (1440, 940, Qt.Horizontal), (800, 620, Qt.Vertical)):
            w.resize(width, height)
            for i in range(w.workspace.count()):
                w.workspace.setCurrentIndex(i)
                QTest.qWait(40)
                self.assertIs(w.workspace.currentWidget(), originals[i])
                self.assertGreater(w.workspace.currentWidget().height(), 200)
            self.assertEqual(w.planner_page.splitter.orientation(), orientation)
            self.assertEqual(eph._workspace.splitter.orientation(), orientation)
            self.assertEqual(etc.etc_workspace.splitter.orientation(), orientation)
        w.workspace.setCurrentIndex(0)
        self.assertEqual(w._finder_splitter.count(), 2)

    def test_finder_navigation_updates_table_and_both_charts(self):
        w = self.window
        w.plan = [PlanRow("A", "12:00:00", "+20:00:00", vmag="8"),
                  PlanRow("B", "13:00:00", "+21:00:00", vmag="9")]
        for row in w.plan:
            w._append_table_row(row)
        w._update_target_count()
        with patch.object(core, "fetch_finder_raw", return_value=(np.ones((4, 4)), object(), "Mock DSS")), \
             patch.object(core, "render_finder_figure_from_data", side_effect=lambda *args, **kwargs: core.placeholder_figure(str(args[1]))):
            w.tbl.selectRow(0)
            self.wait_for(lambda: w.btn_copy_fov1.isEnabled() and w.btn_copy_fov2.isEnabled())
            self.assertEqual(w.finder_target.currentIndex(), 0)
            w.btn_next_target.click()
            self.assertEqual(w.tbl.currentRow(), 1)
            self.assertFalse(w.btn_copy_fov1.isEnabled())
            self.wait_for(lambda: w.btn_copy_fov1.isEnabled() and w.btn_copy_fov2.isEnabled())
            self.assertAlmostEqual(w._raw_finder[1][2].ra.deg, 195)
            self.assertAlmostEqual(w._raw_finder[2][2].ra.deg, 195)
            w.btn_previous_target.click()
            self.assertEqual(w.tbl.currentRow(), 0)
        w._finder_select_debounce.stop()

    def test_etc_switch_target_invalidates_results(self):
        w = self.window
        w.plan = [PlanRow("A", "12:00:00", "+20:00:00", vmag="8"),
                  PlanRow("B", "13:00:00", "+21:00:00", vmag="N/A")]
        for row in w.plan:
            w._append_table_row(row)
        w._update_target_count()
        w.tbl.selectRow(0)
        w.btn_use_etc.click()
        etc = w._exposure_dialog
        self.assertEqual(w.workspace.currentIndex(), 2)
        self.assertEqual(etc.etc_target_name.text(), "A")
        self.assertEqual(etc.etc_ref_mag.value(), 8)
        etc.calculate()
        self.assertGreater(etc.etc_table.rowCount(), 0)
        etc.etc_target_selector.setCurrentIndex(2)
        self.assertEqual(etc.etc_target_name.text(), "B")
        self.assertFalse(etc.etc_btn_copy.isEnabled())
        self.assertEqual(etc.etc_table.rowCount(), 0)
        self.assertFalse(etc._magnitude_is_user_valid)
        w._finder_select_debounce.stop()

    def test_epoch_selection_and_session_change_invalidate_finder(self):
        w = self.window
        w.workspace.setCurrentIndex(1)
        eph = w._ephemeris_dialog
        frame = pd.DataFrame({
            "time_local": pd.date_range("2026-12-22 20:00", periods=2, freq="5min", tz="US/Eastern"),
            "target": ["Eros", "Eros"], "ra_deg": [12., 13.], "dec_deg": [20., 21.],
            "ra_hms": ["00:48:00", "00:52:00"], "dec_dms": ["+20:00:00", "+21:00:00"],
            "alt_deg": [30., 40.]
        })
        with patch.object(core, "fetch_finder_raw", return_value=(np.ones((4, 4)), object(), "Mock DSS")), \
             patch.object(core, "render_finder_figure_from_data", side_effect=lambda *args, **kwargs: core.placeholder_figure(str(args[1]))):
            eph._query_finished(frame)
            self.assertEqual(eph.table.currentRow(), 1)
            self.wait_for(lambda: eph.copy_finder_btn.isEnabled())
            eph.table.setCurrentCell(0, 0)
            eph.table.selectRow(0)
            self.assertFalse(eph.copy_finder_btn.isEnabled())
            self.wait_for(lambda: eph.copy_finder_btn.isEnabled())
            self.assertIn("20:00", eph.finder_epoch_label.text())
            self.assertEqual(sum(line.get_gid() == "selected-epoch" for line in eph.canvas.figure.axes[0].lines), 1)
            # A changed session must discard all data, not relabel an old result.
            w.date_edit.setDate(w.date_edit.date().addDays(1))
            with patch.object(w, "refresh_sky"):
                w.apply_date_location()
            self.assertEqual(eph.table.rowCount(), 0)
            self.assertIsNone(eph._result)
            self.assertFalse(eph.copy_finder_btn.isEnabled())
            self.assertIn(eph.planning_date.isoformat(), w.lbl_session.text())

    def test_unresolved_target_does_not_start_finder(self):
        w = self.window
        w.plan = [PlanRow("Unresolved", "", "")]
        w._append_table_row(w.plan[0])
        w.tbl.selectRow(0)
        QTest.qWait(500)
        self.assertFalse(w._finder_workers)
        self.assertFalse(w.btn_copy_fov1.isEnabled())

    def test_session_change_during_horizons_query_discards_late_response(self):
        w = self.window
        w.workspace.setCurrentIndex(1)
        eph = w._ephemeris_dialog
        entered, release = threading.Event(), threading.Event()

        def slow_query(_request):
            entered.set()
            release.wait(3)
            return pd.DataFrame({"target": ["Old session"]})

        with patch.object(ephemeris, "query_horizons_ephemeris", side_effect=slow_query):
            eph.target_edit.setText("Eros")
            eph.generate()
            try:
                self.wait_for(entered.is_set)
                w.date_edit.setDate(w.date_edit.date().addDays(1))
                with patch.object(w, "refresh_sky"):
                    w.apply_date_location()
                self.assertEqual(eph.table.rowCount(), 0)
            finally:
                release.set()
            self.wait_for(lambda: eph._worker is None)
            self.assertIsNone(eph._result)
            self.assertTrue(eph.generate_btn.isEnabled())
            self.assertFalse(eph.export_btn.isEnabled())

    def test_rapid_finder_selection_queues_latest_target(self):
        w = self.window
        w.plan = [PlanRow("A", "12:00:00", "+20:00:00"),
                  PlanRow("B", "13:00:00", "+21:00:00"),
                  PlanRow("C", "14:00:00", "+22:00:00")]
        for row in w.plan:
            w._append_table_row(row)
        w._update_target_count()
        entered, release = threading.Event(), threading.Event()

        def delayed_finder(coord, *_args, **_kwargs):
            if coord.ra.deg < 181:
                entered.set()
                release.wait(3)
            return np.ones((4, 4)), object(), "Mock DSS"

        with patch.object(core, "fetch_finder_raw", side_effect=delayed_finder), \
             patch.object(core, "render_finder_figure_from_data", side_effect=lambda *a, **k: core.placeholder_figure(str(a[1]))):
            w.tbl.selectRow(0)
            try:
                self.wait_for(entered.is_set)
                w.btn_next_target.click()
                w.btn_next_target.click()
                self.assertEqual(w.tbl.currentRow(), 2)
                QTest.qWait(500)
                self.assertTrue(w._finder_pending)
                self.assertFalse(w.btn_copy_fov1.isEnabled())
            finally:
                release.set()
            self.wait_for(lambda: w.btn_copy_fov1.isEnabled() and w.btn_copy_fov2.isEnabled())
            self.assertAlmostEqual(w._raw_finder[1][2].ra.deg, 210)
            self.assertAlmostEqual(w._raw_finder[2][2].ra.deg, 210)

    def test_advanced_rho_profile_and_calibration(self):
        from planner_ui.calibration import CalibrationDialog, DEFAULTS, TestFrameDialog, load_profile
        from unittest.mock import MagicMock
        w = self.window
        w.workspace.setCurrentIndex(2)
        e = w._exposure_dialog
        settings = MagicMock()
        from PySide6.QtCore import QSettings
        settings.status.return_value = QSettings.NoError
        with patch("planner_ui.calibration.QSettings") as constructor:
            constructor.return_value = settings
            constructor.NoError = QSettings.NoError
            d = CalibrationDialog(w, DEFAULTS)
            d.fields["gain3"].setValue(.42)
            d.reject()
            settings.setValue.assert_not_called()
            d.reset_fields()
            self.assertEqual(d.fields["gain3"].value(), .375)
            d.fields["skyr"].setValue(5.)
            d.accept()
            settings.value.return_value = settings.setValue.call_args.args[1]
            e.profile = load_profile()
            self.assertEqual(e.profile["skyr"], 5)
        e.etc_ref_mag.setValue(13)
        e.width_mode.setCurrentIndex(2)
        e.width_input.setValue(6)
        cfg, _, _ = e._build_calculation_inputs()
        self.assertAlmostEqual(cfg.seeing_fwhm_arcsec, 9.72)
        self.assertAlmostEqual(cfg.bias_adu, 1328)
        self.assertEqual(cfg.sky_adu_s_pix["r"], 5)
        e.calculate()
        self.assertIn("Safety margin", e.detail.text())
        e.etc_binning.setCurrentIndex(0)
        self.assertFalse(e._results)
        cfg, _, _ = e._build_calculation_inputs()
        self.assertAlmostEqual(cfg.read_noise_e, 11)
        self.assertIsNone(cfg.sky_adu_s_pix)
        e.etc_tabs.setCurrentIndex(1)
        e.etc_profile.setCurrentIndex(1)
        cfg, _, _ = e._build_calculation_inputs()
        self.assertEqual(cfg.bias_adu, 0)
        self.assertIsNone(cfg.sky_adu_s_pix)
        t = TestFrameDialog(e, DEFAULTS, 3)
        for field, value in zip(t.inputs, (60, 12000, 1500, 40000)):
            field.setValue(value)
        t.estimate()
        self.assertIn("40,000", t.result.text())

    def test_planned_airmass_uses_selected_epoch(self):
        w = self.window
        row = PlanRow("A", "12:00:00", "+20:00:00", vmag="10")
        w.plan = [row]
        e = w._exposure_dialog
        e.refresh_planner_targets(row)
        e.epoch.setCurrentIndex(1)
        e.etc_ref_mag.setValue(11.5)
        e.refresh_planner_targets()
        self.assertAlmostEqual(e.etc_ref_mag.value(), 11.5)
        with patch.object(core, "get_observer") as obs:
            obs.return_value.altaz.return_value.alt.deg = 30
            _, target, _ = e._build_calculation_inputs()
            self.assertAlmostEqual(target.airmass, 2)
            obs.return_value.altaz.return_value.alt.deg = -10
            with self.assertRaises(ValueError):
                e._build_calculation_inputs()
