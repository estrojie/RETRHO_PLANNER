"""Offline Qt workflow checks at the same API/worker boundary as the desktop."""
import os
import time
from unittest import TestCase
from unittest.mock import patch
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from planner_ui.window import MainWindow
from planner_ui.workers import PlanRow
from planner_ui.common import apply_app_style
from ephemeris_dialog import EphemerisDialog
import planner_core as core


class UIWorkflowTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_app_style(cls.app)

    def setUp(self):
        self.env = patch.dict(os.environ, {"RHO_PLANNER_SELF_TEST": "1"})
        self.env.start()
        self.window = MainWindow()
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        self.window.close()
        self.app.processEvents()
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

    def test_workspace_and_compact_ephemeris(self):
        w = self.window
        w.resize(760, 600)
        self.app.processEvents()
        for i in range(w.workspace.count()):
            w.workspace.setCurrentIndex(i)
            self.app.processEvents()
            self.assertGreater(w.workspace.currentWidget().height(), 200)
        dlg = EphemerisDialog(w, site=core.get_site_config(), planning_date=core.get_planning_date(),
                              min_alt_deg=26, max_alt_deg=62)
        dlg.resize(760, 580)
        dlg.show()
        self.app.processEvents()
        self.assertTrue(dlg._compact)
        self.assertEqual(dlg._compact_tabs.count(), 4)
        dlg.resize(1400, 850)
        self.app.processEvents()
        self.assertFalse(dlg._compact)
        self.assertEqual(dlg._workspace_grid.count(), 4)
        dlg.close()
