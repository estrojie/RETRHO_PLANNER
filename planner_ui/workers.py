# main.py
from __future__ import annotations
from dataclasses import dataclass
from typing   import List

import numpy as np


from PySide6.QtCore    import (
    QThread, Signal
)

from astropy.coordinates import SkyCoord

import planner_core as core
import updater

@dataclass
class PlanRow:
    name:            str
    ra:              str
    dec:             str
    priority:        int = 3
    vmag:            str = "N/A"
    visible_windows: str = "—"
    notes:           str = ""

class PlanWorker(QThread):
    completed = Signal(int, list, object, list, list)
    failed = Signal(int, str)
    progress = Signal(int, int, str)

    def __init__(
        self,
        request_id: int,
        plan: List[PlanRow],
        min_alt: float,
        max_alt: float,
        site,
        planning_date,
    ):
        super().__init__()
        self.request_id = int(request_id)
        self.plan = list(plan)
        self.min_alt = min_alt
        self.max_alt = max_alt
        self.site = site
        self.planning_date = planning_date

    def run(self):
        try:
            updated: List[PlanRow] = []
            coords, names = [], []

            total = len(self.plan)
            for index, row in enumerate(self.plan, start=1):
                if self.isInterruptionRequested():
                    return
                self.progress.emit(index, total, f"Resolving {row.name or 'target'}…")

                existing_vmag = str(row.vmag or "").strip().lower()
                needs_vmag = existing_vmag in (
                    "", "n/a", "na", "nan", "none", "—", "-"
                )

                try:
                    rt = core.resolve_target(
                        row.name,
                        row.ra,
                        row.dec,
                        lookup_photometry=needs_vmag and row.name != "Unnamed Target",
                    )
                    resolved_ok = True
                except Exception as exc:
                    resolved_ok = False
                    resolution_error = str(exc)

                if not resolved_ok:
                    updated.append(PlanRow(
                        name             = row.name or "Unnamed Target",
                        ra               = row.ra,
                        dec              = row.dec,
                        priority         = row.priority,
                        vmag             = row.vmag,
                        visible_windows  = "—",
                        notes            = resolution_error,
                    ))
                    continue

                note = ""
                try:
                    if rt.coord.dec.deg > core.DEC_WARNING_LIMIT_DEG:
                        note = "Dec > +60° (Potentially Not Observable at RHO)"
                except Exception:
                    pass

                try:
                    self.progress.emit(index, total, f"Computing visibility for {rt.display_name}…")
                    windows = core.compute_visibility_windows(
                        rt.coord,
                        self.min_alt,
                        self.max_alt,
                        site=self.site,
                        planning_date=self.planning_date,
                    )
                    windows_s = core.format_visibility_windows(windows)
                except Exception as exc:
                    windows_s = "—"
                    note = "; ".join(filter(None, [note, f"Visibility failed: {exc}"]))

                preferred = row.vmag
                if str(preferred).strip().lower() in ("", "n/a", "na", "nan", "none", "—", "-"):
                    preferred = rt.vmag

                vmag_s = "N/A"
                try:
                    v = float(preferred)
                    if np.isfinite(v):
                        vmag_s = f"{v:.2f}"
                except Exception:
                    sv = str(preferred).strip()
                    if sv:
                        vmag_s = sv

                if needs_vmag and vmag_s == "N/A":
                    note = "; ".join(filter(None, [note, "Johnson V unavailable; coordinates usable"]))

                updated.append(PlanRow(
                    name            = rt.display_name,
                    ra              = rt.coord.ra.to_string(unit=core.u.hour, sep=":", precision=2),
                    dec             = rt.coord.dec.to_string(unit=core.u.deg,  sep=":", precision=2, alwayssign=True),
                    priority        = row.priority,
                    vmag            = vmag_s,
                    visible_windows = windows_s,
                    notes           = note,
                ))
                coords.append(rt.coord)
                names.append(rt.display_name)

            if self.isInterruptionRequested():
                return

            # Stable priority ordering: lower number means higher observing priority.
            updated.sort(key=lambda planned_row: int(planned_row.priority))

            alt_fig = (
                core.plot_altitudes(
                    coords,
                    names,
                    self.min_alt,
                    self.max_alt,
                    site=self.site,
                    planning_date=self.planning_date,
                )
                if coords else None
            )
            self.completed.emit(self.request_id, updated, alt_fig, coords, names)
        except Exception as e:
            self.failed.emit(self.request_id, str(e))



class UpdateCheckWorker(QThread):
    result_ready = Signal(object)
    failed = Signal(str)

    def __init__(self, current_version: str):
        super().__init__()
        self.current_version = str(current_version)

    def run(self):
        try:
            self.result_ready.emit(updater.check_latest_release(self.current_version))
        except Exception as exc:
            self.failed.emit(str(exc))


class UpdateDownloadWorker(QThread):
    result_ready = Signal(object)
    failed = Signal(str)
    progress = Signal(int)

    def __init__(self, release_info):
        super().__init__()
        self.release_info = release_info

    def run(self):
        try:
            path = updater.download_release_asset(
                self.release_info,
                progress=lambda value: self.progress.emit(int(value)),
            )
            self.result_ready.emit(path)
        except Exception as exc:
            self.failed.emit(str(exc))


class FinderWorker(QThread):
    completed = Signal(
        int, object, object, object, object, object, object, object, str, str,
        int, int, int, int,
    )
    failed   = Signal(int, str)

    def __init__(
        self,
        request_id: int,
        name: str, ra: str, dec: str,
        fov1_w: int, fov1_h: int,
        fov2_w: int, fov2_h: int,
        mode:     str,
        roll_deg: float = 0.0,
        flip_horizontal: bool = False,
        flip_vertical: bool = False,
    ):
        super().__init__()
        self.request_id = request_id
        self.name       = name
        self.ra, self.dec = ra, dec
        self.fov1_w, self.fov1_h = fov1_w, fov1_h
        self.fov2_w, self.fov2_h = fov2_w, fov2_h
        self.mode     = mode
        self.roll_deg = float(roll_deg)
        self.flip_horizontal = bool(flip_horizontal)
        self.flip_vertical = bool(flip_vertical)

    def run(self):
        try:
            rt = core.resolve_target(
                self.name, self.ra, self.dec, lookup_photometry=False
            )

            data1, wcs1, lbl1 = core.fetch_finder_raw(
                rt.coord, self.fov1_w, self.mode, fov_h_arcmin=self.fov1_h)
            if self.isInterruptionRequested():
                return
            data2, wcs2, lbl2 = core.fetch_finder_raw(
                rt.coord, self.fov2_w, self.mode, fov_h_arcmin=self.fov2_h)

            if self.isInterruptionRequested():
                return
            if data1 is not None and wcs1 is not None:
                fig1 = core.render_finder_figure_from_data(
                    rt.coord, rt.display_name, data1, wcs1,
                    self.fov1_w, lbl1, self.roll_deg, fov_h_arcmin=self.fov1_h,
                    flip_horizontal=self.flip_horizontal,
                    flip_vertical=self.flip_vertical)
            else:
                fig1 = core._empty_finder_figure(rt.display_name, self.fov1_w, self.fov1_h)
                data1, wcs1, lbl1 = None, None, ""

            if data2 is not None and wcs2 is not None:
                fig2 = core.render_finder_figure_from_data(
                    rt.coord, rt.display_name, data2, wcs2,
                    self.fov2_w, lbl2, self.roll_deg, fov_h_arcmin=self.fov2_h,
                    flip_horizontal=self.flip_horizontal,
                    flip_vertical=self.flip_vertical)
            else:
                fig2 = core._empty_finder_figure(rt.display_name, self.fov2_w, self.fov2_h)
                data2, wcs2, lbl2 = None, None, ""

            self.completed.emit(
                self.request_id, fig1, fig2,
                data1, wcs1, data2, wcs2,
                rt.coord, lbl1, lbl2,
                int(self.fov1_w), int(self.fov1_h),
                int(self.fov2_w), int(self.fov2_h),
            )
        except Exception as e:
            self.failed.emit(self.request_id, str(e))


class StarIdWorker(QThread):
    completed = Signal(object)
    failed   = Signal(str)

    def __init__(self, coord: SkyCoord, radius_arcsec: float = 30.0):
        super().__init__()
        self.coord         = coord
        self.radius_arcsec = float(radius_arcsec)

    def run(self):
        try:
            result = core.identify_star_at_coord(self.coord, self.radius_arcsec)
            self.completed.emit(result)
        except Exception as e:
            self.failed.emit(str(e))

class PhotometryWorker(QThread):
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, name: str):
        super().__init__()
        self.name = str(name or "").strip()

    def run(self):
        try:
            value = core.lookup_v_magnitude(self.name)
            self.completed.emit(value)
        except Exception as exc:
            self.failed.emit(str(exc))


class SkyConditionsWorker(QThread):
    completed = Signal(int, object)
    failed   = Signal(int, str)

    def __init__(self, request_id: int, site, planning_date):
        super().__init__()
        self.request_id = int(request_id)
        self.site = site
        self.planning_date = planning_date

    def run(self):
        try:
            local = core.sky_conditions(site=self.site, planning_date=self.planning_date, include_weather=False)
            self.completed.emit(self.request_id, {**local, "weather_pending": True})
            if not self.isInterruptionRequested():
                weather = core.get_cloud_cover_now_next(self.site.lat, self.site.lon)
                self.completed.emit(self.request_id, {**local, **weather})
        except Exception as e:
            self.failed.emit(self.request_id, str(e))
