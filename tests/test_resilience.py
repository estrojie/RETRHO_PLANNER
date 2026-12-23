"""Offline fault injection for catalogue, weather, finder and planning paths."""
from datetime import datetime, timedelta, timezone
from unittest import TestCase
from unittest.mock import Mock, patch
from io import BytesIO

import numpy as np
import requests
from astropy.table import Table
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
import catalog_services as services
import planner_core as core


class ServiceTests(TestCase):
    def setUp(self):
        for mapping in (services._cache, services._preferred, services._unavailable_until):
            mapping.clear()

    def test_simbad_mirror_failure_and_photometry_without_second_request(self):
        table = Table({"main_id": ["HD 10476"], "ra": [25.0], "dec": [20.0], "V": [5.2]})
        stream = BytesIO()
        table.write(stream, format="votable")
        response = Mock(content=stream.getvalue())
        response.raise_for_status.return_value = None
        with patch.object(services.requests, "post", side_effect=[requests.Timeout(), response]) as post:
            result = core.resolve_target("HD 10476", "", "", lookup_photometry=True)
            self.assertAlmostEqual(result.coord.ra.deg, 25)
            self.assertAlmostEqual(result.vmag, 5.2)
            self.assertEqual(core.lookup_v_magnitude("hd 10476"), 5.2)
            self.assertEqual(post.call_count, 2)
            self.assertIn(services.SIMBAD_HOSTS[1], post.call_args.args[0])
            self.assertEqual(post.call_args.kwargs["timeout"], services.TIMEOUT)

    def test_total_simbad_outage_falls_back_and_does_not_repeat_failed_mirrors(self):
        with patch.object(services.requests, "post", side_effect=requests.Timeout()) as post, \
             patch.object(core, "sesame_coordinates", return_value=SkyCoord(30, 20, unit="deg")):
            result = core.resolve_target("Some star", "", "", True)
            self.assertEqual(result.method, "Sesame fallback")
            self.assertEqual(result.vmag, "N/A")
            core.resolve_target("Another star", "", "", True)
            self.assertEqual(post.call_count, 3)

    def test_name_and_manual_coordinate_validation(self):
        with patch.object(core, "_get_simbad", side_effect=AssertionError("network")):
            with self.assertRaises(ValueError):
                core.resolve_target("star", "10:00:00", "")
            with self.assertRaises(ValueError):
                core.parse_radec("-1", "20")
            self.assertAlmostEqual(core.resolve_target("", "12 00 00", "+20 00 00").coord.ra.deg, 180)

    def test_stale_nws_forecast_not_displayed_as_current(self):
        yesterday = datetime.now(timezone.utc) - timedelta(days=1)
        meta = Mock()
        meta.json.return_value = {"properties": {"gridId": "ABC", "gridX": 1, "gridY": 2}}
        grid = Mock()
        grid.json.return_value = {"properties": {"skyCover": {"values": [
            {"validTime": yesterday.isoformat() + "/PT1H", "value": 99}]}}}
        with patch.object(core.requests, "get", side_effect=[meta, grid]):
            output = core.get_cloud_cover_now_next(29, -82)
        self.assertIsNone(output["cloud_now_pct"])
        self.assertIsNone(output["cloud_next_pct"])
        self.assertTrue(output["cloud_error"])

    def test_weather_outage_does_not_invalidate_local_sky(self):
        with patch.object(core.requests, "get", side_effect=requests.Timeout()):
            output = core.sky_conditions()
        self.assertIsNotNone(output["sunset_local"])
        self.assertIsNotNone(output["moon_alt_deg"])
        self.assertIsNone(output["cloud_now_pct"])

    def test_finder_cache_only_keeps_successful_cutouts(self):
        core._finder_cache.clear()
        coord = SkyCoord(30, 20, unit="deg")
        arr = np.ones((5, 5))
        wcs = WCS(naxis=2)
        with patch.object(core, "_fetch_finder_raw_uncached", side_effect=[
            (None, None, ""), (arr, wcs, "DSS")]) as fetch:
            self.assertIsNone(core.fetch_finder_raw(coord, 20, "DSS")[0])
            self.assertIs(core.fetch_finder_raw(coord, 20, "DSS")[0], arr)
            self.assertIs(core.fetch_finder_raw(coord, 20, "DSS")[0], arr)
            self.assertEqual(fetch.call_count, 2)
        core._finder_cache.clear()
