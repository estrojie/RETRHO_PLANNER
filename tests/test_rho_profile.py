from unittest import TestCase
from dataclasses import replace
import planner_core as core
import rho_calibration as rho


class DetectorTests(TestCase):
    def setUp(self):
        self.cfg = core.ExposureCalculatorConfig(
            bias_adu=1328, gain_e_per_adu=.375, dark_current_e_s_pix=.26,
            binning_factor=3, sky_adu_s_pix=rho.SKY, read_noise_e=16.8)

    def test_bias_is_in_raw_peak_not_noise(self):
        target = core.ExposureTarget()
        rows = core.calculate_exposure_times(self.cfg, target)
        r = rows[1]
        self.assertAlmostEqual(r["predicted_peak_counts_adu"], 40000)
        self.assertAlmostEqual(r["net_peak_adu"] + r["background_adu"], 40000)
        self.assertAlmostEqual(r["background_adu"], 1328 + (4.72 + .26/.375)*r["suggested_subexposure_s"])
        self.assertAlmostEqual(r["headroom_adu"], 65535*.8-40000)
        self.assertEqual(rows[5]["sky_model"], "Theoretical")
        other = core.calculate_exposure_times(replace(self.cfg, bias_adu=0, desired_peak_counts_adu=38672), target)[1]
        self.assertAlmostEqual(r["achieved_snr"], other["achieved_snr"])

    def test_target_and_safety(self):
        with self.assertRaises(ValueError):
            core.calculate_exposure_times(replace(self.cfg, desired_peak_counts_adu=1300), core.ExposureTarget())
        for desired in (None, 63000):
            rows = core.calculate_exposure_times(replace(self.cfg, desired_peak_counts_adu=desired), core.ExposureTarget())
            for row in rows:
                self.assertGreaterEqual(row["headroom_adu"], -1e-6)
                self.assertGreaterEqual(row["achieved_snr"], 99.999)
        bright = core.calculate_exposure_times(self.cfg, core.ExposureTarget(reference_mag_ab=0))
        self.assertEqual(bright[0]["suggested_n"], 0)

    def test_linear_test_frame(self):
        args = (1328, 52428, 65535, .1, 300)
        t, nominal, bg, star = rho.test_exposure(60, 12000, 1500, 40000, *args)
        self.assertAlmostEqual(t, 60*38672/10672)
        self.assertAlmostEqual(star+bg, 40000)
        self.assertAlmostEqual(t, nominal)
        self.assertEqual(rho.test_exposure(60, 3000, 1500, 40000, *args)[0], 300)
        for peak in (1400, 60000, 65535):
            with self.assertRaises(ValueError):
                rho.test_exposure(60, peak, 1500, 40000, *args)
