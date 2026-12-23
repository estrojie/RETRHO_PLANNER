# RETRHO Planner

Desktop observing-night planner for the Remote Experimental Team at Rosemary Hill Observatory (RETRHO). The 2.0 development redesign retains the established scientific tools while separating network services, background jobs and desktop views.

## Install

Download the appropriate executable or bundle from the [Releases](https://github.com/estrojie/RETRHO_PLANNER/releases) page. Windows uses the portable EXE, macOS the application bundle, and Linux the AppImage/bundle. The development branch is not a released binary.

To run the source checkout using Python 3.11 or later:

```sh
python -m venv .venv
# Activate the environment for your OS, then:
python -m pip install -r requirements.txt
python main.py
```

## Observing workflow

1. **Session & sky:** select the local observing date, observatory coordinates, IANA timezone, and altitude limits. Click **Apply session settings**. The persistent session strip shows the applied configuration, local sunset and 20:00 Moon conditions, and current/+1 h cloud cover, not unapplied edits. Defaults are Rosemary Hill Observatory (29.400041° N, −82.585953° E, 31 m, US/Eastern), with 26–62° altitude limits.
2. **Targets:** type a name, enter both RA and Dec, or import a CSV/XLSX list. Decimal RA is in degrees; sexagesimal RA is in hours. Declination is in degrees. A name is optional when both coordinates are given. Priority 1 is highest.
3. Click **Plan Observations**. The table reports the resolved coordinates, Johnson V (if available), sampled altitude windows and per-target notes. An unresolved object does not prevent the other targets from being processed. Retry planning after a network interruption or use manual coordinates.
4. **Altitude:** inspect the plot, select objects in the altitude/airmass inspector, toggle UTC/local time, or copy the plot. Altitude windows represent the telescope altitude range, not necessarily darkness. The existing 17:00–07:00 local window and 2-minute samples are retained.
5. **Finder charts:** select a target in the Observation planner table: both finder charts update in the same workspace. The finder target selector and previous/next controls also select table rows. The selected altitude curve is emphasized. Adjust the rectangular FOVs, survey, roll or flips. Both FOVs have their own inspect/copy actions. The inspector supports sky-coordinate readout, markings, measurement and catalogue identification. Missing images never substitute a previous target's chart.
6. **Ephemeris:** open the Ephemeris tab for JPL Horizons predictions using the applied observing session. Generate, then select an epoch to mark the altitude plot and automatically update its finder. Refresh retries the selected epoch. Applying a changed session clears outdated ephemerides. CSV and readable observing-log image export remain available.
7. **Exposure calculator:** open its tab, use the selected target from the planner, select any planned target, or manually enter a magnitude and band. Changing inputs clears stale results; calculate again when ready. The simple/advanced calculator supports point and extended sources, broad/narrowband filters, SNR and saturation limits. Estimates depend on the entered photometry, throughput, background and instrument assumptions; compare against measured counts before an observing run.

The workspaces use resizable splitters at desktop widths and stack their panels with scrolling on smaller displays instead of hiding related tools behind secondary tabs. The complete data tables retain horizontal scrolling.

CSV/XLSX example:

```csv
Name,RA,Dec,Priority,Vmag
HD 10476,,,1,
Example,12:00:00,+20:00:00,3,8.5
```

## Reliability and degraded operation

- SIMBAD requests use bounded timeouts, independent mirror failover, temporary cooldown after connectivity failures and successful lookup caching. Coordinates and V magnitude share a lookup where possible; Sesame is the independent coordinate fallback. A missing Johnson V is not replaced with Gaia G or Tycho VT.
- VizieR catalogue queries can switch mirrors. Star-identification results indicate partial catalogue coverage when a provider is unavailable. The same requested survey remains authoritative, with the existing explicitly labelled Pan-STARRS to DSS fallback.
- Local sunset, Moon and altitude calculations use the bundled/cached IERS data and do not require weather or catalogue access. Current and one-hour-ahead NWS cloud cover are independent, valid-time forecasts (not forecasts for the selected planning date).
- Background workers use request snapshots and discard obsolete results. Main window data-entry controls are locked while a plan is being calculated. Only the latest finder request is queued; successful cutouts are briefly cached in memory. Closing during network work waits for the bounded active request rather than forcibly terminating a Qt thread.
- No live external service can be guaranteed. If lookup or imaging fails, retry or select another survey; manually entered coordinates still support offline planning.

## Development

```sh
python -m unittest discover -s tests -v
```

For the offline Qt smoke test, set `QT_QPA_PLATFORM=offscreen` and `RHO_PLANNER_SELF_TEST=1`, then run `python main.py`. The desktop workflow builds and smoke-tests Windows, macOS and Linux. Release tags retain the established auto-update and checksum behavior.

| Component | Responsibility |
| --- | --- |
| `main.py` | App entry point and packaged smoke test |
| `planner_ui/window.py` | Workspace, target plan, session state and actions |
| `planner_ui/workers.py` | Background request lifecycle and result snapshots |
| `planner_ui/inspectors.py` | Altitude and finder inspectors |
| `planner_ui/exposure.py` | Exposure calculator |
| `planner_ui/common.py` | Shared theme, geometry and safe closing |
| `catalog_services.py` | SIMBAD, Sesame and VizieR service resilience |
| `planner_core.py` | Astronomy, WCS, finder imaging, ETC and import calculations |
| `ephemeris.py`, `ephemeris_dialog.py` | Horizons computation and presentation |
| `iers_support.py`, `updater.py` | Earth-orientation data and updates |

The redesign deliberately does not recalibrate the exposure calculator or change
the scientific observing constraints without review. Live remote-service checks
and native-platform package tests should be completed before tagging v2.0.0.

## RHO exposure calibration

**Advanced RHO settings** opens a separate resizable window. Edit detector gain,
read noise, dark current and bias independently for each binning. Sky rates are
dark-subtracted ADU/s per 3×3 output pixel. Set a sky rate to −1 for theoretical
sky. Conditions control the three Quick presets and the point-source peak
multiplier. Instrument controls include pixel scale, aperture, obstruction,
throughput, ADC, full well, safety fraction and shutter limits. Save applies the
profile locally and invalidates old results. Cancel discards edits. Restore
Defaults resets all four pages when followed by Save. The Advanced input tab
also supports temporary custom equipment with theoretical sky and zero bias.

The RHO profile uses February and November 2026 calibration frames near 0 °C.
3×3 defaults are 0.375 e⁻/ADU, 16.8 e⁻ read noise, 0.26 e⁻/s per output pixel
and 1328 ADU bias. 1×1 is preliminary. 2×2 retains legacy estimates with unknown
bias set to zero. Measure the bias before using 2×2 test scaling. Background
rates for g/r/i are 3.02/4.72/2.05 ADU/s. z and narrowband measurements are
provisional, H-beta and other binning use theoretical sky. These rates describe
the sampled fields, including diffuse light. Throughput and extinction remain
modeled. The default peak multiplier is unity pending independent calibration.

Choose an observing time for a resolved planner target to calculate airmass
from its altitude on the applied local night. Times are spaced five minutes
apart. Enter delivered FWHM in arcseconds or binned pixels to override mode
defaults. Select a result row for background (including bias), net source peak,
margin to the configured safety threshold and stacked S/N. Good, typical and
poor totals vary image width at fixed airmass, not statistical confidence bounds.
Raw peak targets include the pedestal. Noise excludes that fixed offset.

**RHO test exposure** works without a magnitude. Select binning in the main
calculator, then enter an unsaturated raw peak and local raw background from
the same frame. Under stable, linear conditions the nominal time is the trial
time multiplied by (desired raw peak − bias)/(trial raw peak − bias).
The tool respects configured shutter and safety limits. Repeat after focus,
target, filter, binning or transparency changes. This estimates a peak only.
