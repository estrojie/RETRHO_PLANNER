"""RHO detector measurements near 0 C. All pixel rates refer to output pixels."""
import math

# gain, read noise, dark current, raw bias. 2x2 retains legacy estimates.
DETECTORS = {1: (.39, 11., .027, 1046.), 2: (.37, 9.3, .60, 0.),
             3: (.375, 16.8, .26, 1328.)}
SKY = {"g": 3.02, "r": 4.72, "i": 2.05, "z": 1.19, "H-alpha": .365,
       "OIII": .233, "SII": .107, "H-beta": None}
CONDITIONS = {"good": (9., 1.15), "typical": (10.6, 1.30), "poor": (14., 1.70)}


def test_exposure(seconds, peak, background, desired, bias, limit, adc, minimum, maximum):
    """Scale a linear, same-filter raw frame. Only bias is time independent."""
    if not all(map(math.isfinite, (seconds, peak, background, desired, bias, limit, adc, minimum, maximum))):
        raise ValueError("All test values must be finite.")
    if not (0 <= bias <= background < peak < adc and seconds > 0 and desired > bias):
        raise ValueError("Use a positive exposure and unsaturated raw peak above background ≥ bias. Target must exceed bias.")
    if peak >= limit:
        raise ValueError("Test peak reaches the configured safety limit. Use a shorter test.")
    rate = (peak - bias) / seconds
    nominal = (desired - bias) / rate
    duration = min(nominal, (limit - bias) / rate, maximum)
    if duration < minimum:
        raise ValueError("Exposure is below the shutter minimum. Check focus or reduce the incoming light.")
    sky = bias + (background - bias) * duration / seconds
    return duration, nominal, sky, (peak - background) * duration / seconds
