"""Pins for the fuel baseline confirmation rule.

A single transient under-reading (the F-16 fuel gauge occasionally drops one external tank for
one sample) must not become the minimum baseline: every normal sample afterwards would look
like an in-air rise.  A lower reading is a pending low and only lowers the baseline once the
next sample stays at or below it within ``gauge_floor``.  Real consumption still lowers the
baseline sample by sample, and a genuine rise after a lone dip is still a finding.
"""
from __future__ import annotations

import importlib.util
import sys

from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "plugins" / "anticheat" / "detectors.py"


def _load_detectors():
    spec = importlib.util.spec_from_file_location("anticheat_detectors_fuel_dip", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


detectors = _load_detectors()
Frame = detectors.Frame
DetectorSet = detectors.DetectorSet
GAUGE_FLOOR = detectors.DETECTOR_DEFAULTS["fuel"]["gauge_floor"]
DT = 0.2


def fuel_frames(fuels: list[float], *, utype: str = "F-16C_50", uid: int = 16798982) -> list[Frame]:
    frames = []
    for i, fuel in enumerate(fuels):
        t = round(i * DT, 3)
        frames.append(Frame(t=t, name="Pilot", type=utype, fuel=fuel, life=1.0,
                            pos=(250.0 * t, 5000.0, 0.0), vel=(250.0, 0.0, 0.0),
                            uid=uid, in_air=True, on_tanker=False))
    return frames


def feed(detections: DetectorSet, frames: list[Frame]) -> list:
    return [f for _, f in detections.feed(frames)]


def test_single_low_f16_sample_never_poisons_the_baseline():
    """1.4846 ... 1.44 baseline, one 1.3319 dip, then 1.4435/1.4430 for > give_up_s: silent."""
    pre = [1.4846, 1.4800, 1.4750, 1.4700, 1.4650, 1.4600, 1.4550, 1.4500, 1.4450,
           1.4400, 1.4400, 1.4400]
    after = [1.3319, 1.4435, 1.4430] + [1.4430] * 60
    detections = DetectorSet()
    findings = feed(detections, fuel_frames(pre + after))
    assert findings == []
    track = detections.tracks["Pilot"]
    assert track._fuel_min == 1.44
    assert track._fuel_pending_low is None


def test_real_burn_descent_lowers_the_baseline():
    """A monotonic descent is confirmed every second sample and the baseline follows it down."""
    burn = [round(0.50 - 0.001 * i, 4) for i in range(1, 101)]
    detections = DetectorSet()
    findings = feed(detections, fuel_frames([0.50] * 5 + burn))
    assert findings == []
    track = detections.tracks["Pilot"]
    assert track._fuel_min == burn[-1]
    assert track._fuel_pending_low is None


def test_two_consecutive_low_samples_confirm_a_new_baseline():
    detections = DetectorSet()
    assert feed(detections, fuel_frames([0.80] * 5 + [0.40, 0.40])) == []
    assert detections.tracks["Pilot"]._fuel_min == 0.40
    findings = feed(detections, fuel_frames([0.40] + [0.70] * 60))
    assert [f.detector for f in findings] == ["fuel"]
    assert findings[0].measured["baseline"] == 0.40
    assert findings[0].measured["rise"] == 0.30


def test_genuine_step_rise_from_confirmed_baseline_still_fires():
    detections = DetectorSet()
    findings = feed(detections, fuel_frames([0.45] * 5 + [0.90] * 60))
    assert [f.detector for f in findings] == ["fuel"]
    assert findings[0].measured["baseline"] == 0.45
    assert findings[0].measured["rise"] == 0.45


def test_single_dip_then_real_step_rise_is_still_caught():
    """The dip is discarded, the pre-dip baseline stands and the 0.30 step rise still flags."""
    fuels = [0.50] * 5 + [0.30] + [0.80] * 60
    detections = DetectorSet()
    findings = feed(detections, fuel_frames(fuels))
    assert [f.detector for f in findings] == ["fuel"]
    assert findings[0].measured["baseline"] == 0.50
    assert findings[0].measured["rise"] == 0.30


def test_dip_followed_by_an_intermediate_level_does_not_keep_the_dip():
    """1.44 baseline, 1.3319 dip, then 1.42/1.419: the dip is noise, 1.419 is the new low."""
    detections = DetectorSet()
    fuels = [1.44] * 5 + [1.3319, 1.42, 1.419, 1.419]
    assert feed(detections, fuel_frames(fuels)) == []
    assert detections.tracks["Pilot"]._fuel_min == 1.419


def test_dip_within_gauge_floor_of_the_pending_low_confirms_it():
    """The confirmation tolerance is the gauge floor: a second sample just above the dip confirms."""
    dip = 0.40
    detections = DetectorSet()
    assert feed(detections, fuel_frames([0.80] * 5 + [dip, dip + GAUGE_FLOOR * 0.5])) == []
    assert detections.tracks["Pilot"]._fuel_min == dip


def test_single_dip_during_an_armed_rise_still_fires():
    """A dip below the baseline does not poison it; the sustained rise past it still flags."""
    detections = DetectorSet()
    fuels = [0.50] * 5 + [0.80] * 10 + [0.30] + [0.80] * 60
    findings = feed(detections, fuel_frames(fuels))
    assert [f.detector for f in findings] == ["fuel"]
    assert findings[0].measured["baseline"] == 0.50
    assert findings[0].measured["rise"] == 0.30
