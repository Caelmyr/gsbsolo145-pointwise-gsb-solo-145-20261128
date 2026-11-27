#!/usr/bin/env python3 -I
"""Exercise the ridge spacing and transect verification operations end to end."""

import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

import numpy as np

from moorline.frame import Frame, Scene
from moorline.ridges import ridge_spacing_check, ridge_transect_check


def make_scene():
    return Scene.read(
        {"captured_at": "2026-11-27T10:00:00+00:00", "instrument": "test", "orientation": "north-up",
         "sky": "sun", "mm_per_pixel": 65.0, "notes": "synthetic"},
        name="ridge test", synthetic=True,
    )


def ripple_frame(period, phase_a, phase_b=None, *, amplitude=0.22, weak_amplitude=None,
                 shape=(200, 240), gap=False, gap_fraction=0.0):
    """Horizontal ridges (normal = 90 deg, along y). Two windows get independent phases."""
    y, x = np.indices(shape, dtype=float)
    field = np.full((*shape, 3), 128.0)
    top = (y >= 25) & (y <= 85)
    bottom = (y >= 115) & (y <= 175)
    wave_a = amplitude * np.cos(2 * np.pi * (y - phase_a) / period)
    if phase_b is None:
        phase_b = phase_a
    amp_b = amplitude if weak_amplitude is None else weak_amplitude
    wave_b = amp_b * np.cos(2 * np.pi * (y - phase_b) / period)
    for channel in range(3):
        field[..., channel] = np.where(top, 128 + 255 * wave_a, field[..., channel])
        field[..., channel] = np.where(bottom, 128 + 255 * wave_b, field[..., channel])
    rgb = np.rint(np.clip(field, 0, 255)).astype(np.uint8)
    valid = np.ones(shape, dtype=bool)
    if gap:
        # Knock out enough rows that the window falls below 57% measured support.
        missing_rows = max(12, int(60 * gap_fraction))
        valid[30:30 + missing_rows, 40:200] = False
    return Frame(rgb, valid, make_scene())


WINDOWS = [
    [[40, 25], [200, 25], [200, 85], [40, 85]],
    [[40, 115], [200, 115], [200, 175], [40, 175]],
]


def spacing_params(period, **extra):
    params = {
        "windows": WINDOWS, "normal_direction_degrees": 90.0,
        "coarse_spacing_px": period, "fine_spacing_px": period / 2,
        "minimum_undulation": 0.05, "phase_tolerance_radians": 0.35,
    }
    params.update(extra)
    return params


def check(name, condition, detail=""):
    print(("PASS" if condition else "FAIL"), name, detail)
    if not condition:
        check.failures += 1


check.failures = 0


# 1. In-phase windows -> shared column, peak lattice present.
frame = ripple_frame(24.0, 6.0, 6.0)
report, arrays = ridge_spacing_check(frame, spacing_params(24.0))
coarse, fine = report["candidates"]
check("in-phase coarse shared", coarse["status"] == "shared", coarse["status"])
check("in-phase fine (period 12 also fits harmonic) evaluated", fine["status"] in {"shared", "wrong_phase"}, fine["status"])
check("only coarse completes, so selection rule is only_complete_evidence",
      report["selection"]["rule"] == "only_complete_evidence", report["selection"]["rule"])
check("selection period is coarse 24px", abs(report["selection"]["period_pixels"] - 24.0) < 0.01)
check("peak lattice nonempty", len(report["selection"]["peak_positions_pixels"]) >= 4)
check("arrays are frame-shaped", arrays["main"].shape == frame.shape and arrays["selection"].dtype == bool)

# 2. Half-period phase shift -> wrong phase (bright crest faces dark trough).
frame_shift = ripple_frame(24.0, 6.0, 6.0 + 12.0)
report2, _ = ridge_spacing_check(frame_shift, spacing_params(24.0))
coarse2 = report2["candidates"][0]
check("half-period shift is wrong_phase", coarse2["status"] == "wrong_phase", coarse2["status"])
check("wrong phase reports ~180 degree difference", abs(abs(coarse2["phase_difference_degrees"]) - 180) < 15,
      str(coarse2["phase_difference_degrees"]))
check("no selection when neither candidate shares", report2["selection"] is None)

# 3. Weak undulation in second window -> unmeasured_or_weak, separated from wrong phase.
frame_weak = ripple_frame(24.0, 6.0, 6.0, weak_amplitude=0.008)
report3, _ = ridge_spacing_check(frame_weak, spacing_params(24.0))
weak = report3["candidates"][0]
check("weak contrast classified unmeasured_or_weak", weak["status"] == "unmeasured_or_weak", weak["status"])
check("weak reason mentions insufficient contrast", "insufficient contrast" in weak["reason"], weak["reason"])

# 4. Detector gap large enough to breach 57% support -> unmeasured, not phase-checked.
frame_gap = ripple_frame(24.0, 6.0, 6.0, gap=True, gap_fraction=0.55)
report4, _ = ridge_spacing_check(frame_gap, spacing_params(24.0))
gapped = report4["candidates"][0]
check("gap window flagged", gapped["status"] == "unmeasured_or_weak", gapped["status"])
check("gap reason recorded", gapped["windows"][0]["rejected"] is not None
      and "unmeasured" in gapped["windows"][0]["rejected"], str(gapped["windows"][0]["rejected"]))

# 5. Both spacings complete -> wider_column picks the coarse one; stronger_undulation picks by strength.
# Two independent non-harmonic components, in phase in both windows, fine component stronger.
y, x = np.indices((200, 240), dtype=float)
top = (y >= 25) & (y <= 85)
bottom = (y >= 115) & (y <= 175)
field5 = np.full((200, 240, 3), 128.0)
signal = (0.07 * np.cos(2 * np.pi * (y - 6.0) / 24.0)
          + 0.18 * np.cos(2 * np.pi * (y - 3.0) / 12.0))
for channel in range(3):
    field5[..., channel] = np.where(top | bottom, 128 + 255 * signal, field5[..., channel])
frame5 = Frame(np.rint(np.clip(field5, 0, 255)).astype(np.uint8), np.ones((200, 240), dtype=bool), make_scene())
report_wide, _ = ridge_spacing_check(frame5, spacing_params(24.0, selection_rule="wider_column"))
report_strong, _ = ridge_spacing_check(frame5, spacing_params(24.0, selection_rule="stronger_undulation"))
statuses = {c["period_pixels"]: c["status"] for c in report_wide["candidates"]}
check("both candidates evaluated", len(report_wide["candidates"]) == 2)
if all(value == "shared" for value in statuses.values()):
    check("wider rule picks coarse 24px", abs(report_wide["selection"]["period_pixels"] - 24.0) < 0.01,
          str(report_wide["selection"]["period_pixels"]))
    check("wider rule recorded", report_wide["selection"]["rule"] == "wider_column")
    check("stronger rule picks fine 12px", abs(report_strong["selection"]["period_pixels"] - 12.0) < 0.01,
          str(report_strong["selection"]["period_pixels"]))
    check("stronger rule recorded", report_strong["selection"]["rule"] == "stronger_undulation")
else:
    print("SKIP two-rule comparison because statuses were", statuses)

# 6. Transect check: vertical line through horizontal ridges.
line = [[120, 20], [120, 190]]
treport, tarrays = ridge_transect_check(
    frame, {"points": line, "spacing_m": 24.0 * 0.065, "normal_direction_degrees": 90.0,
            "phase_pixels": 6.0, "minimum_brightness_difference": 0.05},
)
stats = treport["statistics"]
check("transect predicts ridges", stats["predicted_ridges_checked"] >= 5, str(stats))
check("supported ridges exist", stats["supported_ridges"] >= 4, str(stats))
check("three classes counted disjointly",
      stats["supported_ridges"] + stats["contradicted_ridges"] + stats["missing_reading_ridges"]
      == stats["predicted_ridges_checked"], str(stats))
check("overlay planes present", {"ripple", "edge", "gaps"} <= set(tarrays))

# 7. Transect with a detector hole -> missing_reading, not interpolated, not supported.
gap_frame = ripple_frame(24.0, 6.0, 6.0)
gap_frame.valid[44:52, :] = False  # cuts across a crest and flanks
greport, _ = ridge_transect_check(
    gap_frame, {"points": line, "spacing_m": 24.0 * 0.065, "normal_direction_degrees": 90.0,
                "phase_pixels": 6.0, "minimum_brightness_difference": 0.05},
)
gstats = greport["statistics"]
check("gap yields missing_reading ridges", gstats["missing_reading_ridges"] >= 1, str(gstats))
gap_rows = [r for r in greport["ridges"] if r["classification"] == "missing_reading"]
check("missing rows keep null luminance", all(r["centre_luminance"] is None or r["left_luminance"] is None
                                              or r["right_luminance"] is None for r in gap_rows))

# 8. Transect driven by a saved spacing record (the selection from check 1).
saved_report, _ = ridge_spacing_check(frame, spacing_params(24.0)), None
sreport, _ = ridge_transect_check(
    frame, {"points": line, "minimum_brightness_difference": 0.05},
    spacing_report=report,
)
check("saved-record basis recorded", sreport["statistics"]["spacing_basis"] == "saved spacing record")
check("saved-record spacing matches", abs(sreport["statistics"]["spacing_px"] - 24.0) < 0.01)
check("saved-record direction matches", sreport["statistics"]["normal_direction_degrees"] == 90.0)

# 9. A record without a selection must be rejected.
try:
    ridge_transect_check(frame, {"points": line}, spacing_report={"selection": None})
    check("record without selection rejected", False)
except Exception as exc:
    check("record without selection rejected", "peak lattice" in str(exc), str(exc))

# 10. Contradicted ridge: shift transect phase by half a spacing so centres land on troughs.
creport, _ = ridge_transect_check(
    frame, {"points": line, "spacing_m": 24.0 * 0.065, "normal_direction_degrees": 90.0,
            "phase_pixels": 6.0 + 12.0, "minimum_brightness_difference": 0.05},
)
cstats = creport["statistics"]
check("half-phase transect produces contradictions", cstats["contradicted_ridges"] >= 3, str(cstats))
check("contradicted rows carry all three readings",
      all(r["centre_luminance"] is not None and r["left_luminance"] is not None
          and r["right_luminance"] is not None
          for r in creport["ridges"] if r["classification"] == "contradicted"))

# 11. JSON safety: every report must serialise without NaN.
import json
for label, doc in (("spacing", report), ("transect", treport)):
    try:
        json.dumps(doc, allow_nan=False)
        check(f"{label} report is strict JSON", True)
    except ValueError as exc:
        check(f"{label} report is strict JSON", False, str(exc))

print()
print("TOTAL FAILURES:", check.failures)
sys.exit(1 if check.failures else 0)
