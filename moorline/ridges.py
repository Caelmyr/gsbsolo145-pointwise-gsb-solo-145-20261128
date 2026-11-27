"""Two-window beach ridge spacing checks and transect ridge verification.

The routine spacing and ground distance measurements stay unchanged. These
operations add a conservative cross-window phase check: two windows may only
share one ridge column when their measured bright/dark undulations are strong
enough in both windows and a single original-photo peak lattice fits both.

All coordinates stay on the original photo grid. The ridge normal direction is
an image-space angle measured like the existing surface ripple direction: the
normal points at ``direction`` degrees (0 = +x, 90 = +y) and a ridge crest is a
line of constant projected coordinate ``x*cos(a) + y*sin(a)``.
"""

from dataclasses import dataclass

import numpy as np

from .colour import luminance_from_frame
from .spatial import image_points, polygon_mask, polygon_vertices
from .values import InputError, finite_list, rounded, value_range


# ---------------------------------------------------------------------------
# Window profiles measured on the original photo grid
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WindowProfile:
    label: str
    box: list
    projection: np.ndarray
    values: np.ndarray
    selected_pixels: int
    measured_pixels: int
    direction_degrees: float
    period_pixels: float
    amplitude: float
    phase: float
    phase_error: float
    strength: float
    rejected: str | None


def _window_mask(payload, shape, label):
    points = polygon_vertices(payload, shape)
    mask = polygon_mask(points, shape)
    if not np.any(mask):
        raise InputError(f"{label} does not cover a pixel centre.")
    return points, mask


def _detrend_and_bin(field, valid, mask, direction):
    ys, xs = np.nonzero(mask & valid)
    if len(xs) < 24:
        raise InputError("Each ridge window needs at least 24 measured original pixels.")
    unit = np.array([np.cos(np.radians(direction)), np.sin(np.radians(direction))], dtype=float)
    projection = xs * unit[0] + ys * unit[1]
    levels = field[ys, xs].astype(float)
    design = np.column_stack([np.ones(len(levels)), projection - projection.mean()])
    coefficients, _, _, _ = np.linalg.lstsq(design, levels, rcond=None)
    residual = levels - (coefficients[0] + coefficients[1] * (projection - projection.mean()))
    order = np.argsort(projection)
    projection, residual = projection[order], residual[order]
    edges = np.floor(projection.min()) - 0.5 + np.arange(int(np.ceil(projection.max() - projection.min())) + 2)
    sums, _ = np.histogram(projection, bins=edges, weights=residual)
    counts, _ = np.histogram(projection, bins=edges)
    centres = (edges[:-1] + edges[1:]) / 2
    keep = counts > 0
    return centres[keep], sums[keep] / counts[keep], counts[keep]


def _fit_period(centres, values, counts, requested):
    spread = centres.max() - centres.min()
    if spread < 2.5 * requested:
        raise InputError(
            "A ridge window must span at least 2.5 candidate spacings "
            f"(about {2.5 * requested:.1f} px) along the ridge normal."
        )
    weights = np.sqrt(counts, dtype=float)
    columns = np.column_stack([
        np.ones_like(centres),
        np.cos(2 * np.pi * centres / requested),
        np.sin(2 * np.pi * centres / requested),
    ])
    weighted = columns * weights[:, None]
    beta, _, _, _ = np.linalg.lstsq(weighted, values * weights, rcond=None)
    fitted = columns @ beta
    residual = values - fitted
    scale = max(1e-8, float(np.average(residual**2, weights=counts)))
    precision = np.linalg.inv(weighted.T @ weighted)
    phase_error = float(np.sqrt(scale * (precision[1, 1] + precision[2, 2]) / 2))
    amplitude = float(np.hypot(beta[1], beta[2]))
    phase = float(np.arctan2(-beta[2], beta[1]) % (2 * np.pi))
    return amplitude, phase, phase_error


def _measure_window(field, valid, payload, shape, direction, period, minimum, label):
    _, mask = _window_mask(payload, shape, label)
    ys, xs = np.nonzero(mask)
    box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    selected = int(mask.sum())
    measured = int((mask & valid).sum())
    try:
        centres, values, counts = _detrend_and_bin(field, valid, mask, direction)
        amplitude, phase, phase_error = _fit_period(centres, values, counts, period)
    except InputError as exc:
        return WindowProfile(label, box, np.empty(0), np.empty(0), selected, measured,
                             direction, period, 0.0, 0.0, np.inf, 0.0, str(exc)), mask
    rejected = None
    if measured / max(1, selected) < 0.57:
        rejected = "unmeasured: the window has less than 57% measured support."
    elif 2.0 * amplitude < minimum:
        rejected = (
            f"insufficient contrast: measured undulation {2.0 * amplitude:.5f} "
            f"is below the minimum {minimum:g}."
        )
    return WindowProfile(
        label, box, centres, values, selected, measured, direction, period,
        amplitude, phase, phase_error, 2.0 * amplitude, rejected,
    ), mask


def _phase_lag(a, b):
    return float((b - a + np.pi) % (2 * np.pi) - np.pi)


def _peak_positions(period, phase, lo, hi):
    """Peak projected coordinates.

    The fitted window model is ``A*cos(2*pi*u/period + phase)``, so crests
    satisfy ``2*pi*u/period + phase = 2*pi*k`` and peak levels are
    ``u = -phase*period/(2*pi) + k*period``.
    """
    origin = -phase * period / (2 * np.pi)
    first = np.ceil((lo - origin) / period)
    last = np.floor((hi - origin) / period)
    order = np.arange(first, last + 1)
    if not len(order):
        return np.empty(0)
    return origin + order * period


# ---------------------------------------------------------------------------
# Two-window spacing check
# ---------------------------------------------------------------------------


def _window_row(profile, period_m):
    return {
        "window": profile.label,
        "box": profile.box,
        "direction_degrees": rounded(profile.direction_degrees, 2),
        "period_pixels": rounded(profile.period_pixels, 3),
        "period_m": period_m,
        "measured_undulation": rounded(profile.strength, 5),
        "minimum_undulation_met": profile.rejected is None or not profile.rejected.startswith("insufficient"),
        "phase_degrees": rounded(np.degrees(profile.phase), 2) if profile.measured_pixels else None,
        "measured_pixels": profile.measured_pixels,
        "selected_pixels": profile.selected_pixels,
        "support_fraction": rounded(profile.measured_pixels / max(1, profile.selected_pixels), 4),
        "rejected": profile.rejected,
    }


def _evaluate_candidate(field, valid, shape, windows, direction, period, minimum, tolerance, mm):
    profiles, masks = [], []
    for index, payload in enumerate(windows):
        profile, mask = _measure_window(
            field, valid, payload, shape, direction, period, minimum, f"Ridge window {index + 1}"
        )
        profiles.append(profile)
        masks.append(mask)
    first, second = profiles
    period_m = rounded(period * mm / 1000, 5)
    lag, lattice = None, None
    if first.rejected or second.rejected:
        status = "unmeasured_or_weak"
        shared = False
        reason = first.rejected or second.rejected
    else:
        lag = _phase_lag(first.phase, second.phase)
        if abs(lag) <= tolerance:
            status = "shared"
            shared = True
            # Inverse-variance combination of the two independently measured
            # phases into one lattice on the shared original-photo datum.
            weights = np.array([1.0 / max(first.phase_error, 1e-9) ** 2,
                                1.0 / max(second.phase_error, 1e-9) ** 2])
            combined_phase = np.angle(
                weights[0] * np.exp(1j * first.phase) + weights[1] * np.exp(1j * second.phase)
            ) % (2 * np.pi)
            lo = min(first.projection.min(), second.projection.min())
            hi = max(first.projection.max(), second.projection.max())
            lattice = _peak_positions(period, combined_phase, lo, hi)
            reason = "One original-photo peak lattice fits both windows within the phase tolerance."
        else:
            status = "wrong_phase"
            shared = False
            reason = (
                f"Window phases differ by {np.degrees(lag):.1f} degrees; bright crests in one window "
                "face dark troughs in the other, so they cannot be treated as one ridge column."
            )
    return {
        "period_pixels": rounded(period, 3),
        "period_m": period_m,
        "phase_tolerance_radians": rounded(tolerance, 4),
        "status": status,
        "shared_peak_column": bool(shared),
        "phase_difference_degrees": rounded(np.degrees(lag), 2) if lag is not None else None,
        "reason": reason,
        "windows": [_window_row(profile, period_m) for profile in profiles],
        "peak_positions_pixels": finite_list(lattice, 3) if lattice is not None else [],
        "combined_undulation": rounded(first.strength + second.strength, 5),
    }, masks


def ridge_spacing_check(frame, params):
    windows = params.get("windows")
    if not isinstance(windows, list) or len(windows) != 2:
        raise InputError("Provide exactly two ridge windows in the 'windows' parameter.")
    for window in windows:
        polygon_vertices(window, frame.shape)
    field, valid = luminance_from_frame(frame)
    direction = value_range(params.get("normal_direction_degrees", 90.0),
                            "Ridge normal direction (degrees)", 0.0, 180.0)
    coarse = value_range(params.get("coarse_spacing_px"), "Coarse candidate spacing (px)", 2.0, 600.0)
    fine = value_range(params.get("fine_spacing_px"), "Fine candidate spacing (px)", 2.0, 600.0)
    if fine >= coarse:
        raise InputError("The fine spacing must be smaller than the coarse spacing.")
    minimum = value_range(params.get("minimum_undulation", 0.05),
                          "Minimum measured bright/dark undulation", 0.001, 1.0)
    tolerance = value_range(params.get("phase_tolerance_radians", 0.35),
                            "Phase matching tolerance (radians)", 0.02, 1.5)
    mm = frame.metadata.mm_per_pixel
    candidates, window_masks = [], []
    for period in (coarse, fine):
        candidate, masks = _evaluate_candidate(
            field, valid, frame.shape, windows, direction, period, minimum, tolerance, mm
        )
        candidates.append(candidate)
        window_masks.extend(masks)
    complete = [item for item in candidates if item["status"] == "shared"]
    selected = None
    if complete:
        rule = params.get("selection_rule", "wider_column")
        if rule not in ("wider_column", "stronger_undulation"):
            raise InputError("The selection rule must be 'wider_column' or 'stronger_undulation'.")
        if len(complete) == 1:
            chosen = complete[0]
            rule = "only_complete_evidence"
        elif rule == "wider_column":
            chosen = max(complete, key=lambda item: item["period_pixels"])
        else:
            chosen = max(complete, key=lambda item: item["combined_undulation"])
        selected = {
            "rule": rule,
            "period_pixels": chosen["period_pixels"],
            "period_m": chosen["period_m"],
            "normal_direction_degrees": rounded(direction, 2),
            "peak_positions_pixels": chosen["peak_positions_pixels"],
            "combined_undulation": chosen["combined_undulation"],
        }
    statuses = [item["status"] for item in candidates]
    selection_mask = window_masks[0] | window_masks[1]
    return {
        "title": "Two-window ridge spacing check",
        "annotation": [window if isinstance(window, list) else [] for window in windows],
        "statistics": {
            "candidate_spacings": len(candidates),
            "shared_columns": int(sum(item["shared_peak_column"] for item in candidates)),
            "unmeasured_or_weak": int(sum(status == "unmeasured_or_weak" for status in statuses)),
            "wrong_phase": int(sum(status == "wrong_phase" for status in statuses)),
            "minimum_undulation": minimum,
            "phase_tolerance_radians": tolerance,
            "normal_direction_degrees": rounded(direction, 2),
            "selected_period_pixels": selected["period_pixels"] if selected else None,
            "selected_period_m": selected["period_m"] if selected else None,
        },
        "candidates": candidates,
        "selection": selected,
        "legend": (
            "Each candidate is tested on the measured bright/dark undulation of both windows. "
            "Unmeasured or too-weak windows and out-of-phase windows are reported separately. "
            "The saved selection records one spacing and one original-photo peak lattice."
        ),
    }, {"main": field, "support": valid, "selection": selection_mask}


# ---------------------------------------------------------------------------
# Transect ridge verification against a saved spacing record
# ---------------------------------------------------------------------------


def _nearest_pixel(field, valid, point):
    height, width = field.shape
    col = int(np.rint(point[0]))
    row = int(np.rint(point[1]))
    if not (0 <= col < width and 0 <= row < height and valid[row, col]):
        return None, col, row
    return float(field[row, col]), col, row


def _resolve_spacing(params, spacing_report):
    if spacing_report is not None:
        chosen = spacing_report.get("selection")
        if not isinstance(chosen, dict) or not chosen.get("peak_positions_pixels"):
            raise InputError("The referenced spacing record has no saved shared peak lattice to verify against.")
        direction = chosen.get("normal_direction_degrees")
        peaks = [float(item) for item in chosen["peak_positions_pixels"]]
        spacing_px = float(chosen["period_pixels"])
        if spacing_px <= 0 or len(peaks) < 2 or direction is None:
            raise InputError("The referenced spacing record is incomplete.")
        return spacing_px, float(direction), peaks, "saved spacing record"
    spacing_m = value_range(params.get("spacing_m"), "Ridge spacing (m)", 0.002, 5000.0)
    direction = value_range(params.get("normal_direction_degrees", 90.0),
                            "Ridge normal direction (degrees)", 0.0, 180.0)
    phase_px = value_range(params.get("phase_pixels", 0.0),
                           "Reference peak position (px along normal)", -5000.0, 5000.0)
    return spacing_m, direction, phase_px, "manual parameters"


def _transect_geometry(points):
    """Collapse the drawn trace to its chord; ridges are predicted on that line."""
    start = points[0]
    end = points[-1]
    chord = end - start
    total = float(np.linalg.norm(chord))
    if total < 1e-6:
        raise InputError("A ridge transect needs distinct endpoints.")
    tangent = chord / total
    return start, end, tangent, total


def _point_at(start, tangent, distance):
    return start + tangent * distance


def ridge_transect_check(frame, params, spacing_report=None):
    points = image_points(params.get("points"), frame.shape, "Ridge transect points", 2, 27)
    mm = frame.metadata.mm_per_pixel
    unit = mm / 1000.0
    minimum = value_range(params.get("minimum_brightness_difference", 0.05),
                          "Minimum brightness difference", 0.001, 1.0)
    spacing_m, direction, lattice_info, basis = _resolve_spacing(params, spacing_report)
    if basis == "saved spacing record":
        spacing_px = spacing_m
        spacing_metres = spacing_px * unit
        peaks = lattice_info
    else:
        spacing_px = spacing_m / unit
        spacing_metres = spacing_m
        peaks = [float(lattice_info)]
    half = spacing_px / 4.0
    field, valid = luminance_from_frame(frame)
    start, end, tangent, total_px = _transect_geometry(points)
    normal_unit = np.array([np.cos(np.radians(direction)), np.sin(np.radians(direction))], dtype=float)
    parallel = abs(float(tangent @ normal_unit))
    if parallel < 1e-6:
        raise InputError("The ridge transect runs parallel to the ridge crests and cannot cross them.")
    start_level = float(start @ normal_unit)
    end_level = float(end @ normal_unit)
    lo, hi = sorted((start_level, end_level))
    if basis == "saved spacing record":
        targets = np.array(peaks, dtype=float)
        targets = targets[(targets >= lo - half) & (targets <= hi + half)]
    else:
        # phase_pixels is itself an absolute crest projection level; build the
        # full lattice from that datum, then keep levels crossing this line.
        targets = _peak_positions(
            spacing_px, (-2 * np.pi * peaks[0] / spacing_px) % (2 * np.pi),
            lo - half, hi + half,
        )
    supported_mask = np.zeros(frame.shape, dtype=bool)
    contradicted_mask = np.zeros(frame.shape, dtype=bool)
    missing_mask = np.zeros(frame.shape, dtype=bool)
    rows = []
    for level in targets:
        # Analytical intersection of the crest line (normal projection = level)
        # with the transect chord.
        distance_px = (level - start_level) / parallel
        centre = _point_at(start, tangent, distance_px)
        left_point = centre - normal_unit * half
        right_point = centre + normal_unit * half
        left_distance = distance_px - half * parallel
        right_distance = distance_px + half * parallel
        inside = (0.0 <= distance_px <= total_px and 0.0 <= left_distance <= total_px
                  and 0.0 <= right_distance <= total_px)
        centre_value, cx, cy = _nearest_pixel(field, valid, centre)
        left_value, lx, ly = _nearest_pixel(field, valid, left_point)
        right_value, rx, ry = _nearest_pixel(field, valid, right_point)
        row = {
            "peak_level_px": rounded(float(level), 3),
            "transect_offset_m": rounded(distance_px * unit, 4),
            "centre_pixel": [cx, cy],
            "left_flank_pixel": [lx, ly],
            "right_flank_pixel": [rx, ry],
            "centre_luminance": rounded(centre_value, 5) if centre_value is not None else None,
            "left_luminance": rounded(left_value, 5) if left_value is not None else None,
            "right_luminance": rounded(right_value, 5) if right_value is not None else None,
            "inside_transect": bool(inside),
        }
        if not inside:
            row["classification"] = "outside_transect"
            row["reason"] = "A flank or centre reading falls outside the sampled line; the ridge is not checked."
        elif centre_value is None or left_value is None or right_value is None:
            row["classification"] = "missing_reading"
            row["reason"] = "At least one of the three original pixels is unmeasured; missing readings are not interpolated."
            if 0 <= cy < frame.shape[0] and 0 <= cx < frame.shape[1]:
                missing_mask[cy, cx] = True
        else:
            left_drop = centre_value - left_value
            right_drop = centre_value - right_value
            row["centre_minus_left"] = rounded(left_drop, 5)
            row["centre_minus_right"] = rounded(right_drop, 5)
            if left_drop >= minimum and right_drop >= minimum:
                row["classification"] = "supported"
                row["reason"] = "The centre pixel is brighter than both quarter-spacing flanks by at least the minimum."
                supported_mask[cy, cx] = True
            else:
                row["classification"] = "contradicted"
                row["reason"] = "All three pixels were measured but the brightness pattern does not support a ridge."
                contradicted_mask[cy, cx] = True
        rows.append(row)
    checked = [row for row in rows if row["inside_transect"]]
    return {
        "title": "Ridge transect verification",
        "annotation": points.tolist(),
        "statistics": {
            "spacing_m": rounded(spacing_metres, 5),
            "spacing_px": rounded(spacing_px, 3),
            "normal_direction_degrees": rounded(direction, 2),
            "minimum_brightness_difference": minimum,
            "spacing_basis": basis,
            "predicted_ridges_checked": len(checked),
            "supported_ridges": sum(row["classification"] == "supported" for row in checked),
            "contradicted_ridges": sum(row["classification"] == "contradicted" for row in checked),
            "missing_reading_ridges": sum(row["classification"] == "missing_reading" for row in checked),
            "outside_transect_ridges": sum(row["classification"] == "outside_transect" for row in rows),
        },
        "ridges": rows,
        "legend": (
            "Ridges are predicted from the saved spacing and peak lattice on the original photo coordinate grid. "
            "Only ridges whose centre and both quarter-spacing flanks fall inside the line are checked; "
            "unmeasured pixels are reported separately and never interpolated into a confirmation."
        ),
    }, {
        "main": field, "support": valid,
        "ripple": supported_mask, "edge": contradicted_mask, "gaps": missing_mask,
    }
