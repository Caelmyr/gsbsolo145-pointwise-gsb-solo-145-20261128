"""Ground-distance profiles and manual water-to-land change inspection."""

import numpy as np

from .colour import wavelength_indices
from .spatial import along_line, image_points, sample
from .values import InputError, finite_list, integer, rounded, value_range


def evidence_plane(frame):
    indices = wavelength_indices(frame.rgb)
    # Brown exposed mud typically has a higher red-to-blue relation.
    # The shape cue is relative; a user still reviews the geophysical meaning.
    return indices["blue"] - 0.2 * indices["brightness"]


def _offsets(radius_px):
    if radius_px < 0.1:
        return np.array([0.0])
    count = min(25, 2 * int(np.ceil(radius_px)) + 1)
    return np.linspace(-radius_px, radius_px, count)


def measured_strip(frame, plane, trajectory, half_px, minimum):
    offsets = _offsets(half_px)
    tangents = trajectory.tangents
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
    locations = trajectory.pixels[:, None, :] + offsets[None, :, None] * normals[:, None, :]
    values, interpolation = sample(plane, frame.valid, locations, 0.98)
    valid = np.isfinite(values)
    counts = np.count_nonzero(valid, axis=1)
    weights = valid * interpolation
    sums = np.sum(weights, axis=1)
    result = np.divide(
        np.sum(np.where(valid, values, 0) * weights, axis=1), sums,
        out=np.full(len(sums), np.nan), where=sums > 0,
    )
    share = counts / len(offsets)
    return np.where(share >= minimum, result, np.nan), share


def _ranges(selected):
    edges = np.diff(np.pad(selected.astype(np.int8), 1))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)


def crossing_options(values, minimum_strength, station, evidence_threshold):
    results = []
    finite = np.isfinite(values)
    for j, (a, b) in enumerate(zip(values[:-1], values[1:], strict=True)):
        if not (finite[j] and finite[j + 1]):
            continue
        if (a <= evidence_threshold) == (b <= evidence_threshold):
            continue
        signed = b - a
        if abs(signed) < minimum_strength:
            continue
        relative = (evidence_threshold - a) / signed
        xy = (1 - relative) * station.pixels[j] + relative * station.pixels[j + 1]
        distance = (1 - relative) * station.distances[j] + relative * station.distances[j + 1]
        results.append({
            "offset_m": rounded(distance / 1000, 4), "pixel": finite_list(xy, 3), "rank": len(results) + 1,
            "separation": rounded(abs(signed), 5), "direction": "toward water" if signed > 0 else "toward land",
            "before": rounded(a, 5), "after": rounded(b, 5),
            "before_index": j, "after_index": j + 1,
        })
    return results


def _suggested(frame):
    height, width = frame.shape
    return [[width * 0.22, height * .14], [width * .70, height * .87]]


def sampled_params(frame, params):
    coordinates = image_points(params.get("points") or _suggested(frame), frame.shape, "Transect points", 2, 32)
    mm = frame.metadata.mm_per_pixel
    spacing = value_range(params.get("spacing_m", mm / 1000), "Station spacing (m)", 0.002, 700)
    half = value_range(params.get("half_width_m", .12), "Half-width (m)", 0, 200)
    coverage = value_range(params.get("minimum_support", .8), "Minimum observed support", .25, 1)
    geom = along_line(coordinates, spacing * 1000 / mm, mm)
    return coordinates, geom, half * 1000 / mm, coverage 


def transect(frame, params):
    vertices, station, half, required = sampled_params(frame, params)
    cue = evidence_plane(frame)
    values, share = measured_strip(frame, cue, station, half, required)
    limit = value_range(params.get("water_threshold", .02), "Relative water-colour threshold", -1, 1)
    minimum = value_range(params.get("min_change", .019), "Minimum crossing contrast", .002, .8)
    transitions = crossing_options(values, minimum, station, limit)
    span = [
        {"start_m": rounded(station.distances[a] / 1000, 4), "finish_m": rounded(station.distances[b - 1] / 1000, 4)}
        for a,b in _ranges(~np.isfinite(values))
    ]
    shoreline = np.zeros(frame.shape, dtype=bool)
    for crossing in transitions:
        x, y = np.rint(crossing["pixel"]).astype(int)
        if 0 <= y < frame.shape[0] and 0 <= x < frame.shape[1]:
            shoreline[y, x] = True
    return {
        "title": "Cross-shore profile",
        "annotation": vertices.tolist(),
        "statistics": {
            "length_m": rounded(station.length / 1000, 4), "measured_stations": int(np.isfinite(values).sum()),
            "stations": len(values), "colour_crossings": len(transitions), "water_colour_cutoff": limit,
        },
        "profile": {
            "offset_m": finite_list(station.distances / 1000, 4), "water_colour": finite_list(values, 5),
            "observed_fraction": finite_list(share, 4), "image_x": finite_list(station.pixels[:, 0], 4),
            "image_y": finite_list(station.pixels[:, 1], 4), "segment": station.segment.tolist(),
        },
        "crossings": transitions, "unmeasured_spans": span,
        "legend": "A colour crossing is a cue based on adjacent measured stations; it does not on its own establish a waterline.",
    }, {"main": np.where(frame.valid, cue, np.nan), "support": frame.valid, "edge": shoreline}


def shoreline_difference(first, second, params):
    vertices, station, half, required = sampled_params(first, params)
    dx = value_range(params.get("second_shift_x", 0), "Second image shift x", -1000, 1000)
    dy = value_range(params.get("second_shift_y", 0), "Second image shift y", -1000, 1000)
    scale = first.metadata.mm_per_pixel
    if abs(second.metadata.mm_per_pixel / scale - 1) > .02:
        raise InputError("Use orthophotos with equivalent ground sampling for this distance check.")
    from .spatial import LineSamples
    second_view = LineSamples(station.pixels - [dx, dy], station.tangents, station.distances, station.segment, station.length)
    cue_a, cue_b = evidence_plane(first), evidence_plane(second)
    old, old_share = measured_strip(first, cue_a, station, half, required)
    new, new_share = measured_strip(second, cue_b, second_view, half, required)
    threshold = value_range(params.get("water_threshold", .02), "Water-colour limit", -1, 1)
    contrast = value_range(params.get("min_change", .019), "Minimum crossing contrast", .002, .8)
    skips = integer(params.get("minimum_stations", 3), "Minimum paired stations", 2, 3500)
    old_hits = crossing_options(old, contrast, station, threshold)
    new_hits = crossing_options(new, contrast, station, threshold)
    same = np.isfinite(old) & np.isfinite(new)
    keep = same.sum() >= skips and bool(old_hits and new_hits)
    a = old_hits[0]["offset_m"] if old_hits else None
    b = new_hits[0]["offset_m"] if new_hits else None
    no_cross = "Either source is missing the requested crossing or sufficient shared transect evidence."
    return {
        "title": "Compare shore transects", "annotation": vertices.tolist(),
        "statistics": {
            "common_measured_stations": int(same.sum()), "requested_stations": len(same),
            "first_crossing_m": a, "second_crossing_m": b,
            "apparent_change_m": rounded(b-a, 4) if keep else None,
        },
        "profile": {
            "offset_m": finite_list(station.distances / 1000, 4), "reference_water_colour": finite_list(old, 5),
            "second_water_colour": finite_list(new, 5), "reference_support": finite_list(old_share, 4),
            "second_support": finite_list(new_share, 4),
        },
        "first_crossings": old_hits, "second_crossings": new_hits,
        "decision": {"usable": bool(keep), "reason": "The first visible crossings can be compared." if keep else no_cross},
        "legend": "Reported change is the distance between observed colour cue crossings along the selected trace.",
    }, {"main": np.where(first.valid, cue_a, np.nan), "support": first.valid}


def shore_pin(frame, params):
    from .colour import inspect_point
    reading = inspect_point(frame, params.get("x"), params.get("y"), params.get("radius", 1))
    plane = evidence_plane(frame)
    if not reading["valid"]:
        raise InputError("This shore check has no measured samples within its aperture.")
    col, row = int(reading["x"]), int(reading["y"])
    value = plane[row, col] if frame.valid[row, col] else np.nan
    cutoff = value_range(params.get("threshold", .02), "Water-colour threshold", -1, 1)
    return {
        "title": "Ground material point check",
        "geometry": [[col, row]], "statistics": {"measured": reading["valid"], "pixel_colour": rounded(value, 5),
            "sense": "water-like" if value > cutoff else "land-like" if np.isfinite(value) else "centre unmeasured"},
        "source": reading,
    }, {"main": np.where(frame.valid, plane, np.nan), "support": frame.valid}
