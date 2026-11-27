"""Matching one physical shoreline across parallel cross-shore transects.

Spray, foam and wet sand create several water-to-land colour crossings on a
single profile.  These routines only chain crossings whose flanking stations
are both measured, and only accept a chain when the along-transect shoreline
distances of neighbouring transects agree within a user-supplied tolerance.
The strongest crossing on each transect is never force-joined to the others.
"""

from dataclasses import dataclass

import numpy as np

from .spatial import LineSamples, along_line, image_points
from .transects import crossing_options, evidence_plane, measured_strip
from .values import InputError, finite_list, rounded, value_range


TRANSECT_COUNT = 3
CHAIN_LIMIT = 500


@dataclass(frozen=True)
class TransectLine:
    vertices: np.ndarray
    station: LineSamples
    half_px: float
    support: float


def _profile_params(frame, params):
    mm = frame.metadata.mm_per_pixel
    spacing = value_range(params.get("spacing_m", mm / 1000), "Station spacing (m)", 0.002, 700)
    half = value_range(params.get("half_width_m", .12), "Half-width (m)", 0, 200)
    coverage = value_range(params.get("minimum_support", .8), "Minimum observed support", .25, 1)
    limit = value_range(params.get("water_threshold", .02), "Relative water-colour threshold", -1, 1)
    contrast = value_range(params.get("min_change", .019), "Minimum crossing contrast", .002, .8)
    return spacing, half, coverage, limit, contrast


def _three_lines(frame, params):
    points = image_points(params.get("points"), frame.shape, "Transect points", 6, 6)
    lines = [points[2 * index:2 * index + 2] for index in range(TRANSECT_COUNT)]
    spacing, half_m, coverage, _, _ = _profile_params(frame, params)
    mm = frame.metadata.mm_per_pixel
    half_px = half_m * 1000 / mm
    parsed = []
    directions = []
    for vertices in lines:
        station = along_line(vertices, spacing * 1000 / mm, mm)
        parsed.append(TransectLine(vertices, station, half_px, coverage))
        directions.append(station.tangents[0])
    for index in range(1, TRANSECT_COUNT):
        agreement = float(np.dot(directions[index - 1], directions[index]))
        if agreement < 0.995:
            raise InputError("The three transects must be parallel and share the same sea-to-land direction.")
    # Starts lie on one baseline: the perpendicular spread of the three
    # baselines around their best-fit line is reported, not silently corrected.
    starts = np.asarray([line.vertices[0] for line in parsed])
    centroid = starts.mean(axis=0)
    spread = starts - centroid
    _, singular, _ = np.linalg.svd(spread, full_matrices=False)
    baseline_deviation_px = float(singular[-1]) if len(singular) > 1 else 0.0
    return parsed, baseline_deviation_px * mm / 1000


def _local_gradient(values, crossing):
    a = values[crossing["before_index"]]
    b = values[crossing["after_index"]]
    if not (np.isfinite(a) and np.isfinite(b)):
        return None
    return rounded(abs(b - a), 5)


def _profiles(frame, lines, limit, contrast):
    plane = evidence_plane(frame)
    measured = []
    for line in lines:
        values, share = measured_strip(frame, plane, line.station, line.half_px, line.support)
        options = crossing_options(values, contrast, line.station, limit)
        for crossing in options:
            crossing["gradient"] = _local_gradient(values, crossing)
        measured.append({"values": values, "share": share, "crossings": options})
    return plane, measured


def _feasible_chains(candidates, tolerance_m):
    chains = [[(0, index)] for index in range(len(candidates[0]))]
    for transect in range(1, TRANSECT_COUNT):
        extended = []
        for chain in chains:
            previous = candidates[transect - 1][chain[-1][1]]["offset_m"]
            for index, crossing in enumerate(candidates[transect]):
                if abs(crossing["offset_m"] - previous) <= tolerance_m:
                    extended.append([*chain, (transect, index)])
        chains = extended
        if not chains:
            break
        if len(chains) > CHAIN_LIMIT:
            raise InputError("Too many crossing combinations; tighten the contrast or the distance tolerance.")
    return chains


def _chain_summary(chain_id, chain, candidates):
    offsets = [candidates[transect][index]["offset_m"] for transect, index in chain]
    pair_gaps = [round(abs(offsets[k] - offsets[k - 1]), 4) for k in range(1, len(offsets))]
    gradients = [candidates[transect][index].get("gradient") for transect, index in chain]
    finite_gradients = [item for item in gradients if item is not None]
    mean_gradient = rounded(float(np.mean(finite_gradients)), 5) if finite_gradients else None
    return {
        "chain_id": chain_id,
        "crossing_ranks": [candidates[transect][index]["rank"] for transect, index in chain],
        "offset_m": offsets,
        "max_pair_difference_m": rounded(max(pair_gaps), 4),
        "pair_differences_m": pair_gaps,
        "mean_transition_gradient": mean_gradient,
    }


def _public_crossing(crossing, line, feasible_ranks):
    return {
        "rank": crossing["rank"], "transect": crossing.get("transect"),
        "offset_m": crossing["offset_m"], "pixel": crossing["pixel"],
        "separation": crossing["separation"], "direction": crossing["direction"],
        "gradient": crossing.get("gradient"), "feasible": crossing["rank"] in feasible_ranks,
        "pixel_position": finite_list(line.station.pixels[crossing["before_index"]], 2),
    }


def shoreline_match(frame, params):
    lines, baseline_deviation_m = _three_lines(frame, params)
    _, _, _, limit, contrast = _profile_params(frame, params)
    tolerance = value_range(params.get("match_tolerance_m", .35), "Shoreline distance tolerance (m)", 0.001, 500)
    plane, measured = _profiles(frame, lines, limit, contrast)

    candidates = []
    for transect, record in enumerate(measured):
        options = record["crossings"]
        for crossing in options:
            crossing["transect"] = transect + 1
        if not options:
            raise InputError(f"Transect {transect + 1} has no measured water-to-land crossing to match.")
        candidates.append(options)

    raw_chains = _feasible_chains(candidates, tolerance)
    if not raw_chains:
        raise InputError(
            "No shoreline chain stays within the tolerance using only measured water-to-land crossings; "
            "do not force the strongest crossings together."
        )
    chains = [_chain_summary(index + 1, chain, candidates) for index, chain in enumerate(raw_chains)]

    chosen_id = params.get("chain_id")
    if chosen_id is not None:
        chosen_id = int(value_range(chosen_id, "Saved shoreline chain", 1, len(chains)))
        if not any(chain["chain_id"] == chosen_id for chain in chains):
            raise InputError("Select one of the feasible shoreline chains returned by this measurement.")
    else:
        # Default suggestion: tightest distance agreement, then the clearest
        # colour transition; never simply the strongest individual crossing.
        chosen_id = sorted(
            chains,
            key=lambda chain: (chain["max_pair_difference_m"], -(chain["mean_transition_gradient"] or 0), chain["chain_id"]),
        )[0]["chain_id"]

    selected = next(chain for chain, summary in zip(raw_chains, chains, strict=True) if summary["chain_id"] == chosen_id)
    feasible_ranks = {
        transect + 1: {candidates[transect][index]["rank"] for chain in raw_chains for t, index in chain if t == transect}
        for transect in range(TRANSECT_COUNT)
    }

    shape = frame.shape
    candidate_mask = np.zeros(shape, dtype=bool)
    selected_mask = np.zeros(shape, dtype=bool)
    for transect, index in selected:
        x, y = np.rint(candidates[transect][index]["pixel"]).astype(int)
        if 0 <= y < shape[0] and 0 <= x < shape[1]:
            selected_mask[y, x] = True
    for transect, options in enumerate(candidates):
        for crossing in options:
            x, y = np.rint(crossing["pixel"]).astype(int)
            if 0 <= y < shape[0] and 0 <= x < shape[1]:
                candidate_mask[y, x] = True

    reports = []
    for transect, (line, record) in enumerate(zip(lines, measured, strict=True)):
        reports.append({
            "transect": transect + 1,
            "start_pixel": finite_list(line.vertices[0], 2),
            "finish_pixel": finite_list(line.vertices[1], 2),
            "length_m": rounded(line.station.length / 1000, 4),
            "measured_stations": int(np.isfinite(record["values"]).sum()),
            "stations": len(record["values"]),
            "profile": {
                "offset_m": finite_list(line.station.distances / 1000, 4),
                "water_colour": finite_list(record["values"], 5),
                "observed_fraction": finite_list(record["share"], 4),
            },
            "crossings": [_public_crossing(crossing, line, feasible_ranks[transect + 1]) for crossing in record["crossings"]],
            "selected_rank": candidates[transect][selected[transect][1]]["rank"],
        })

    return {
        "title": "Shoreline transect match",
        "annotation": np.vstack([line.vertices for line in lines]).tolist(),
        "statistics": {
            "transects": TRANSECT_COUNT,
            "match_tolerance_m": tolerance,
            "feasible_chains": len(chains),
            "saved_chain_id": chosen_id,
            "baseline_start_spread_m": rounded(baseline_deviation_m, 4),
            "saved_max_pair_difference_m": next(item["max_pair_difference_m"] for item in chains if item["chain_id"] == chosen_id),
            "water_colour_cutoff": limit,
            "minimum_crossing_contrast": contrast,
        },
        "transects": reports,
        "chains": chains,
        "selected_chain": next(item for item in chains if item["chain_id"] == chosen_id),
        "legend": (
            "Every joined crossing has measured stations on both sides. A chain is accepted only when "
            "neighbouring shoreline distances differ by at most the tolerance; review the alternative chains "
            "before saving."
        ),
    }, {
        "main": np.where(frame.valid, plane, np.nan),
        "support": frame.valid,
        "candidate": candidate_mask,
        "shoreline": selected_mask,
    }


def _reconstruct_lines(store, shoreline_result):
    annotation = shoreline_result.report.get("annotation")
    if (
        shoreline_result.operation != "shore-match"
        or not isinstance(annotation, list)
        or len(annotation) != 2 * TRANSECT_COUNT
    ):
        raise InputError("Choose a saved Shoreline transect match as the previous shoreline.")
    params = shoreline_result.params
    frame = store.load_frame(store.find_capture(shoreline_result.captures[0]))
    spacing, half_m, coverage, _, _ = _profile_params(frame, params)
    mm = frame.metadata.mm_per_pixel
    points = np.asarray(annotation, dtype=float)
    lines = []
    for index in range(TRANSECT_COUNT):
        vertices = points[2 * index:2 * index + 2]
        station = along_line(vertices, spacing * 1000 / mm, mm)
        lines.append(TransectLine(vertices, station, half_m * 1000 / mm, coverage))
    return frame, lines, params


def repeat_shoreline_check(store, workspace_id, first, second, params):
    prior_id = params.get("prior_shoreline_result")
    if not isinstance(prior_id, str) or not prior_id:
        raise InputError("Select the saved Shoreline transect match from the previous photograph.")
    previous = store.find_result(prior_id)
    if previous.workspace_id != workspace_id:
        raise InputError("The previous shoreline match must belong to this survey.")
    store.verify_result_sources(previous)
    if previous.captures[0] not in params.get("_source_ids", []):
        raise InputError("Open the capture used by the saved Shoreline transect match as the first capture.")

    old_frame, lines, old_params = _reconstruct_lines(store, previous)
    if old_frame.shape != first.shape:
        raise InputError("The repeat photograph must share the previous image grid after alignment.")
    scale = first.metadata.mm_per_pixel
    if abs(second.metadata.mm_per_pixel / scale - 1) > .02:
        raise InputError("Use orthophotos with equivalent ground sampling for this distance check.")
    dx = value_range(params.get("second_shift_x", 0), "Second image shift x", -1000, 1000)
    dy = value_range(params.get("second_shift_y", 0), "Second image shift y", -1000, 1000)

    limit = value_range(params.get("water_threshold", old_params.get("water_threshold", .02)),
                        "Water-colour limit", -1, 1)
    contrast = value_range(params.get("min_change", old_params.get("min_change", .019)),
                           "Minimum crossing contrast", .002, .8)
    minimum_change = value_range(params.get("minimum_change_distance_m", .25),
                                 "Minimum change distance (m)", 0.001, 500)
    transect_number = int(value_range(params.get("transect_number", 1), "Transect number", 1, TRANSECT_COUNT)) - 1
    new_rank = params.get("new_crossing_rank")
    if new_rank is not None:
        new_rank = int(value_range(new_rank, "Repeat photograph crossing rank", 1, 10000))

    cue_old, cue_new = evidence_plane(first), evidence_plane(second)
    line = lines[transect_number]
    shifted = LineSamples(
        line.station.pixels - [dx, dy], line.station.tangents,
        line.station.distances, line.station.segment, line.station.length,
    )
    old_values, old_share = measured_strip(first, cue_old, line.station, line.half_px, line.support)
    new_values, new_share = measured_strip(second, cue_new, shifted, line.half_px, line.support)
    old_options = crossing_options(old_values, contrast, line.station, limit)
    new_options = crossing_options(new_values, contrast, line.station, limit)
    for crossing in new_options:
        crossing["gradient"] = _local_gradient(new_values, crossing)

    feasible_ranks = {
        row["transect"]: {item["rank"] for item in row["crossings"] if item["feasible"]}
        for row in previous.report.get("transects", [])
    }
    allowed = feasible_ranks.get(transect_number + 1, set())
    if not allowed:
        raise InputError("The saved shoreline match records no still-feasible crossing for this transect.")
    old_viable = [item for item in old_options if item["rank"] in allowed]
    if not old_viable:
        raise InputError("None of the saved feasible crossings remain measurable on the previous photograph.")

    selected_new = None
    if new_rank is not None:
        selected_new = next((item for item in new_options if item["rank"] == new_rank), None)
        if selected_new is None:
            raise InputError("Choose a measured water-to-land crossing reported for the repeat photograph.")

    decision = "to be confirmed"
    reason = "Select a measured crossing from the repeat photograph to record the change."
    if not new_options:
        reason = "The repeat photograph has no measured water-to-land crossing on this transect."
    comparisons = []
    if selected_new is not None:
        directions = set()
        all_beyond = True
        for old in old_viable:
            delta = round(selected_new["offset_m"] - old["offset_m"], 4)
            beyond = abs(delta) > minimum_change
            all_beyond &= beyond
            if beyond:
                directions.add("toward land" if delta > 0 else "toward sea")
            comparisons.append({
                "old_rank": old["rank"], "old_offset_m": old["offset_m"],
                "new_rank": selected_new["rank"], "new_offset_m": selected_new["offset_m"],
                "change_m": delta, "exceeds_minimum_distance": bool(beyond),
                "direction": "toward land" if delta > 0 else "toward sea",
            })
        if not all_beyond:
            decision, reason = (
                "to be confirmed",
                "At least one still-feasible previous crossing is within the minimum change distance.",
            )
        elif len(directions) > 1:
            decision, reason = "to be confirmed", "The still-feasible previous crossings indicate opposite movement directions."
        else:
            decision = next(iter(directions))
            reason = "Every still-feasible previous crossing moves the same way by more than the minimum distance."

    edge = np.zeros(first.shape, dtype=bool)
    reference = np.zeros(first.shape, dtype=bool)
    conflict = np.zeros(first.shape, dtype=bool)
    for crossing in old_viable:
        x, y = np.rint(crossing["pixel"]).astype(int)
        if 0 <= y < first.shape[0] and 0 <= x < first.shape[1]:
            reference[y, x] = True
    if selected_new is not None:
        x, y = np.rint(selected_new["pixel"]).astype(int)
        if 0 <= y < first.shape[0] and 0 <= x < first.shape[1]:
            edge[y, x] = True
    if decision == "to be confirmed" and selected_new is not None:
        conflict = edge.copy()

    return {
        "title": "Repeat shoreline check",
        "annotation": line.vertices.tolist(),
        "statistics": {
            "transect_number": transect_number + 1,
            "minimum_change_distance_m": minimum_change,
            "previous_viable_crossings": len(old_viable),
            "repeat_measured_crossings": len(new_options),
            "selected_repeat_rank": None if selected_new is None else selected_new["rank"],
            "decision": decision,
        },
        "decision": {"usable": decision != "to be confirmed", "direction": decision, "reason": reason},
        "profile": {
            "offset_m": finite_list(line.station.distances / 1000, 4),
            "reference_water_colour": finite_list(old_values, 5),
            "second_water_colour": finite_list(new_values, 5),
            "reference_support": finite_list(old_share, 4),
            "second_support": finite_list(new_share, 4),
        },
        "previous_crossings": [
            {"rank": item["rank"], "offset_m": item["offset_m"], "direction": item["direction"],
             "separation": item["separation"], "feasible_in_saved_match": item["rank"] in allowed}
            for item in old_options
        ],
        "new_crossings": [
            {"rank": item["rank"], "offset_m": item["offset_m"], "direction": item["direction"],
             "separation": item["separation"], "gradient": item.get("gradient"), "pixel": item["pixel"]}
            for item in new_options
        ],
        "comparisons": comparisons,
        "legend": (
            "A landward or seaward call needs every still-feasible crossing of the saved shoreline to move in "
            "one direction by more than the minimum change distance. Opposite signs, small moves and missing "
            "repeat crossings stay to be confirmed."
        ),
    }, {
        "main": np.where(first.valid, cue_old, np.nan),
        "support": first.valid,
        "edge": edge,
        "reference": reference,
        "conflict": conflict,
    }
