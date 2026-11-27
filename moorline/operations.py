"""Workbench operation metadata, dispatch and numerical reproduction."""

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from . import colour, colour_change, cover, contours, ground_grid, inlets, intertidal, lineaments, mosaic, native_check, objects, optical_quality, quality, reflectance, registration, render, ridges, routes, scale, texture, transects, vegetation
from .store import hash_data, json_text
from .values import InputError, mapping, record_id, sequence


@dataclass(frozen=True)
class Operation:
    title: str
    group: str
    minimum: int
    maximum: int
    drawing: str
    handler: object
    defaults: dict
    layer: str | None
    unit: str

    def public(self):
        return {
            "title": self.title, "group": self.group, "minimum": self.minimum,
            "maximum": self.maximum, "drawing": self.drawing, "defaults": self.defaults,
            "layer": self.layer, "unit": self.unit,
        }


TOOLS = OrderedDict([
    ("transect", Operation("Cross-shore profile", "Shoreline", 1, 1, "line", transects.transect,
                          {"spacing_m": .065, "half_width_m": .12, "water_threshold": .02, "min_change": .019}, "edge", "relative cue")),
    ("shore-compare", Operation("Compare shore transects", "Shoreline", 2, 2, "line", transects.shoreline_difference,
                               {"second_shift_x":0,"second_shift_y":0,"water_threshold":.02,"half_width_m":.12}, None, "relative cue")),
    ("channel", Operation("Channel continuity", "Shoreline", 1, 1, "pair", inlets.check_channel,
                         {"water_threshold":.018}, "path", "relative cue")),
    ("basin", Operation("Water mark connectivity", "Shoreline", 1, 1, "polygon", inlets.classify_basins,
                       {"water_threshold":.025,"minimum_pixels":14}, "water", "relative cue")),
    ("ground-point", Operation("Ground material point check", "Shoreline", 1, 1, "point", transects.shore_pin,
                              {"radius":1,"threshold":.02}, None, "relative cue")),
    ("area", Operation("Ground area ledger", "Ground cover", 1, 1, "polygon", cover.area_ledger,
                      {"vegetation_green":.10,"water_blue":.06,"minimum_cover":.75}, "vegetation", "green ratio")),
    ("classify", Operation("Ground cover by reference colour", "Ground cover", 1, 1, "polygon", cover.classify_cover,
                          {"distance_cutoff":5,"ambiguity":1.1}, "uncertain", "colour score")),
    ("support", Operation("Original coverage gaps", "Ground cover", 1, 1, "polygon", cover.survey_gap,
                         {"reliable_margin_m":1.0}, "gaps", "m")),
    ("patch", Operation("Colour patch readings", "Photometry", 1, 1, "polygon", colour.patch_colour,
                       {"maximum_chroma":10.5}, "unusual", "L*")),
    ("neutral", Operation("Neutral-panel balance", "Photometry", 1, 1, "polygon", colour.neutral_balance,
                         {"gain_limit":1.55}, "clipping", "L*")),
    ("exposure", Operation("Broad exposure consistency", "Photometry", 1, 1, "polygon", colour.exposure_falloff,
                          {"radius":12,"limit":.18}, "shade", "relative luma")),
    ("tone", Operation("Image tone clipping", "Photometry", 1, 1, "none", render.histogram_review,
                      {"palette":"lagoon","low":.06,"high":.55}, None, "linear luma")),
    ("glint", Operation("Specular glint", "Photometry", 1, 1, "polygon", reflectance.glint_map,
                       {"light_limit":.65,"departure":.17,"minimum_pixels":6}, "glint", "linear luma")),
    ("shadow", Operation("Shadow interpretation", "Photometry", 1, 1, "polygon", reflectance.shadows,
                        {"reference_radius":12,"shadow_ratio":.67,"blue_change":.19}, "shade", "relative luma")),
    ("hue", Operation("Local hue departure", "Photometry", 1, 1, "polygon", reflectance.glare_gradient,
                     {"radius":4.2,"minimum":.15}, "unusual", "degrees")),
    ("registration", Operation("Survey photo registration", "Repeat survey", 2, 2, "none", registration.registration_report,
                               {"model":"translation","shift_x":0,"shift_y":0}, None, "linear luma")),
    ("light-compare", Operation("Paired image luminance", "Repeat survey", 2, 2, "polygon", registration.paired_light,
                               {"model":"translation","shift_x":0,"shift_y":0,"delta_light":.12}, "selection", "linear luma difference")),
    ("overlay", Operation("Optical layer overlay", "Repeat survey", 2, 2, "none", registration.overlay_payload,
                         {"shift_x":0,"shift_y":0,"weight":.5}, None, "linear luma")),
    ("lab-pair", Operation("Matched photo colour change", "Repeat survey", 2, 2, "polygon", colour_change.matched_lab,
                          {"model":"translation","shift_x":0,"shift_y":0,"minimum_delta":8}, "unusual", "ΔE Lab")),
    ("overlap", Operation("Adjacent survey overlap", "Repeat survey", 2, 9, "none", mosaic.assemble_survey,
                         {"max_conflict":.12,"feather_px":10}, "uncertain", "linear luma")),
    ("exposure-pair", Operation("Paired exposure change", "Repeat survey", 2, 2, "polygon", intertidal.pair_exposure_operation,
                               {"water_threshold":.02,"threshold_margin":.012}, "water", "relative cue change")),
    ("tide-series", Operation("Observed intertidal exposure", "Repeat survey", 3, 12, "polygon", intertidal.observed_tide_series,
                              {"water_threshold":.02}, "water", "observed fraction")),
    ("tide-order", Operation("Tide-order evidence check", "Repeat survey", 3, 12, "polygon", intertidal.tide_consistency,
                             {"minimum_change":.018}, "uncertain", "agreement ratio")),
    ("texture", Operation("Sediment microtexture", "Sediment", 1, 1, "polygon", texture.surface_roughness,
                         {"radius":2.4,"rough_limit":.04}, "ripple", "local luma departure")),
    ("direction", Operation("Surface ripple direction", "Sediment", 1, 1, "polygon", texture.surface_direction,
                           {"confidence":.61,"radius":4.5}, "ripple", "degrees")),
    ("spectrum", Operation("Ground ripple spacing", "Sediment", 1, 1, "polygon", texture.ripple_spectrum,
                          {"minimum_cycle_pixels":4,"maximum_cycle_pixels":50}, "selection", "linear luma")),
    ("ridge-spacing", Operation("Two-window ridge spacing check", "Sediment", 1, 1, "polygon", ridges.ridge_spacing_check,
                               {"coarse_spacing_px":24.0,"fine_spacing_px":12.0,"normal_direction_degrees":90.0,
                                "minimum_undulation":.05,"phase_tolerance_radians":.35,"selection_rule":"wider_column"},
                               "selection", "linear luma")),
    ("ridge-check", Operation("Ridge transect verification", "Sediment", 1, 1, "line", ridges.ridge_transect_check,
                             {"minimum_brightness_difference":.05}, "ripple", "linear luma")),
    ("edge-density", Operation("Image edge density", "Sediment", 1, 1, "polygon", texture.edge_density,
                              {"radius":2.5,"threshold":.07}, "edge", "local luma gradient")),
    ("scale", Operation("Ground scale cross-check", "Scale", 1, 1, "none", scale.scale_crosscheck,
                       {"min_coverage":.88,"relative_tolerance":.055}, "path", "linear luma")),
    ("known-area", Operation("Known-area calibration check", "Scale", 1, 1, "polygon", scale.polygon_scale,
                            {"reference_area_m2":10,"minimum_coverage":.75}, "selection", "linear luma")),
    ("distance", Operation("Measured ground distance", "Scale", 1, 1, "line", scale.distance_read,
                          {"spacing_m":.065}, None, "linear luma")),
    ("objects", Operation("Measured footprint shapes", "Ground cover", 1, 1, "polygon", objects.outlines,
                          {"descriptor":"water","threshold":.041,"min_pixels":12}, "selection", "relative cue")),
    ("margin", Operation("Footprint inner support", "Ground cover", 1, 1, "polygon", objects.footprint_core,
                         {"descriptor":"water","margin_m":.35}, "selection", "m")),
    ("cover-grid", Operation("Ground-square cover", "Ground cover", 1, 1, "polygon", ground_grid.cover_grid,
                             {"spacing_m":1.0,"minimum_support":.73}, "water", "fraction")),
    ("square-colour", Operation("Ground-square colour agreement", "Ground cover", 1, 1, "polygon", ground_grid.patch_consistency,
                               {"spacing_m":1.0,"departure":12}, "unusual", "Lab distance")),
    ("edges", Operation("Connected image edges", "Sediment", 1, 1, "polygon", lineaments.measured_edge_network,
                        {"strong_edge":.082,"near_edge":.026,"smoothing":1.2}, "edge", "luma gradient")),
    ("landmarks", Operation("Survey landmark density", "Sediment", 1, 1, "polygon", lineaments.survey_distinctness,
                            {"footprint_px":9,"strong":.05}, "selection", "gradient interaction")),
    ("flatness", Operation("Flat target consistency", "Photometry", 1, 1, "polygon", quality.flatness_grid,
                          {"cell_px":24,"maximum_deviation":.09}, "uncertain", "linear luma")),
    ("focus", Operation("Optical focus field", "Photometry", 1, 1, "polygon", quality.focus_grid,
                       {"cell_px":32,"minimum_structure":.025}, "uncertain", "relative support")),
    ("edge-resolution", Operation("Optical edge resolution", "Photometry", 1, 1, "pair", optical_quality.inspect_edge,
                                  {"half_width_px":6.5,"minimum_contrast":.10}, "selection", "linear luma")),
    ("symmetry", Operation("Opposite-side contrast", "Photometry", 1, 1, "polygon", quality.symmetry_check,
                           {"delta_light":.065}, "uncertain", "linear luma")),
    ("contours", Operation("Luminance contour paths", "Sediment", 1, 1, "polygon", contours.draw_contours,
                           {"smoothing":.85}, "path", "linear luma")),
    ("vegetation", Operation("Vegetation patch density", "Ground cover", 1, 1, "polygon", vegetation.patch_density,
                            {"plant_floor":.11,"density_radius":5}, "vegetation", "visible greenness")),
    ("habitat-edge", Operation("Vegetation edge margin", "Ground cover", 1, 1, "polygon", vegetation.habitat_margin,
                              {"inner_width_m":.2,"outer_width_m":.3}, "edge", "m")),
    ("habitat-match", Operation("Reference-mark habitat similarity", "Ground cover", 1, 1, "polygon", vegetation.marked_patch_similarity,
                               {"deviation_limit":3}, "vegetation", "visible cue difference")),
    ("route", Operation("Measured survey strip", "Shoreline", 1, 1, "pair", routes.photo_route,
                       {"maximum_water_cue":.027,"minimum_clearance_m":.07}, "path", "m")),
    ("clearance", Operation("Transect clearance profile", "Shoreline", 1, 1, "pair", routes.line_of_sight,
                           {"min_clearance_m":.08}, None, "m")),
    ("transport", Operation("Portable photo fidelity", "Photometry", 1, 1, "none", native_check.transport,
                           {"delta_limit":.05}, "unusual", "Lab distance")),
    ("colour-variation", Operation("Local colour variability", "Photometry", 1, 1, "polygon", native_check.contextual_colour_spread,
                                  {"averaging":3.5,"limit":5}, "unusual", "Lab chroma")),
])


def known_operation(name):
    if not isinstance(name, str) or name not in TOOLS:
        raise InputError("Choose an available measurement operation.")
    return TOOLS[name]


def compute(store, workspace_id, operation, capture_ids, parameters):
    tool = known_operation(operation)
    frame_ids = [
        record_id(item, "capture")
        for item in sequence(capture_ids, "Selected captures", tool.minimum, tool.maximum)
    ]
    if len(set(frame_ids)) != len(frame_ids):
        raise InputError("Choose different captures for this comparison.")
    handles = [store.find_capture(key, workspace_id) for key in frame_ids]
    frames = [store.load_frame(handle) for handle in handles]
    options = dict(tool.defaults)
    options.update(mapping(parameters, "Measurement parameters"))
    spacing_report = None
    if operation == "ridge-check":
        reference = options.pop("spacing_result_id", None)
        if reference is not None:
            spacing_result = store.find_result(record_id(reference, "spacing result"))
            if spacing_result.workspace_id != workspace_id or spacing_result.operation != "ridge-spacing":
                raise InputError("Choose a saved two-window ridge spacing check from this survey.")
            spacing_report = spacing_result.report
    if tool.maximum > 2:
        report, arrays = tool.handler(frames, options)
    elif operation == "ridge-check":
        report, arrays = tool.handler(*frames, options, spacing_report)
    else:
        report, arrays = tool.handler(*frames, options)
    if np.asarray(arrays["main"]).shape != frames[0].shape:
        raise RuntimeError("An operation returned a plane outside its reference coordinate grid.")
    report["unit"] = tool.unit
    report["default_layer"] = tool.layer
    source = [
        {"id": handle.id, "name": handle.measurement.name, "capture_time": handle.measurement.captured_at}
        for handle in handles
    ]
    report["captures"] = source
    return handles, options, report, arrays


def compare_planes(expected, current):
    features = []
    for name in sorted(set(expected) | set(current)):
        a = expected.get(name)
        b = current.get(name)
        if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
            features.append({"plane": name, "match": False, "reason": "Plane dimensions, data type or name changed."})
        elif np.array_equal(a, b, equal_nan=True):
            features.append({"plane": name, "match": True, "size": list(a.shape)})
        else:
            finite = np.isfinite(a) & np.isfinite(b)
            unequal_support = np.count_nonzero(np.isfinite(a) != np.isfinite(b))
            deviation = np.abs(a[finite].astype(float) - b[finite].astype(float))
            features.append(
                {
                    "plane": name, "match": False, "max_abs_change": float(deviation.max()) if len(deviation) else None,
                    "different_support": int(unequal_support), "size": list(a.shape),
                }
            )
    return features


def reproduce(store, result):
    store.verify_result_sources(result)
    expected = store.load_result_arrays(result)
    _, _, report, arrays = compute(store, result.workspace_id, result.operation, result.captures, result.params)
    normalized = {
        key: np.asarray(value, dtype=expected[key].dtype) if key in expected else value for key, value in arrays.items()
    }
    files = compare_planes(expected, normalized)
    same_report = json_text(report) == json_text(result.report)
    return {
        "match": same_report and all(plane["match"] for plane in files),
        "report_match": same_report,
        "current_report_hash": hash_data(json_text(report).encode()),
        "stored_report_hash": hash_data(json_text(result.report).encode()),
        "compared_planes": files,
    }
