"""Read original photo lengths and validate a stored survey scale."""

from dataclasses import dataclass

import numpy as np

from .colour import luminance_from_frame
from .spatial import along_line, image_points, polygon_area, read_polygon, sample
from .values import InputError, boolean, mapping, member, rounded, sequence, value_range


SELECTION_POLICIES = ("smallest_maximum", "fixed_reference")


@dataclass(frozen=True)
class Segment:
    label: str
    pixels: float
    length_m: float
    supported: float
    angle: float
    points: list
    fixed: bool = False

    def implied_scale(self):
        return self.length_m * 1000 / self.pixels


def _normal_distance(points):
    x,y = points[-1]-points[0]
    angle = np.degrees(np.arctan2(y,x))%180
    total = np.linalg.norm(np.diff(points,axis=0),axis=1).sum()
    return float(total), float(angle)


def reference_segment(frame, values):
    row=mapping(values,"Scale reference")
    positions=image_points(row.get("points"),frame.shape,"Scale endpoint",2,2)
    actual=value_range(row.get("length_m"),"Reference length in metres",.02,6000)
    distance,angle=_normal_distance(positions)
    if distance < 3:
        raise InputError("Scale markers must lie at least three image pixels apart.")
    traverse=along_line(positions,1,1)
    observed,share=sample(np.ones(frame.shape),frame.valid,traverse.pixels)
    fixed=boolean(row.get("fixed",False),"Fixed reference line")
    return Segment(str(row.get("label","Measured line"))[:90],distance,actual,float(np.mean(np.isfinite(observed))),angle,positions.tolist(),fixed)


def scale_crosscheck(frame, params):
    if any(params.get(key) is not None for key in ("horizontal_scales", "vertical_scales", "max_length_error_m", "selection")):
        return _separate_axis_crosscheck(frame, params)
    return _uniform_scale_crosscheck(frame, params)


def _uniform_scale_crosscheck(frame, params):
    entries=sequence(params.get("references"),"Known scale lines",1,12)
    references=[reference_segment(frame,source) for source in entries]
    minimum=value_range(params.get("min_coverage",.88),"Minimum line coverage",.2,1)
    tolerance=value_range(params.get("relative_tolerance",.055),"Scale disagreement tolerance",.002,.6)
    actual=frame.metadata.mm_per_pixel
    rows=[]
    kept=[]
    px,valid=luminance_from_frame(frame)
    fitted=np.zeros(frame.shape,dtype=bool)
    for entry in references:
        implied=entry.implied_scale()
        ratio=implied/actual-1
        qualifying=entry.supported>=minimum
        agrees=qualifying and abs(ratio)<=tolerance
        rows.append({
            "line":entry.label,"angle_degrees":rounded(entry.angle),"indicated_mm_per_pixel":rounded(implied,6),
            "difference_fraction":rounded(ratio,7),"supported_fraction":rounded(entry.supported,5),
            "agrees_with_record":bool(agrees),"markers":entry.points,
        })
        if qualifying:
            kept.append(implied)
            pixels=along_line(np.asarray(entry.points),.8,1).pixels
            pxs,pys=np.rint(pixels).astype(int).T
            clip=(pxs>=0)&(pys>=0)&(pxs<frame.shape[1])&(pys<frame.shape[0])
            fitted[pys[clip],pxs[clip]]=True
    combined=bool(kept and all(row["agrees_with_record"] for row in rows if row["supported_fraction"]>=minimum))
    return {
        "title":"Ground scale cross-check",
        "statistics":{
            "recorded_mm_per_pixel":actual,"tested_lines":len(references),"measurable_lines":len(kept),
            "line_median_scale":rounded(np.median(kept),6) if kept else None,"agrees":combined,
        },
        "references":rows,
        "decision":{"usable":combined,"reason":"Qualified lines agree with the recorded ground scale." if combined else "One or more tested lines have insufficient scale evidence."},
        "legend":"Scale checks use the physically measured length and the source photo pixel positions.",
    }, {"main":px,"support":valid,"path":fitted}


def _axis_candidates(params, key, label):
    listed=params.get(key)
    if listed is None:
        raise InputError(f"Enter at least one {label} candidate.")
    listed=sequence(listed,label,1,12)
    values=[value_range(item,f"{label} {index+1}",.05,500000) for index,item in enumerate(listed)]
    return list(dict.fromkeys(values))


def _line_names(references):
    names=[]
    counts={}
    for index,entry in enumerate(references):
        base=entry.label.strip() or f"Line {index+1}"
        counts[base]=counts.get(base,0)+1
        names.append(base if counts[base]==1 else f"{base} #{counts[base]}")
    return names


def _pair_row(horizontal, vertical, qualifying, names, tolerance):
    passing=[]
    conflicts=[]
    failures=[]
    for entry,name in zip(qualifying,names,strict=True):
        (x0,y0),(x1,y1)=entry.points
        length=float(np.hypot((x1-x0)*horizontal/1000,(y1-y0)*vertical/1000))
        error=length-entry.length_m
        record=(name,length,error,abs(error)<=tolerance)
        (passing if record[3] else conflicts).append(record)
        failures.append(abs(error))
    return {
        "horizontal_mm_per_pixel":horizontal,"vertical_mm_per_pixel":vertical,
        "passing_line_count":len(passing),"passing_lines":[item[0] for item in passing],
        "conflicting_lines":[item[0] for item in conflicts],
        "maximum_error_m":float(max(failures)) if failures else 0.0,
    }


def _pair_public(row):
    return {
        "horizontal_mm_per_pixel":rounded(row["horizontal_mm_per_pixel"],6),
        "vertical_mm_per_pixel":rounded(row["vertical_mm_per_pixel"],6),
        "passing_line_count":row["passing_line_count"],"passing_lines":row["passing_lines"],
        "conflicting_lines":row["conflicting_lines"],"maximum_error_m":rounded(row["maximum_error_m"],5),
    }


def _separate_axis_crosscheck(frame, params):
    entries=sequence(params.get("references"),"Known scale lines",1,12)
    references=[reference_segment(frame,source) for source in entries]
    names=_line_names(references)
    fixed_names=[name for name,entry in zip(names,references,strict=True) if entry.fixed]
    if len(fixed_names)>1:
        raise InputError("Mark no more than one scale line as the fixed reference.")
    horizontal=_axis_candidates(params,"horizontal_scales","Horizontal mm per pixel")
    vertical=_axis_candidates(params,"vertical_scales","Vertical mm per pixel")
    minimum=value_range(params.get("min_coverage",.88),"Minimum line coverage",.2,1)
    if params.get("max_length_error_m") is None:
        raise InputError("Enter the allowed line length error in metres.")
    tolerance=value_range(params.get("max_length_error_m"),"Allowed line length error (m)",.0005,1000)
    policy=member(params.get("selection","smallest_maximum"),SELECTION_POLICIES,"Scale pair selection")
    qualifying=[entry for entry in references if entry.supported>=minimum]
    tested_names=[name for name,entry in zip(names,references,strict=True) if entry.supported>=minimum]
    viable=[]
    for h in horizontal:
        for v in vertical:
            row=_pair_row(h,v,qualifying,tested_names,tolerance)
            if row["passing_line_count"]>=3 and len(row["conflicting_lines"])<=1:
                viable.append(row)
    viable.sort(key=lambda row:(row["horizontal_mm_per_pixel"],row["vertical_mm_per_pixel"]))
    fixed_preserved=None
    fallback_reason=None
    if viable and fixed_names:
        preferred=[row for row in viable if fixed_names[0] not in row["conflicting_lines"]]
        if preferred:
            fixed_pick=min(preferred,key=lambda row:(row["maximum_error_m"],row["horizontal_mm_per_pixel"],row["vertical_mm_per_pixel"]))
            fixed_preserved=True
        else:
            fixed_pick=min(viable,key=lambda row:(row["maximum_error_m"],row["horizontal_mm_per_pixel"],row["vertical_mm_per_pixel"]))
            fixed_preserved=False
            fallback_reason="No viable pair keeps the fixed reference line within the allowed error."
    elif viable:
        fixed_pick=min(viable,key=lambda row:(row["maximum_error_m"],row["horizontal_mm_per_pixel"],row["vertical_mm_per_pixel"]))
        fixed_preserved=None
        fallback_reason="No line is marked as the fixed reference."
    else:
        fixed_pick=None
        fixed_preserved=None
    smallest_pick=min(viable,key=lambda row:(row["maximum_error_m"],row["horizontal_mm_per_pixel"],row["vertical_mm_per_pixel"])) if viable else None
    chosen=fixed_pick if policy=="fixed_reference" else smallest_pick
    chosen_public=_pair_public(chosen) if chosen else None
    rows=[]
    for name,entry in zip(names,references,strict=True):
        row={
            "line":name,"fixed_reference":bool(entry.fixed),"angle_degrees":rounded(entry.angle),
            "horizontal_pixels":rounded(entry.points[1][0]-entry.points[0][0],3),
            "vertical_pixels":rounded(entry.points[1][1]-entry.points[0][1],3),
            "field_length_m":rounded(entry.length_m,5),"supported_fraction":rounded(entry.supported,5),
            "participates":bool(entry.supported>=minimum),
            "uniform_scale_mm_per_pixel":rounded(entry.implied_scale(),6),"markers":entry.points,
        }
        if chosen is not None:
            (x0,y0),(x1,y1)=entry.points
            length=float(np.hypot((x1-x0)*chosen["horizontal_mm_per_pixel"]/1000,(y1-y0)*chosen["vertical_mm_per_pixel"]/1000))
            row["selected_length_m"]=rounded(length,5)
            row["selected_error_m"]=rounded(length-entry.length_m,5)
            row["agrees_with_selection"]=bool(entry.supported>=minimum and abs(length-entry.length_m)<=tolerance)
        rows.append(row)
    px,valid=luminance_from_frame(frame)
    fitted=np.zeros(frame.shape,dtype=bool)
    for entry in qualifying:
        pixels=along_line(np.asarray(entry.points),.8,1).pixels
        pxs,pys=np.rint(pixels).astype(int).T
        clip=(pxs>=0)&(pys>=0)&(pxs<frame.shape[1])&(pys<frame.shape[0])
        fitted[pys[clip],pxs[clip]]=True
    usable=bool(viable)
    if not qualifying:
        reason="No line has enough original-photo coverage to test the candidate scales."
    elif len(qualifying)<3:
        reason="Fewer than three lines have enough original-photo coverage for this recheck."
    elif usable:
        reason=(
            f"{len(viable)} horizontal/vertical candidate pairs place at least three qualifying lines within "
            f"{tolerance:g} m, with no more than one conflicting line."
        )
    else:
        reason="No horizontal/vertical candidate pair places three qualifying lines within the allowed error."
    return {
        "title":"Ground scale cross-check",
        "statistics":{
            "scale_model":"separate horizontal and vertical resampling",
            "recorded_mm_per_pixel":frame.metadata.mm_per_pixel,
            "tested_lines":len(references),"qualifying_lines":len(qualifying),
            "horizontal_candidates":len(horizontal),"vertical_candidates":len(vertical),
            "candidate_pairs":len(horizontal)*len(vertical),"viable_pairs":len(viable),
            "allowed_error_m":rounded(tolerance,5),"minimum_coverage":rounded(minimum,4),
            "selection_policy":policy,
            "selected_horizontal_mm_per_pixel":chosen_public["horizontal_mm_per_pixel"] if chosen_public else None,
            "selected_vertical_mm_per_pixel":chosen_public["vertical_mm_per_pixel"] if chosen_public else None,
            "agrees":usable,
        },
        "references":rows,
        "pairs":[_pair_public(row) for row in viable],
        "selections":{
            "fixed_reference":{
                "pair":_pair_public(fixed_pick) if fixed_pick else None,
                "preserved":fixed_preserved,"fallback_reason":fallback_reason,
            },
            "smallest_maximum":{
                "pair":_pair_public(smallest_pick) if smallest_pick else None,
                "preserved":None,"fallback_reason":None,
            },
        },
        "selection":{"policy":policy,"pair":chosen_public},
        "decision":{"usable":usable,"reason":reason},
        "legend":"Each length uses one matched horizontal and vertical candidate. Lines below the coverage minimum do not take part.",
    }, {"main":px,"support":valid,"path":fitted}


def polygon_scale(frame, params):
    if params.get("scale_pairs") is not None or params.get("area_tolerance_m2") is not None:
        return _separate_axis_polygon(frame, params)
    polygon, selected=read_polygon(params.get("points"),frame.shape)
    determined=value_range(params.get("reference_area_m2",10),"Known patch area (m²)",.00001,5e7)
    minimum=value_range(params.get("minimum_coverage",.75),"Known-area support fraction",.05,1)
    count=int(selected.sum())
    if count < 4:
        raise InputError("Choose a known ground patch containing at least four image pixel centres.")
    visible=frame.valid & selected
    theoretical=polygon_area(polygon)
    if theoretical<=0:
        raise InputError("The geometric area of this patch cannot be evaluated.")
    inferred=1000*np.sqrt(determined/theoretical)
    stated=frame.metadata.mm_per_pixel
    measured=count*(stated/1000)**2
    coverage=int(visible.sum())/count
    px,valid=luminance_from_frame(frame)
    return {
        "title":"Known-area calibration check","annotation":polygon.tolist(),
        "statistics":{
            "known_area_m2":determined,"current_sampled_area_m2":rounded(measured,6),
            "inferred_mm_per_pixel":rounded(inferred,6),"recorded_mm_per_pixel":stated,
            "measured_fraction":rounded(coverage,5),"grid_pixels":count,
        },
        "decision":{"usable":coverage>=minimum,"reason":"The reference area is supported." if coverage>=minimum else "The known area has insufficient measured coverage."},
    }, {"main":px,"support":valid,"selection":visible}


def _matched_scale_pairs(params):
    listed=params.get("scale_pairs")
    if listed is None:
        raise InputError("Enter at least one matched horizontal/vertical pair.")
    listed=sequence(listed,"Matched scale pairs",1,24)
    unique=[]
    for index,item in enumerate(listed):
        row=mapping(item,f"Scale pair {index+1}")
        horizontal=value_range(row.get("horizontal_mm_per_pixel"),f"Scale pair {index+1} horizontal mm per pixel",.05,500000)
        vertical=value_range(row.get("vertical_mm_per_pixel"),f"Scale pair {index+1} vertical mm per pixel",.05,500000)
        if (horizontal,vertical) not in unique:
            unique.append((horizontal,vertical))
    return unique


def _area_pair_public(row):
    return {
        "horizontal_mm_per_pixel":rounded(row["horizontal_mm_per_pixel"],6),
        "vertical_mm_per_pixel":rounded(row["vertical_mm_per_pixel"],6),
        "area_m2":rounded(row["area_m2"],6),"difference_m2":rounded(row["difference_m2"],6),
        "within_tolerance":bool(row["within_tolerance"]),
    }


def _separate_axis_polygon(frame, params):
    polygon, selected=read_polygon(params.get("points"),frame.shape)
    determined=value_range(params.get("reference_area_m2",10),"Known patch area (m²)",.00001,5e7)
    minimum=value_range(params.get("minimum_coverage",.75),"Known-area support fraction",.05,1)
    if params.get("area_tolerance_m2") is None:
        raise InputError("Enter the allowed field area error in square metres.")
    tolerance=value_range(params.get("area_tolerance_m2"),"Allowed area error (m²)",.00001,5e7)
    pairs=_matched_scale_pairs(params)
    count=int(selected.sum())
    if count < 4:
        raise InputError("Choose a known ground patch containing at least four image pixel centres.")
    visible=frame.valid & selected
    geometric=polygon_area(polygon)
    if geometric<=0:
        raise InputError("The geometric area of this patch cannot be evaluated.")
    coverage=int(visible.sum())/count
    rows=[]
    for horizontal,vertical in pairs:
        area=geometric*(horizontal/1000)*(vertical/1000)
        difference=area-determined
        rows.append({
            "horizontal_mm_per_pixel":horizontal,"vertical_mm_per_pixel":vertical,
            "area_m2":area,"difference_m2":difference,"within_tolerance":bool(abs(difference)<=tolerance),
        })
    within=[row for row in rows if row["within_tolerance"]]
    if not rows:
        verdict="none"
    elif len(within)==len(rows):
        verdict="all"
    elif within:
        verdict="some"
    else:
        verdict="none"
    smallest=min(rows,key=lambda row:row["area_m2"])
    largest=max(rows,key=lambda row:row["area_m2"])
    usable=bool(coverage>=minimum and verdict!="none")
    if coverage < minimum:
        reason=f"The outline has {coverage:.3f} measured coverage, below the required {minimum:.3f}."
    elif verdict=="all":
        reason="Every matched horizontal/vertical pair places the geometric area within the field tolerance."
    elif verdict=="some":
        reason=(
            f"{len(within)} of {len(rows)} matched horizontal/vertical pairs place the geometric area within "
            "the field tolerance; the rest do not."
        )
    else:
        reason="No matched horizontal/vertical pair places the geometric area within the field tolerance."
    px,valid=luminance_from_frame(frame)
    return {
        "title":"Known-area calibration check","annotation":polygon.tolist(),
        "statistics":{
            "scale_model":"separate horizontal and vertical resampling",
            "known_area_m2":determined,"allowed_error_m2":rounded(tolerance,6),
            "polygon_pixel_area_px2":rounded(geometric,5),"measured_fraction":rounded(coverage,5),
            "grid_pixels":count,"matched_pairs":len(rows),"pairs_within_tolerance":len(within),
            "area_verdict":verdict,
            "minimum_area_m2":rounded(smallest["area_m2"],6),
            "minimum_area_pair":{
                "horizontal_mm_per_pixel":rounded(smallest["horizontal_mm_per_pixel"],6),
                "vertical_mm_per_pixel":rounded(smallest["vertical_mm_per_pixel"],6),
            },
            "maximum_area_m2":rounded(largest["area_m2"],6),
            "maximum_area_pair":{
                "horizontal_mm_per_pixel":rounded(largest["horizontal_mm_per_pixel"],6),
                "vertical_mm_per_pixel":rounded(largest["vertical_mm_per_pixel"],6),
            },
        },
        "pairs":[_area_pair_public(row) for row in rows],
        "decision":{"usable":usable,"reason":reason},
        "legend":(
            "Area uses the polygon's geometric pixel area under one matched horizontal/vertical pair. "
            "A horizontal choice from one combination and a vertical choice from another are never combined."
        ),
    }, {"main":px,"support":valid,"selection":visible}


def distance_read(frame, params):
    points=image_points(params.get("points"),frame.shape,"Measured route points",2,27)
    unit=frame.metadata.mm_per_pixel/1000
    spacing=value_range(params.get("spacing_m",max(.002,unit)),"Check interval (m)",.002,100)
    data,valid=luminance_from_frame(frame)
    trajectory=along_line(points,spacing/unit,frame.metadata.mm_per_pixel)
    values,samples=sample(data,valid,trajectory.pixels)
    valid_path=np.isfinite(values)
    length=float(trajectory.length/1000)
    indices=trajectory.segment
    segments=[]
    for idx,length_px in enumerate(np.linalg.norm(np.diff(points,axis=0),axis=1)):
        focus=indices==idx
        count=int(focus.sum())
        kept=int((focus & valid_path).sum())
        segments.append({
            "segment":idx+1,"length_m":rounded(length_px*unit,5),"stations":count,
            "observed":kept,"support_fraction":rounded(kept/count,5) if count else None,
        })
    return {
        "title":"Measured ground distance",
        "annotation":points.tolist(),"statistics":{"distance_m":rounded(length,5),"stations":len(values),"observed":int(valid_path.sum())},
        "segments":segments,"legend":"Ground length comes from the stored source scale. Measurements with no detector support are displayed separately.",
    }, {"main":data,"support":valid}
