"""Observed changes in colour cues at registered beach-survey positions."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise, product

import numpy as np
from scipy.ndimage import label

from .cover import metres_sq, share
from .spatial import read_polygon, warp
from .transects import evidence_plane
from .values import InputError, instant, mapping, member, rounded, sequence, value_range


@dataclass(frozen=True)
class Visit:
    label: str
    tide: float | None
    time: object
    plane: np.ndarray
    valid: np.ndarray
    shift: tuple[float,float]


def _observed(frames, params, eligible):
    if not eligible <= len(frames) <= 12:
        raise InputError(f"Provide {eligible} to twelve measured survey visits.")
    if np.prod(frames[0].shape)*len(frames)>4_000_000:
        raise InputError("Use fewer or smaller visits for a shared image-grid comparison.")
    offsets=sequence(params.get("offsets") or [{} for _ in frames],"Visit alignment",len(frames),len(frames))
    scale=frames[0].metadata.mm_per_pixel
    result=[]
    for frame, shift in zip(frames,offsets,strict=True):
        record=mapping(shift,"Visit alignment")
        dx=value_range(record.get("x",0),"Image position x",-1000,1000)
        dy=value_range(record.get("y",0),"Image position y",-1000,1000)
        if abs(frame.metadata.mm_per_pixel/scale-1)>.02:
            raise InputError("Compare captures with ground pixel scales within two percent.")
        grid=evidence_plane(frame)
        valid=frame.valid
        if dx or dy or np.shape(grid)!=frames[0].shape:
            grid,weight=warp(grid,valid,np.array([[1,0,dx],[0,1,dy],[0,0,1]]),frames[0].shape)
            valid=np.isfinite(grid)
        result.append(Visit(frame.metadata.name,frame.metadata.tide_m,instant(frame.metadata.captured_at),grid,valid,(dx,dy)))
    return result


def observed_tide_series(frames, params):
    series=_observed(frames,params,3)
    polygon,area=read_polygon(params.get("points"),frames[0].shape)
    threshold=value_range(params.get("water_threshold",.02),"Water-colour threshold",-.95,.95)
    align=sorted(series,key=lambda state:(state.time,state.label))
    stack=np.stack([item.valid & area for item in align])
    demonstrated=np.stack([(item.plane>=threshold)&item.valid&area for item in align])
    count=stack.sum(axis=0)
    wet=demonstrated.sum(axis=0)
    agree=np.divide(wet,count,out=np.zeros_like(wet,dtype=float),where=count>0)
    enough=(count>=2) & area
    absent=area & ~np.all(stack,axis=0)
    some_wet=enough & (wet>0) & (wet<count)
    scale=frames[0].metadata.mm_per_pixel
    picked=[]
    for item, support, water in zip(align,stack,demonstrated,strict=True):
        picked.append({
            "capture":item.label,"capture_time":item.time.isoformat(),"tide_m":item.tide,
            "measured_pixels":int(support.sum()),"water_like_pixels":int(water.sum()),
            "observed_wet_m2":rounded(metres_sq(water.sum(),scale),5),
            "water_fraction_of_covered":share(water.sum(),support.sum()),"view_offset":list(item.shift),
        })
    return {
        "title":"Observed intertidal exposure",
        "annotation":polygon.tolist(),
        "statistics":{
            "visits":len(align),"exposure_transitions":int(some_wet.sum()),"repeated_support_pixels":int(enough.sum()),
            "not_measured_on_all_visits":int(absent.sum()),
        },
        "visits":picked,
        "legend":"Only the observed colour cue is tabulated. Recorded tide condition is contextual, not an inundation prediction.",
    }, {"main":np.where(enough,agree,np.nan),"support":enough,"uncertain":absent,"water":some_wet,"repeated_measurements":count}


def paired_exposure(frames,params):
    checked=_observed(frames,params,2)
    if len(checked)!=2:
        raise InputError("Select a first and second image for this check.")
    one,two=checked
    outline,selection=read_polygon(params.get("points"),frames[0].shape)
    cutoff=value_range(params.get("water_threshold",.02),"Water-colour threshold",-.95,.95)
    clearance=value_range(params.get("threshold_margin",.012),"Cue ambiguity",0,.3)
    scope=selection & one.valid & two.valid
    certain=scope & (np.abs(one.plane-cutoff)>=clearance) & (np.abs(two.plane-cutoff)>=clearance)
    first=one.plane>=cutoff
    second=two.plane>=cutoff
    wetted=certain & second & ~first
    exposed=certain & first & ~second
    ambiguous=scope & ~certain
    disappeared=np.count_nonzero(selection & one.valid & ~two.valid)
    gained=np.count_nonzero(selection & two.valid & ~one.valid)
    scale=frames[0].metadata.mm_per_pixel
    return {
        "title":"Paired exposure change","annotation":outline.tolist(),
        "statistics":{
            "strong_paired_evidence":int(certain.sum()),"common_measurements":int(scope.sum()),
            "new_water_cue_m2":rounded(metres_sq(wetted.sum(),scale),6),"new_exposed_cue_m2":rounded(metres_sq(exposed.sum(),scale),6),
            "first_only":int(disappeared),"second_only":int(gained),"ambiguous":int(ambiguous.sum()),
        },
        "comparison":[{"capture":s.label,"time":s.time.isoformat(),"recorded_tide_m":s.tide} for s in checked],
        "legend":"Either side of the cutoff requires a measured position in both original photographs.",
    }, {"main":np.where(scope,two.plane-one.plane,np.nan),"support":scope,"water":wetted,"flat":exposed,"uncertain":ambiguous}


def tide_consistency(frames, params):
    checked=_observed(frames,params,3)
    valid_records=[item for item in checked if item.tide is not None]
    if len(valid_records)<3:
        raise InputError("Record the observed tide height for at least three distinct ground visits.")
    levels=sorted(valid_records,key=lambda item:item.tide)
    if len({item.tide for item in levels})<3:
        raise InputError("Use three or more different indicated tide levels for this comparison.")
    polygon,area=read_polygon(params.get("points"),frames[0].shape)
    cutoff=value_range(params.get("minimum_change",.018),"Measured cover-cue difference",0,.65)
    agreeing=np.zeros(area.shape,dtype=np.int16)
    conflicting=np.zeros_like(agreeing)
    totals=np.zeros_like(agreeing)
    rows=[]
    for low,high in pairwise(levels):
        if low.tide==high.tide:
            continue
        common=area & low.valid & high.valid
        difference=high.plane-low.plane
        up=common & (difference>=cutoff)
        down=common & (difference<=-cutoff)
        agreeing+=up
        conflicting+=down
        totals+=common
        rows.append({"lower":low.label,"higher":high.label,"rise_m":rounded(high.tide-low.tide,4),
                     "common_pixels":int(common.sum()),"expected_cue":int(up.sum()),"opposing_cue":int(down.sum())})
    measured=totals>=2
    span=np.divide(agreeing-conflicting,totals,dtype=float,out=np.full(area.shape,np.nan),where=measured)
    contradiction=measured&(conflicting>agreeing)
    return {
        "title":"Tide-order evidence check","annotation":polygon.tolist(),
        "statistics":{"recorded_levels":len({item.tide for item in levels}),"repeated_pixels":int(measured.sum()),
                      "opposing_trend_pixels":int(contradiction.sum())},
        "comparisons":rows, "legend":"Water-colour ordering is compared with recorded tide order only where both photos have measured evidence.",
    }, {"main":span,"support":measured,"uncertain":contradiction,"higher_water_cue":agreeing,"common_intervals":totals}


def pair_exposure_operation(first,second,params):
    return paired_exposure([first,second],params)


def _per_visit_entries(raw, visits, label):
    """Positional list or capture-name mapping covering every visit once."""
    if isinstance(raw, Mapping):
        names=[visit.label for visit in visits]
        if len(set(names))!=len(names):
            raise InputError(f"{label} as a mapping needs distinct selected capture names.")
        if set(raw)!=set(names):
            raise InputError(f"{label} must name every selected visit exactly once.")
        return [raw[name] for name in names]
    return sequence(raw,label,len(visits),len(visits))


def _candidate_levels(visits, params):
    """One or two plausible tide-staff heights per visit; never more than two."""
    raw=params.get("tide_options")
    if raw is None:
        options=[[visit.tide] if visit.tide is not None else [] for visit in visits]
    else:
        entries=_per_visit_entries(raw,visits,"Candidate tide heights")
        options=[]
        for index,entry in enumerate(entries):
            values=sequence(entry,f"Candidate tide heights for visit {index+1}",1,2)
            options.append(list(dict.fromkeys(
                value_range(item,f"Candidate tide height for visit {index+1}",-20,40) for item in values
            )))
    if any(not levels for levels in options):
        raise InputError("Provide one or two candidate tide heights for every visit.")
    return options


def _hand_readings(visits, params):
    """The handwritten staff reading for each visit, distinct from its candidates."""
    raw=params.get("readings")
    if raw is None:
        return [visit.tide for visit in visits]
    entries=_per_visit_entries(raw,visits,"Hand-copied tide readings")
    return [
        None if item in (None,"") else value_range(item,f"Hand-copied tide reading for visit {index+1}",-20,40)
        for index,item in enumerate(entries)
    ]


def _cue_masks(visits, area, cutoff, margin):
    dry, wet = [], []
    for visit in visits:
        plane=np.asarray(visit.plane,dtype=float)
        known=area & visit.valid & np.isfinite(plane)
        dry.append(known & (plane<cutoff) & (cutoff-plane>=margin))
        wet.append(known & (plane>=cutoff) & (plane-cutoff>=margin))
    return dry, wet


def _pair_observations(dry, wet, visits, area):
    pairs={}
    for first in range(len(visits)):
        for second in range(first+1,len(visits)):
            shared=area & visits[first].valid & visits[second].valid
            if not np.any(shared):
                continue
            first_dry_second_wet=dry[first]&wet[second]
            first_wet_second_dry=wet[first]&dry[second]
            pairs[(first,second)]={
                "shared":int(np.count_nonzero(shared)),
                "first_dry_second_wet":first_dry_second_wet,
                "first_wet_second_dry":first_wet_second_dry,
                "expected_b_above":int(np.count_nonzero(first_dry_second_wet)),
                "expected_a_above":int(np.count_nonzero(first_wet_second_dry)),
            }
    return pairs


def _combinations(options, readings, pairs, limit_share):
    evidence=sum(item["expected_b_above"]+item["expected_a_above"] for item in pairs.values())
    allowed=limit_share*evidence
    found=[]
    for levels in product(*options):
        violations=0
        for (first,second),item in pairs.items():
            if levels[first]<levels[second]:
                violations+=item["expected_a_above"]
            elif levels[first]>levels[second]:
                violations+=item["expected_b_above"]
            else:
                violations+=item["expected_a_above"]+item["expected_b_above"]
        deviation=None
        if all(value is not None for value in readings):
            deviation=sum(abs(level-reading) for level,reading in zip(levels,readings,strict=True))
        found.append({
            "levels":tuple(levels),"violations":int(violations),"range_m":float(max(levels)-min(levels)),
            "deviation":deviation,"feasible":violations<=allowed,
        })
    return found, evidence


def _closest_rank(combo):
    deviation=combo["deviation"]
    return (deviation if deviation is not None else float("inf"),-combo["range_m"],combo["levels"])


def _widest_rank(combo):
    deviation=combo["deviation"]
    return (-combo["range_m"],deviation if deviation is not None else float("inf"),combo["levels"])


def _pick(feasible, policy):
    if not feasible:
        return None
    return min(feasible,key=_closest_rank if policy=="closest" else _widest_rank)


def _option_rows(visits, options, readings):
    return [
        {"capture":visit.label,"hand_copied_m":reading,"candidate_tide_m":list(levels)}
        for visit,levels,reading in zip(visits,options,readings,strict=True)
    ]


def _combo_rows(combos, policy):
    chosen=_pick([combo for combo in combos if combo["feasible"]],policy)
    ordered=sorted(combos,key=lambda item:(not item["feasible"],item["violations"],-item["range_m"]))
    rows=[]
    for index,combo in enumerate(ordered[:140]):
        rows.append({
            "combination":index+1,
            "feasible":"yes" if combo["feasible"] else "no",
            "selected":"yes" if combo is chosen else "",
            "levels":list(combo["levels"]),
            "range_m":rounded(combo["range_m"],4),
            "deviation_m":rounded(combo["deviation"],4) if combo["deviation"] is not None else None,
            "contradicting_pixels":combo["violations"],
        })
    return rows


def _selection_rows(visits, readings, feasible, policy):
    closest=_pick(feasible,"closest")
    widest=_pick(feasible,"widest")
    adopted=_pick(feasible,policy)
    rows=[]
    for index,(visit,reading) in enumerate(zip(visits,readings,strict=True)):
        rows.append({
            "capture":visit.label,"hand_copied_m":reading,
            "closest_m":rounded(closest["levels"][index],4) if closest else None,
            "widest_m":rounded(widest["levels"][index],4) if widest else None,
            "adopted_m":rounded(adopted["levels"][index],4) if adopted else None,
        })
    return rows


def _measurement_arrays(visits, pairs, levels):
    agree=np.zeros(visits[0].plane.shape,dtype=np.int32)
    conflict=np.zeros_like(agree)
    for (first,second),item in pairs.items():
        if levels[first]<levels[second]:
            consistent, opposing = item["first_dry_second_wet"], item["first_wet_second_dry"]
        elif levels[first]>levels[second]:
            consistent, opposing = item["first_wet_second_dry"], item["first_dry_second_wet"]
        else:
            consistent, opposing = None, item["first_dry_second_wet"]|item["first_wet_second_dry"]
        if consistent is not None:
            agree+=consistent
        conflict+=opposing
    totals=agree+conflict
    contrast=agree-conflict
    span=np.divide(contrast,totals,dtype=float,out=np.full(agree.shape,np.nan),where=totals>0)
    return span,totals,agree,conflict


def _conflict_rows(visits, pairs, levels):
    agree=np.zeros(visits[0].plane.shape,dtype=np.int32)
    oppose=np.zeros_like(agree)
    for (first,second),item in pairs.items():
        if levels[first]<levels[second]:
            consistent, opposing = item["first_dry_second_wet"], item["first_wet_second_dry"]
            order="first below second"
        elif levels[first]>levels[second]:
            consistent, opposing = item["first_wet_second_dry"], item["first_dry_second_wet"]
            order="second below first"
        else:
            consistent, opposing = None, item["first_dry_second_wet"]|item["first_wet_second_dry"]
            order="equal heights"
        if consistent is not None:
            agree+=consistent
        oppose+=opposing
    standing=(oppose>0) & (oppose>=agree)
    rows=[]
    if not np.any(standing):
        return rows
    labels,count=label(standing)
    for key in range(1,count+1):
        part=labels==key
        pixels=int(np.count_nonzero(part))
        if not pixels:
            continue
        y,x=np.nonzero(part)
        involved=[]
        for (first,second),item in pairs.items():
            if levels[first]<levels[second]:
                opposing=item["first_wet_second_dry"]
                order="first below second"
            elif levels[first]>levels[second]:
                opposing=item["first_dry_second_wet"]
                order="second below first"
            else:
                opposing=item["first_dry_second_wet"]|item["first_wet_second_dry"]
                order="equal heights"
            shared=int(np.count_nonzero(part&opposing))
            if shared:
                involved.append(f"{visits[first].label} / {visits[second].label} ({order}): {shared} px")
        rows.append({
            "position":len(rows)+1,"contradicting_pixels":pixels,
            "measured_relations":"; ".join(involved),
            "bounds":[int(x.min()),int(y.min()),int(x.max()),int(y.max())],
            "centre":[rounded(x.mean()),rounded(y.mean())],
        })
    return rows


def _parse_supplied(supplied, options, readings):
    feasible=[]
    for index,entry in enumerate(sequence(supplied,"Established tide combinations",1,4096)):
        levels=tuple(value_range(item,f"Established tide height {index+1}",-20,40)
                     for item in sequence(entry,f"Established tide combination {index+1}",len(options),len(options)))
        for visit,level in enumerate(levels):
            if not min(options[visit])-1e-9<=level<=max(options[visit])+1e-9:
                raise InputError("An established combination lies outside a visit's candidate tide heights.")
        feasible.append({
            "levels":levels,"violations":0,"range_m":float(max(levels)-min(levels)),
            "deviation":sum(abs(level-reading) for level,reading in zip(levels,readings,strict=True))
                        if all(value is not None for value in readings) else None,"feasible":True,
        })
    return feasible


def tide_combination_check(frames, params):
    visits=_observed(frames,params,3)
    options=_candidate_levels(visits,params)
    readings=_hand_readings(visits,params)
    polygon,area=read_polygon(params.get("points"),frames[0].shape)
    cutoff=value_range(params.get("water_threshold",.02),"Water-colour threshold",-.95,.95)
    margin=value_range(params.get("threshold_margin",.012),"Cue ambiguity",0,.3)
    limit=value_range(params.get("conflict_share",0),"Allowed contradicting share",0,1)
    policy=member(params.get("selection","closest"),("closest","widest"),"Tide-sheet selection")
    dry,wet=_cue_masks(visits,area,cutoff,margin)
    pairs=_pair_observations(dry,wet,visits,area)
    combos,_=_combinations(options,readings,pairs,limit)
    feasible=[combo for combo in combos if combo["feasible"]]
    chosen=_pick(feasible,policy)
    reference=chosen or min(combos,key=lambda item:item["violations"])
    levels=reference["levels"]
    span,totals,agree,conflict=_measurement_arrays(visits,pairs,levels)
    measured=totals>0
    contradiction=(totals>0) & (conflict>0) & (conflict>=agree)
    conflict_rows=_conflict_rows(visits,pairs,levels)
    chosen_visits=[]
    if chosen is not None:
        chosen_visits=[
            {"capture":visit.label,"hand_copied_m":reading,"tide_m":rounded(level,4)}
            for visit,level,reading in zip(visits,chosen["levels"],readings,strict=True)
        ]
    deviation_ready=all(value is not None for value in readings)
    return {
        "title":"Tide-staff combination fit","annotation":polygon.tolist(),
        "statistics":{
            "candidate_combinations":len(combos),"feasible_combinations":len(feasible),
            "hand_copied_readings":deviation_ready,"measured_positions":int(measured.sum()),
            "contradicting_positions":int(contradiction.sum()),
            "chosen_range_m":rounded(chosen["range_m"],4) if chosen else None,
            "chosen_deviation_m":rounded(chosen["deviation"],4) if chosen and chosen["deviation"] is not None else None,
        },
        "visit_options":_option_rows(visits,options,readings),
        "combinations":_combo_rows(combos,policy),
        "conflicts":conflict_rows,
        "tide_sheet":chosen_visits,
        "chosen":{"policy":policy,"visits":chosen_visits} if chosen_visits else None,
        "decision":{"usable":bool(feasible),
            "reason":"A consistent tide-staff assignment was found for all measured positions."
                     if feasible else
                     "No candidate tide-staff assignment agrees with the measured cue order; review the conflicting positions."},
        "legend":"Each visit uses one candidate height across the whole patch. A position is compared only where both original photographs measured it; missing support is excluded. The closest fit is the feasible set with the least total difference from the hand-copied readings; the widest uses the largest tide range, and a tie follows the hand-copied readings.",
    }, {"main":span,"support":measured,"uncertain":contradiction,
        "higher_water_cue":agree,"common_intervals":totals}


def tide_dry_evidence(frames, params):
    visits=_observed(frames,params,3)
    options=_candidate_levels(visits,params)
    readings=_hand_readings(visits,params)
    polygon,area=read_polygon(params.get("points"),frames[0].shape)
    cutoff=value_range(params.get("water_threshold",.02),"Water-colour threshold",-.95,.95)
    margin=value_range(params.get("threshold_margin",.012),"Cue ambiguity",0,.3)
    limit=value_range(params.get("conflict_share",0),"Allowed contradicting share",0,1)
    policy=member(params.get("selection","closest"),("closest","widest"),"Tide-sheet selection")
    if params.get("target_tide_m") in (None,""):
        raise InputError("Enter the tide-staff height to check in the new patch.")
    target=value_range(params.get("target_tide_m"),"Tide-staff height to check",-20,40)
    dry,wet=_cue_masks(visits,area,cutoff,margin)
    pairs=_pair_observations(dry,wet,visits,area)
    if params.get("combinations") is None:
        combos,_=_combinations(options,readings,pairs,limit)
        feasible=[combo for combo in combos if combo["feasible"]]
    else:
        feasible=_parse_supplied(params.get("combinations"),options,readings)
    adopted=_pick(feasible,policy)
    measured=np.zeros(area.shape,dtype=bool)
    for visit in visits:
        measured|=area & visit.valid & np.isfinite(visit.plane)
    proofs=np.zeros(area.shape,dtype=np.int16)
    for combo in feasible:
        proven=np.zeros(area.shape,dtype=bool)
        for index,level in enumerate(combo["levels"]):
            if level>=target:
                proven|=dry[index]
        proofs+=proven.astype(np.int16)
    count=len(feasible)
    always=measured & (count>0) & (proofs==count)
    partial=measured & (count>0) & (proofs>0) & (proofs<count)
    no_proof=measured & (count>0) & (proofs==0)
    unmeasured=area & ~measured
    adopted_dry=np.zeros(area.shape,dtype=bool)
    adopted_visit=np.zeros(area.shape,dtype=np.int16)
    adopted_visits=[]
    evidence_rows=[]
    if adopted is not None:
        attributed=np.zeros(area.shape,dtype=bool)
        for index,level in enumerate(adopted["levels"]):
            if level<target:
                continue
            first=dry[index] & ~attributed
            adopted_visit[first]=index+1
            attributed|=dry[index]
        adopted_dry=attributed
        for index,(visit,level,reading) in enumerate(zip(visits,adopted["levels"],readings,strict=True)):
            attributed_by_visit=int(np.count_nonzero(adopted_dry&(adopted_visit==index+1)))
            if attributed_by_visit:
                adopted_visits.append(visit.label)
            evidence_rows.append({
                "capture":visit.label,"hand_copied_m":reading,"adopted_tide_m":rounded(level,4),
                "at_or_above_check":bool(level>=target),
                "dry_positions_in_patch":int(np.count_nonzero(dry[index])),
                "positions_marked_by_this_visit":attributed_by_visit,
            })
    else:
        evidence_rows=[
            {"capture":visit.label,"hand_copied_m":reading,"adopted_tide_m":None,
             "at_or_above_check":False,"dry_positions_in_patch":int(np.count_nonzero(dry[index])),
             "positions_marked_by_this_visit":0}
            for index,(visit,reading) in enumerate(zip(visits,readings,strict=True))
        ]
    proof_share=np.divide(proofs,count,dtype=float,out=np.full(area.shape,np.nan),where=(count>0)&measured)
    usable=count>0
    return {
        "title":"Tide-staff dry-ground check","annotation":polygon.tolist(),
        "statistics":{
            "feasible_combinations":count,"measured_positions":int(measured.sum()),
            "proven_in_every_combination":int(always.sum()),
            "proven_in_some_combinations":int(partial.sum()),
            "no_dry_capture_above_check":int(no_proof.sum()),
            "not_captured_in_new_patch":int(unmeasured.sum()),
            "target_tide_m":rounded(target,4),
            "adopted_positions":int(adopted_dry.sum()),
        },
        "adopted_visits":[{"capture":label} for label in adopted_visits],
        "visit_options":_option_rows(visits,options,readings),
        "selection":_selection_rows(visits,readings,feasible,policy),
        "adopted":{"policy":policy,"visits":[
            {"capture":visit.label,"tide_m":rounded(level,4)}
            for visit,level in zip(visits,adopted["levels"],strict=True)
        ]} if adopted is not None else None,
        "evidence":evidence_rows,
        "decision":{"usable":usable,
            "reason":"Feasible tide-staff combinations are available for the dry-ground check."
                     if usable else
                     "No feasible tide-staff combination is available, so positions cannot be classed by height."},
        "legend":"A position counts only where an original photograph of the new patch actually measured it. Missing original support is never treated as dry ground. Every feasible combination must show dry ground at or above the checked height; adopted positions record which visit supplied that dry evidence.",
    }, {"main":proof_share,"support":measured & (count>0),"always_dry":always,"partial_dry":partial,
        "no_dry_proof":no_proof,"adopted_dry":adopted_dry,"gaps":unmeasured,"adopted_visit":adopted_visit}

