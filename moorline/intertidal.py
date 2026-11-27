"""Observed changes in colour cues at registered beach-survey positions."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from .cover import metres_sq, share
from .spatial import read_polygon, warp
from .transects import evidence_plane
from .values import InputError, instant, mapping, rounded, sequence, value_range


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
