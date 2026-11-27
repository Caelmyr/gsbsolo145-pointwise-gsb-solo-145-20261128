"""Local ground cover, habitat patch contrast and surveyed edge gradients."""

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, label

from .colour import local_average, wavelength_indices
from .cover import metres_sq, share, summaries
from .spatial import distance_to_invalid, read_polygon
from .values import InputError, integer, rounded, value_range


def _plant_field(frame, params):
    cues=wavelength_indices(frame.rgb)
    data=cues["green"]
    limit=value_range(params.get("plant_floor",.11),"Vegetation cue threshold",-.7,.8)
    max_shadow=value_range(params.get("minimum_luma",.035),"Darkness limit",.001,.75)
    known=frame.valid & (cues["brightness"]>=max_shadow)
    return data,known,limit


def patch_density(frame,params):
    polygon,query=read_polygon(params.get("points"),frame.shape)
    field,known,cutoff=_plant_field(frame,params)
    radius=value_range(params.get("density_radius",5),"Patch averaging radius",1,35)
    limit=value_range(params.get("minimum_density",.42),"Minimum supported patch density",.02,1)
    pixels=known & query
    stems=pixels & (field>=cutoff)
    contrast,present=local_average(stems.astype(float),pixels,radius,.62)
    fitness=pixels & present
    active=fitness & (contrast>=limit)
    names,count=label(active)
    scale=frame.metadata.mm_per_pixel
    rows=summaries(names,contrast,scale,minimum=5)
    return {
        "title":"Vegetation patch density","annotation":polygon.tolist(),
        "statistics":{
            "identified_pixels":int(stems.sum()),"measured_local_area":int(fitness.sum()),
            "dense_patch_count":int(count),"dense_m2":rounded(metres_sq(active.sum(),scale),6),
            "visible_patch_density":share(stems.sum(),pixels.sum()),
        },
        "patches":rows,
        "legend":"This is a visible greenness measure within the selected detector footprint, not a botanical classification.",
    },{"main":np.where(fitness,contrast,np.nan),"support":fitness,"vegetation":active,"source_plant_mask":stems}


def _control_distance(core, width, spacing):
    dilated=binary_dilation(core,iterations=max(1,int(np.ceil(width/spacing))))
    offset=distance_to_invalid(~core,spacing)
    return dilated & ~core & (offset<=width)


def habitat_margin(frame,params):
    polygon,area=read_polygon(params.get("points"),frame.shape)
    field,known,cutoff=_plant_field(frame,params)
    inner=value_range(params.get("inner_width_m",.20),"Required measured interior (m)",0,8)
    outer=value_range(params.get("outer_width_m",.3),"Neighbour comparison distance (m)",.03,8)
    selected=known & area
    plants=selected & (field>=cutoff)
    units=frame.metadata.mm_per_pixel/1000
    distance=distance_to_invalid(plants,units)
    retained=plants & (distance>=inner)
    collar=_control_distance(retained,outer,units) & selected
    mixed=plants & collar
    non_plant=collar & ~plants
    values=field[retained]
    other=field[non_plant]
    return {
        "title":"Vegetation edge margin","annotation":polygon.tolist(),
        "statistics":{
            "core_pixels":int(retained.sum()),"collar_pixels":int(collar.sum()),
            "greenness_in_core":rounded(np.median(values),5) if len(values) else None,
            "greenness_outside":rounded(np.median(other),5) if len(other) else None,
            "greenness_collar_share":share(mixed.sum(),collar.sum()),
            "missing_pixels":int((area&~known).sum()),
        },
        "legend":"The margin is tied to physical pixel size and excludes unmeasured support.",
    },{"main":np.where(selected,distance,np.nan),"support":selected,"vegetation":retained,"edge":collar}


def marked_patch_similarity(frame,params):
    primary,area=read_polygon(params.get("points"),frame.shape)
    reference,source=read_polygon(params.get("reference"),frame.shape)
    at=source & frame.valid
    if at.sum()<8:
        raise InputError("Use a second surveyed reference patch with enough original measurements.")
    indices=wavelength_indices(frame.rgb)
    values=np.stack([indices["green"],indices["blue"],indices["colourfulness"],indices["brightness"]],axis=-1)
    median=np.median(values[at],axis=0)
    ranges=np.maximum(.02,1.4826*np.median(np.abs(values[at]-median),axis=0))
    distance=np.sqrt(np.sum(((values-median)/ranges)**2,axis=2))
    cutoff=value_range(params.get("deviation_limit",3),"Similarity threshold",.2,14)
    valid=frame.valid&area
    fit=valid&(distance<=cutoff)
    return {
        "title":"Reference-mark habitat similarity","annotation":primary.tolist(),"reference_outline":reference.tolist(),
        "statistics":{
            "reference_pixels":int(at.sum()),"comparison_pixels":int(valid.sum()),"similar_pixels":int(fit.sum()),
            "measured_match_share":share(fit.sum(),valid.sum()),
        },
        "channels":[{"cue":cue,"reference":rounded(x,5),"variation":rounded(y,5)}
            for cue,x,y in zip(("Green","Blue","Colourfulness","Brightness"),median,ranges,strict=True)],
        "legend":"The selected source mark anchors four visible image cues.",
    },{"main":np.where(valid,distance,np.nan),"support":valid,"vegetation":fit,"selection":at}
