"""Open-connection checks on wet marks in an orthophoto."""

from collections import deque
from math import hypot

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, label

from .cover import metres_sq, summaries
from .spatial import image_points, read_polygon
from .transects import evidence_plane
from .values import InputError, integer, rounded, value_range


def candidate_water(frame, area, limit):
    data = evidence_plane(frame)
    valid = frame.valid & area
    return data, valid, valid & (data >= limit)


def _rim(inside):
    return inside & ~binary_erosion(inside)


def classify_basins(frame, params):
    outline, area = read_polygon(params.get("points"), frame.shape)
    cutoff = value_range(params.get("water_threshold", .025), "Water-colour threshold", -.9, .95)
    minimum = integer(params.get("minimum_pixels", 14), "Minimum water footprint", 2, 10000)
    plane, valid, wet = candidate_water(frame, area, cutoff)
    labels, count = label(wet)
    shoreline = _rim(area)
    edges = binary_dilation(area & ~frame.valid, iterations=1)
    connection = set(np.unique(labels[shoreline & wet])) - {0}
    missing = (set(np.unique(labels[edges & wet])) - {0}) - connection
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    selected = sizes >= minimum
    selected[0] = False
    basin = selected[labels] & ~np.isin(labels, sorted(connection | missing))
    tidal = wet & np.isin(labels, sorted(connection))
    undefined = wet & np.isin(labels, sorted(missing))
    scale = frame.metadata.mm_per_pixel
    rows = summaries(labels * selected[labels], plane, scale, minimum)
    for row in rows:
        key = row["patch"]
        row["observed_relation"] = "open boundary" if key in connection else "touches unknown support" if key in missing else "isolated within measured area"
    return {
        "title":"Water mark connectivity","annotation":outline.tolist(),
        "statistics":{
            "measured_area_m2":rounded(metres_sq(valid.sum(), scale), 6),
            "isolated_water_m2":rounded(metres_sq(basin.sum(), scale), 6),
            "open_water_m2":rounded(metres_sq(tidal.sum(), scale), 6),
            "unknown_link_water_m2":rounded(metres_sq(undefined.sum(), scale), 6),
            "supported_pixels":int(valid.sum()),
        },
        "ground_marks":rows,
        "legend":"Water-colour patches touching the selected boundary may continue outside the survey. An unmeasured rim gives an unknown connection.",
    }, {"main":np.where(valid,plane,np.nan),"support":valid,"water":basin,"uncertain":undefined,"category":labels}


def connected_from(wet, seed):
    iy, ix = seed
    if not wet[iy, ix]:
        return np.zeros_like(wet)
    connected, _ = label(wet)
    return connected == connected[iy, ix]


def active_fronts(wet, start):
    if not wet[start]:
        return np.full(wet.shape,np.inf), {}
    rows, columns = wet.shape
    q = deque([start])
    measure = np.full(wet.shape, np.inf)
    measure[start] = 0.0
    prior = {}
    while q:
        y, x = q.popleft()
        for dy, dx in ((-1,0),(1,0),(0,-1),(0,1)):
            yy, xx = y + dy, x + dx
            if not (0 <= yy < rows and 0 <= xx < columns and wet[yy,xx] and not np.isfinite(measure[yy,xx])):
                continue
            measure[yy, xx] = measure[y,x] + 1.0
            prior[yy,xx] = (y,x)
            q.append((yy,xx))
    return measure,prior


def check_channel(frame, params):
    outline, area = read_polygon(params.get("points"), frame.shape)
    marks = image_points(params.get("markers"), frame.shape, "Channel marks", 2, 2)
    start, end = [tuple(v[::-1].astype(int).clip((0,0),(frame.shape[0]-1,frame.shape[1]-1))) for v in marks.round()]
    if start==end:
        raise InputError("Mark two different channel locations.")
    cutoff = value_range(params.get("water_threshold", .018), "Channel-colour threshold", -.95, .95)
    plane, valid, wet = candidate_water(frame, area, cutoff)
    if not (wet[start] and wet[end]):
        raise InputError("Both shown channel marks must have measured water-like colour.")
    paths, parent = active_fronts(wet, start)
    possible = bool(np.isfinite(paths[end]))
    trajectory = [end]
    if possible:
        while trajectory[-1] in parent:
            trajectory.append(parent[trajectory[-1]])
        trajectory.reverse()
    else:
        trajectory = []
    mask = np.zeros(frame.shape,dtype=bool)
    for pixel in trajectory:
        mask[pixel] = True
    along = np.isfinite(paths)
    unspecified = area & ~frame.valid & binary_dilation(along)
    unit = frame.metadata.mm_per_pixel/1000
    return {
        "title":"Channel continuity",
        "annotation":outline.tolist(),
        "geometry":[[int(x),int(y)] for y,x in trajectory[:600]],
        "statistics":{
            "connected":possible,"reachable_wet_pixels":int(along.sum()),"walked_m":rounded(paths[end]*unit) if possible else None,
            "plausible_missing_edge_px":int(unspecified.sum()),
            "direct_m":rounded(np.linalg.norm(marks[1]-marks[0])*unit),
        },
        "legend":"This checks measured water-like pixels only, with horizontal and vertical adjacency.",
    }, {"main":np.where(valid,plane,np.nan),"support":valid,"path":mask,"uncertain":unspecified}
