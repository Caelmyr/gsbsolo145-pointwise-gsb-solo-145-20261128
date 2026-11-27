"""Trace readably measured survey paths between two marked locations."""

from collections import defaultdict, deque
from math import hypot
import heapq

import numpy as np

from .colour import wavelength_indices
from .spatial import distance_to_invalid, image_points, read_polygon
from .transects import evidence_plane
from .values import InputError, member, rounded, value_range


PAIRING = ("single", "keep-suggested", "min-total")
DUAL_SELECTION_LIMIT = 160


def measured_route(weights, active, start, finish, visit_limit=120000):
    rows, cols=active.shape
    frontier=[(0.0,start)]
    cost={start:0.0}
    predecessor={}
    delta=[(dy,dx,hypot(dy,dx)) for dy in (-1,0,1) for dx in (-1,0,1) if dx or dy]
    while frontier:
        score,(y,x)=heapq.heappop(frontier)
        if score>cost.get((y,x),np.inf):
            continue
        if (y,x)==finish:
            result=[finish]
            while result[-1] in predecessor:
                result.append(predecessor[result[-1]])
            return result[::-1],score
        if len(cost)>visit_limit:
            raise InputError("Choose endpoints in a smaller original survey area.")
        for dy,dx,step in delta:
            j,i=y+dy,x+dx
            if not (0<=j<rows and 0<=i<cols and active[j,i]):
                continue
            if dy and dx and not(active[j,x] and active[y,i]):
                continue
            proposed=score+step*(weights[j,i]+weights[y,x])/2
            if proposed>=cost.get((j,i),np.inf):
                continue
            cost[(j,i)] = proposed
            predecessor[(j,i)] = (y,x)
            heapq.heappush(frontier,(proposed,(j,i)))
    return [],None


def grid_route(weights, active, start, finish, blocked=None, visit_limit=120000):
    """Least-cost route stepping only between four-direction neighbours."""
    rows, cols = active.shape
    allowed = active if blocked is None else active & ~blocked
    if not (allowed[start] and allowed[finish]):
        return [], None
    frontier = [(0.0, start)]
    cost = {start: 0.0}
    predecessor = {}
    while frontier:
        score, (y, x) = heapq.heappop(frontier)
        if score > cost.get((y, x), np.inf):
            continue
        if (y, x) == finish:
            result = [finish]
            while result[-1] in predecessor:
                result.append(predecessor[result[-1]])
            return result[::-1], score
        if len(cost) > visit_limit:
            raise InputError("Choose endpoints in a smaller original survey area.")
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            j, i = y + dy, x + dx
            if not (0 <= j < rows and 0 <= i < cols and allowed[j, i]):
                continue
            proposed = score + (weights[j, i] + weights[y, x]) / 2
            if proposed >= cost.get((j, i), np.inf):
                continue
            cost[(j, i)] = proposed
            predecessor[(j, i)] = (y, x)
            heapq.heappush(frontier, (proposed, (j, i)))
    return [], None


def _four_connected(path):
    return all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(path, path[1:]))


def _disjoint_pair(weights, active, start, finish):
    """Two four-connected routes that share only the endpoints, at least combined cost."""
    pixels = [tuple(pixel) for pixel in np.argwhere(active)]
    slot = {pixel: k for k, pixel in enumerate(pixels)}
    graph = [[] for _ in range(2 * len(pixels))]

    def arc(source, target, capacity, price):
        forward = [target, capacity, price, len(graph[target])]
        backward = [source, 0, -price, len(graph[source])]
        graph[source].append(forward)
        graph[target].append(backward)
        return forward

    for k, pixel in enumerate(pixels):
        arc(2 * k, 2 * k + 1, 2 if pixel in (start, finish) else 1, 0.0)
    crossings = []
    for k, (y, x) in enumerate(pixels):
        for dy, dx in ((1, 0), (0, 1)):
            neighbour = (y + dy, x + dx)
            if neighbour not in slot:
                continue
            price = (weights[y, x] + weights[neighbour]) / 2
            crossings.append((k, arc(2 * k + 1, 2 * slot[neighbour], 1, price)))
            crossings.append((slot[neighbour], arc(2 * slot[neighbour] + 1, 2 * k, 1, price)))
    source, sink = 2 * slot[start], 2 * slot[finish]
    potential = [0.0] * len(graph)
    flow = 0
    while flow < 2:
        dist = [np.inf] * len(graph)
        parent = [None] * len(graph)
        dist[source] = 0.0
        queue = [(0.0, source)]
        while queue:
            score, u = heapq.heappop(queue)
            if score > dist[u] + 1e-9:
                continue
            for k, edge in enumerate(graph[u]):
                if edge[1] <= 0:
                    continue
                v = edge[0]
                proposed = score + edge[2] + potential[u] - potential[v]
                if proposed < dist[v] - 1e-9:
                    dist[v] = proposed
                    parent[v] = (u, k)
                    heapq.heappush(queue, (proposed, v))
        if not np.isfinite(dist[sink]):
            break
        for u in range(len(graph)):
            if np.isfinite(dist[u]):
                potential[u] += dist[u]
        v = sink
        while v != source:
            u, k = parent[v]
            edge = graph[u][k]
            edge[1] -= 1
            graph[v][edge[3]][1] += 1
            v = u
        flow += 1
    if flow < 2:
        return []
    onward = defaultdict(list)
    for k, edge in crossings:
        if edge[1] == 0:
            onward[pixels[k]].append(pixels[edge[0] // 2])
    routes = []
    for _ in range(2):
        path = [start]
        while path[-1] != finish:
            options = onward[path[-1]]
            if not options or len(path) > len(pixels):
                raise RuntimeError("The disjoint route flow could not be traced.")
            path.append(options.pop())
        routes.append(path)
    return routes


def _paired_routes(pairing, weights, proposed_area, origin, destination, found):
    if not (proposed_area[origin] and proposed_area[destination]):
        return [], None
    if pairing == "keep-suggested" and found and _four_connected(found):
        blocked = np.zeros_like(proposed_area)
        for pixel in found[1:-1]:
            blocked[pixel] = True
        partner, _ = grid_route(weights, proposed_area, origin, destination, blocked=blocked)
        if partner and set(partner) != set(found):
            return [found, partner], "kept-suggested"
    pair = _disjoint_pair(weights, proposed_area, origin, destination)
    if pair:
        return pair, "minimum-combined"
    single, _ = grid_route(weights, proposed_area, origin, destination)
    return ([single] if single else []), None


def route_envelope(active, mark):
    targets=np.zeros_like(active)
    if not active[mark]:
        return targets
    todo=deque([mark])
    targets[mark]=True
    rows,cols=active.shape
    while todo:
        y,x=todo.popleft()
        for j,i in ((y+1,x),(y-1,x),(y,x+1),(y,x-1)):
            if 0<=j<rows and 0<=i<cols and active[j,i] and not targets[j,i]:
                targets[j,i]=True
                todo.append((j,i))
    return targets


def _route_length(path, mm_per_pixel):
    points = np.array(path, dtype=float).reshape((-1, 2))
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum() * mm_per_pixel / 1000)


def _route_cost(weights, path):
    total = 0.0
    for (y0, x0), (y1, x1) in zip(path, path[1:]):
        total += hypot(y1 - y0, x1 - x0) * (weights[y0, x0] + weights[y1, x1]) / 2
    return total


def _trace(path):
    return [[int(x), int(y)] for y, x in path[:1000]]


def photo_route(frame,params):
    polygon,zone=read_polygon(params.get("points"),frame.shape)
    both=image_points(params.get("markers"),frame.shape,"Survey endpoint",2,2)
    shape=frame.shape
    origin,destination=[
        tuple(np.rint([[v[1],v[0]]]).astype(int).reshape(2).clip([0,0],[shape[0]-1,shape[1]-1])) for v in both
    ]
    if origin==destination:
        raise InputError("Choose two different endpoints for the survey path.")
    pairing=member(params.get("pairing","single"),PAIRING,"Route pairing")
    if pairing!="single":
        span=polygon.max(axis=0)-polygon.min(axis=0)
        if span[0]>DUAL_SELECTION_LIMIT or span[1]>DUAL_SELECTION_LIMIT:
            raise InputError("Dual routing currently serves selections with a bounding box of at most 160 × 160 pixels.")
    cue=evidence_plane(frame)
    slope=value_range(params.get("maximum_water_cue",.027),"Maximum water-colour cue",-.9,.9)
    clearance=value_range(params.get("minimum_clearance_m",.07),"Proposed minimum image clearance",0,150)
    mm=frame.metadata.mm_per_pixel
    covered=zone & frame.valid
    ground=covered & (cue<slope)
    margin=distance_to_invalid(ground,mm/1000)
    proposed_area=ground & (margin>=clearance)
    weights=1+.25/np.maximum(.03,margin)
    found=[]
    equivalent=None
    if proposed_area[origin] and proposed_area[destination]:
        found,equivalent=measured_route(weights,proposed_area,origin,destination)
    linked=route_envelope(proposed_area,origin)
    covered_route=np.zeros(shape,dtype=bool)
    for pixel in found:
        covered_route[pixel]=True
    points=np.array(found,dtype=float).reshape((-1,2))
    distance=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()*mm/1000)
    floor=margin[covered_route]
    trace=[[int(x),int(y)] for y,x in found[:1000]]
    statistics={
        "measured_ground_pixels":int(ground.sum()), "connected_original_pixels":int(linked.sum()),
        "measured_route_available":bool(found),"route_m":rounded(distance) if found else None,
        "original_margin_m":rounded(floor.min(),4) if len(floor) else None,
        "cost":rounded(equivalent,4) if equivalent is not None else None,
    }
    if pairing=="single":
        return {
            "title":"Measured survey strip", "annotation":polygon.tolist(), "geometry":trace,
            "statistics":statistics,
            "legend":"The measurement proposes a route only in the selected original image. It does not assess travel conditions.",
        }, {"main":np.where(covered,margin,np.nan),"support":covered,"path":covered_route,"gaps":zone & ~frame.valid}
    routes,strategy=_paired_routes(pairing,weights,proposed_area,origin,destination,found)
    masks=[]
    entries=[]
    for label,path in zip("AB",routes):
        mask=np.zeros(shape,dtype=bool)
        for pixel in path:
            mask[pixel]=True
        masks.append(mask)
        entries.append({
            "label":label, "pixels":len(path), "route_m":rounded(_route_length(path,mm)),
            "original_margin_m":rounded(margin[mask].min(),4), "cost":rounded(_route_cost(weights,path),4),
        })
    union=np.zeros(shape,dtype=bool)
    for mask in masks:
        union|=mask
    statistics.update({
        "route_count":len(routes), "dual_route_available":len(routes)==2, "pair_strategy":strategy,
        "second_route_m":entries[1]["route_m"] if len(entries)==2 else None,
        "paired_route_m":rounded(_route_length(routes[0],mm)+_route_length(routes[1],mm)) if len(routes)==2 else None,
    })
    if len(routes)==2:
        if strategy=="kept-suggested":
            reason="The familiar suggested route is compliant and pairs with a disjoint second route; the pair shares only the two endpoints."
        elif pairing=="keep-suggested":
            reason="The familiar suggested route could not be paired, so both routes were re-found together across the whole selection at the least combined cost."
        else:
            reason="Both routes were chosen together at the least combined measured cost; the pair shares only the two endpoints."
        decision={"usable":True,"reason":reason}
    elif routes:
        decision={"usable":False,"reason":"Only one compliant dry route connects these endpoints in the selection; no disjoint second route exists, so only a single route is possible."}
    elif proposed_area[origin] and proposed_area[destination]:
        decision={"usable":False,"reason":"No four-direction compliant dry route connects these endpoints in the selection."}
    else:
        decision={"usable":False,"reason":"An endpoint does not fall on dry, evidenced, margin-passing ground in the selection."}
    empty=np.zeros(shape,dtype=bool)
    report={
        "title":"Measured survey strip", "annotation":polygon.tolist(),
        "geometry":_trace(routes[0]) if routes else [],
        "paired_geometry":_trace(routes[1]) if len(routes)==2 else [],
        "statistics":statistics, "routes":entries, "decision":decision,
        "legend":"The measurement proposes routes only in the selected original image; it does not assess travel conditions. Dual routes step between four-direction neighbours on dry, evidenced, margin-passing pixels and share only the two endpoints.",
    }
    planes={
        "main":np.where(covered,margin,np.nan), "support":covered, "path":union,
        "route_a":masks[0] if masks else empty, "route_b":masks[1] if len(masks)>1 else empty,
        "gaps":zone & ~frame.valid,
    }
    return report,planes


def line_of_sight(frame,params):
    from .spatial import along_line,sample
    marks=image_points(params.get("markers"),frame.shape,"Evidence endpoints",2,2)
    scale=frame.metadata.mm_per_pixel/1000
    pitch=value_range(params.get("pitch_m",max(scale,.005)),"Station pitch (m)",.001,20)
    profile=along_line(marks,pitch/scale,frame.metadata.mm_per_pixel)
    width=value_range(params.get("min_clearance_m",.08),"Station margin (m)",0,120)
    water=evidence_plane(frame)
    valid=frame.valid & (water<.08)
    margin=distance_to_invalid(valid,scale)
    distance, support=sample(margin,valid,profile.pixels,.98)
    usable=np.isfinite(distance)&(distance>=width)
    rows=[]
    for station,length,observed,clearance in zip(profile.pixels,profile.distances,usable,distance,strict=True):
        rows.append({"position":[rounded(x,3) for x in station],"distance_m":rounded(length/1000,4),
                     "supported_margin_m":rounded(clearance,4),"enough_margin":bool(observed)})
    return {
        "title":"Transect clearance profile","annotation":marks.tolist(),
        "statistics":{"intervals":len(usable),"enough_margin":int(usable.sum()),"need_more_photo_evidence":int((~usable).sum())},
        "stations":rows,
        "legend":"Each station needs measured ground-like support around the indicated trail.",
    },{"main":np.where(frame.valid,margin,np.nan),"support":frame.valid}
