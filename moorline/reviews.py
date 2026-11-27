"""Review saved coastal findings against the operation's actual evidence."""

from uuid import uuid4

import numpy as np

from .store import StaleRecord
from .transects import evidence_plane
from .values import InputError, integer, member, now_iso, record_id, text_value, value_range


STATES = ("verified", "retake", "note")


def eligibility(result, arrays):
    decision = result.report.get("decision")
    if isinstance(decision, dict) and decision.get("usable") is False:
        return {
            "eligible": False,
            "evidence_revision": result.fingerprint,
            "reason": decision.get("reason") or "The operation did not meet its measurement requirements.",
        }
    plane = arrays["main"]
    support = arrays["support"].astype(bool)
    usable = int(np.count_nonzero(support & np.isfinite(plane)))
    if usable < 4:
        return {
            "eligible": False, "evidence_revision": result.fingerprint,
            "reason": "Fewer than four valid measured pixels are saved with this finding.",
        }
    return {
        "eligible": True, "evidence_revision": result.fingerprint,
        "reason": "This saved finding has enough original evidence to be accepted.",
    }


def change_status(store, result_id, payload):
    result = store.find_result(result_id)
    store.verify_result_sources(result)
    planes = store.load_result_arrays(result)
    state = member(payload.get("status"), STATES, "Review decision")
    permission = eligibility(result, planes)
    if state == "verified" and not permission["eligible"]:
        raise InputError(permission["reason"])
    expected = integer(payload.get("revision", 0), "Previous review revision", 0, 100000)
    observer = text_value(payload.get("reviewer", ""), "Inspector initials", 50)
    note = text_value(payload.get("note", ""), "Review note", 700, required=state != "verified")
    identity = uuid4().hex
    latest = None
    with store.transaction() as conn:
        previous = conn.execute(
            "SELECT id,revision,status FROM review WHERE result_id=? ORDER BY revision DESC LIMIT 1",
            (result.id,),
        ).fetchone()
        revision = previous["revision"] if previous is not None else 0
        if revision != expected:
            raise StaleRecord("The review changed after this page opened. Reload before recording a decision.")
        if previous is not None:
            latest = previous["id"]
        if state == "note" and previous is not None:
            state = previous["status"]
        conn.execute(
            "INSERT INTO review VALUES (?,?,?,?,?,?,?,?)",
            (identity, result.id, latest, state, observer, note, now_iso(), revision + 1),
        )
    records = store.review_history(result.id)
    return {"record": next(item for item in records if item["id"] == identity), "eligibility": permission}


def review_directory(store, result):
    arrays = store.load_result_arrays(result)
    records = store.review_history(result.id)
    return {"history": records, "eligibility": eligibility(result, arrays), "decision": records[-1] if records else None}


def _route_reading(frame, cue, mask, limit):
    observed = frame.valid[mask]
    water = observed & (cue[mask] >= limit)
    missing = ~observed
    status = "interrupted" if water.any() else "unconfirmed" if missing.any() else "confirmed"
    hits = np.argwhere(mask & frame.valid & (cue >= limit))[:24]
    return {
        "status": status,
        "pixels": int(mask.sum()),
        "dry": int(np.count_nonzero(observed & ~water)),
        "water_like": int(np.count_nonzero(water)),
        "unmeasured": int(np.count_nonzero(missing)),
        "water_points": [[int(x), int(y)] for y, x in hits],
    }


def saved_pair_recheck(store, result, capture_id):
    """Read the two saved route lines on another same-grid original photo."""
    store.verify_result_sources(result)
    arrays = store.load_result_arrays(result)
    first, second = arrays.get("route_a"), arrays.get("route_b")
    if first is None or second is None or not first.any() or not second.any():
        raise InputError("This finding does not hold a saved pair of survey routes.")
    handle = store.find_capture(record_id(capture_id, "capture"), result.workspace_id)
    if handle.id in result.captures:
        raise InputError("Choose another original photo of the location, not the finding's own source capture.")
    frame = store.load_frame(handle)
    if frame.shape != first.shape:
        raise InputError("The chosen photo is not stacked on the saved finding's image grid.")
    limit = value_range(result.params.get("maximum_water_cue", .027), "Maximum water-colour cue", -.9, .9)
    cue = evidence_plane(frame)
    routes = [
        {"label": label, **_route_reading(frame, cue, mask.astype(bool), limit)}
        for label, mask in (("A", first), ("B", second))
    ]
    confirmed = all(route["status"] == "confirmed" for route in routes)
    if confirmed:
        reason = "Both saved routes still have full original dry evidence on this photo, so the pair can be verified as a dual route."
    else:
        summary = "; ".join(f"route {route['label']} is {route['status']}" for route in routes)
        reason = f"A dual route needs both saved routes confirmed on this photo; currently {summary}."
    return {
        "title": "Saved route pair recheck",
        "capture": {"id": handle.id, "name": handle.measurement.name, "capture_time": handle.measurement.captured_at},
        "water_cue_limit": limit,
        "routes": routes,
        "dual_route_confirmed": confirmed,
        "decision": {"usable": confirmed, "reason": reason},
        "legend": "Only the saved route pixels are read on the chosen photo; a nearby new line does not replace a saved route.",
    }
