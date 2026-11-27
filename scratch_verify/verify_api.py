#!/usr/bin/env python3 -I
"""Integration checks for the ridge tools through the Flask workbench API."""

import io
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

import numpy as np
from PIL import Image

from moorline.web import create_app


def fail(name, detail=""):
    print("FAIL", name, detail)
    fail.count += 1


fail.count = 0


def expect(name, condition, detail=""):
    print(("PASS" if condition else "FAIL"), name, detail)
    if not condition:
        fail.count += 1


app = create_app(data_root="/tmp/moorline_ridge_it")
client = app.test_client()

# Build a synthetic 240x200 ripple photo with horizontal ridges and a gap.
y, x = np.indices((200, 240), dtype=float)
field = np.full((200, 240, 3), 128.0)
top = (y >= 25) & (y <= 85)
bottom = (y >= 115) & (y <= 175)
wave = 0.22 * np.cos(2 * np.pi * (y - 6.0) / 24.0)
for channel in range(3):
    field[..., channel] = np.where(top | bottom, 128 + 255 * wave, field[..., channel])
rgb = np.rint(np.clip(field, 0, 255)).astype(np.uint8)
valid = np.ones((200, 240), dtype=np.uint8) * 255
valid[95:105, :] = 0
photo = io.BytesIO()
Image.fromarray(rgb).save(photo, format="PNG")
photo.seek(0)
mask = io.BytesIO()
Image.fromarray(valid).save(mask, format="PNG")
mask.seek(0)

ws = client.post("/api/workspaces", json={"title": "Ridge IT", "location": "bench"})
expect("workspace created", ws.status_code == 201, str(ws.status_code))
ws_id = ws.get_json()["id"]

up = client.post(
    f"/api/workspaces/{ws_id}/captures",
    data={"photo": (photo, "ridge.png"), "support": (mask, "support.png"),
          "name": "Ridge frame", "mm_per_pixel": "65"},
    content_type="multipart/form-data",
)
expect("capture uploaded", up.status_code == 201, str(up.get_json()))
capture_id = up.get_json()["id"]

tools = client.get("/api/tools").get_json()["tools"]
expect("ridge-spacing registered", "ridge-spacing" in tools)
expect("ridge-check registered", "ridge-check" in tools)
expect("ridge tool metadata", tools["ridge-spacing"]["group"] == "Sediment")

windows = [
    [[40, 25], [200, 25], [200, 85], [40, 85]],
    [[40, 115], [200, 115], [200, 175], [40, 175]],
]
spacing_payload = {
    "operation": "ridge-spacing", "captures": [capture_id],
    "params": {"windows": windows, "coarse_spacing_px": 24.0, "fine_spacing_px": 12.0,
               "minimum_undulation": 0.05, "phase_tolerance_radians": 0.35},
}
preview = client.post(f"/api/workspaces/{ws_id}/measure", json=spacing_payload)
expect("spacing preview 200", preview.status_code == 200, str(preview.get_json())[:200])
preview_data = preview.get_json()["report"]
expect("preview has two candidates", len(preview_data["candidates"]) == 2)

spacing_payload["save"] = True
saved = client.post(f"/api/workspaces/{ws_id}/measure", json=spacing_payload)
expect("spacing save 201", saved.status_code == 201, str(saved.get_json())[:200])
saved_json = saved.get_json()
spacing_result_id = saved_json["id"]
expect("saved selection present", saved_json["report"]["selection"] is not None)

# Reproduction must match exactly.
repro = client.post(f"/api/results/{spacing_result_id}/reproduce", json={})
expect("reproduce matches", repro.status_code == 200 and repro.get_json()["match"], str(repro.get_json())[:200])

# Layers endpoint should expose the boolean selection plane.
layers = client.get(f"/api/results/{spacing_result_id}/layers")
expect("selection layer listed", "selection" in layers.get_json()["layers"], str(layers.get_json()))

view = client.get(f"/api/results/{spacing_result_id}/view.png?layer=selection")
expect("layer view renders", view.status_code == 200 and view.mimetype == "image/png")

# Now the transect check referencing the saved spacing record.
transect_payload = {
    "operation": "ridge-check", "captures": [capture_id],
    "params": {"points": [[120, 20], [120, 190]], "minimum_brightness_difference": 0.05,
               "spacing_result_id": spacing_result_id},
    "save": True,
}
t = client.post(f"/api/workspaces/{ws_id}/measure", json=transect_payload)
expect("transect with saved record 201", t.status_code == 201, str(t.get_json())[:200])
tjson = t.get_json()
expect("transect basis is saved record",
       tjson["report"]["statistics"]["spacing_basis"] == "saved spacing record")
expect("transect found supported ridges",
       tjson["report"]["statistics"]["supported_ridges"] >= 4, str(tjson["report"]["statistics"]))
ridge_result_id = tjson["id"]

# Manual transect parameters without a record.
manual = client.post(f"/api/workspaces/{ws_id}/measure", json={
    "operation": "ridge-check", "captures": [capture_id],
    "params": {"points": [[120, 20], [120, 190]], "spacing_m": 1.56,
               "normal_direction_degrees": 90.0, "phase_pixels": 6.0,
               "minimum_brightness_difference": 0.05},
})
expect("manual transect 200", manual.status_code == 200, str(manual.get_json())[:200])
expect("manual basis recorded", manual.get_json()["report"]["statistics"]["spacing_basis"] == "manual parameters")

# Referencing a foreign / wrong-type record must be a 400.
bad = client.post(f"/api/workspaces/{ws_id}/measure", json={
    "operation": "ridge-check", "captures": [capture_id],
    "params": {"points": [[120, 20], [120, 190]], "spacing_result_id": spacing_result_id[:-1] + ("0" if spacing_result_id[-1] != "0" else "1")},
})
expect("unknown spacing record rejected", bad.status_code in (400, 404), str(bad.status_code))

# CSV export of the ridges table.
csv_resp = client.get(f"/api/results/{ridge_result_id}/table.csv?name=ridges")
expect("ridges CSV export", csv_resp.status_code == 200 and b"classification" in csv_resp.data)

# Findings listing and field sheet still work with the new operations.
listing = client.get(f"/api/workspaces/{ws_id}/results")
expect("results listing contains both", len(listing.get_json()["results"]) == 2)
sheet = client.post(f"/api/workspaces/{ws_id}/field-sheet.pdf", json={"results": [spacing_result_id, ridge_result_id]})
expect("field sheet PDF", sheet.status_code == 200 and sheet.mimetype == "application/pdf", str(sheet.status_code))

# Validation: fine >= coarse must be rejected.
bad_params = client.post(f"/api/workspaces/{ws_id}/measure", json={
    "operation": "ridge-spacing", "captures": [capture_id],
    "params": {"windows": windows, "coarse_spacing_px": 12.0, "fine_spacing_px": 24.0},
})
expect("fine>=coarse rejected", bad_params.status_code == 400)

# Validation: only one window rejected.
one_window = client.post(f"/api/workspaces/{ws_id}/measure", json={
    "operation": "ridge-spacing", "captures": [capture_id],
    "params": {"windows": [windows[0]], "coarse_spacing_px": 24.0, "fine_spacing_px": 12.0},
})
expect("single window rejected", one_window.status_code == 400)

# Existing tools still work unchanged (spectrum and distance).
spectrum = client.post(f"/api/workspaces/{ws_id}/measure", json={
    "operation": "spectrum", "captures": [capture_id],
    "params": {"points": windows[0], "minimum_cycle_pixels": 4, "maximum_cycle_pixels": 50},
})
expect("existing spectrum tool works", spectrum.status_code == 200, str(spectrum.get_json())[:150])
distance = client.post(f"/api/workspaces/{ws_id}/measure", json={
    "operation": "distance", "captures": [capture_id],
    "params": {"points": [[30, 30], [90, 30]]},
})
expect("existing distance tool works", distance.status_code == 200, str(distance.get_json())[:150])

print()
print("INTEGRATION FAILURES:", fail.count)
sys.exit(1 if fail.count else 0)
