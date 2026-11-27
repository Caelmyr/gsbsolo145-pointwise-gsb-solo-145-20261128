# Moorline · Coastal orthophoto survey

Moorline lets a coastal inspection team read original aerial photographs with their measured support and ground scale, make field comparisons and package selected visual evidence. It runs locally and shares no photos by default.

## Start

Run Docker Compose from this directory.

~~~sh
docker compose up --build -d
docker compose ps
~~~

Open http://127.0.0.1:8179. You can select another host port through MOORLINE_PORT. The named survey-evidence volume holds the local survey index and evidence objects. Use docker compose down to stop the service while retaining the volume.

For a local process use Python 3.11, install requirements.lock, then run python -m moorline.web. Set MOORLINE_DATA, MOORLINE_BIND and MOORLINE_PORT when you need a different data directory, address or port. An offline Python 3.11 wheel cache can live under .wheelhouse. Cached Python 3.11 base images can use DOCKER_BUILDKIT=0 under builds where the Docker registry is unavailable.

## Open a field strip

1. Open the built-in **Gannet Reach** strip. It is a synthetic exercise with five repeat aerial-like photographs, shifting tide cues, a creek, pools, vegetation and detector gaps.
2. Select an original photo and a measurement. Click original pixels for RGB, draw a covered area, or add trace vertices. Ground distances assume the entered ground sampling scale is valid for this already-rectified image. Preview a result and save it when its source supports the comparison.
3. Check stored findings and review status, replay them against the measured sources, and export a field archive, numeric grid, CSV table, or PDF sheet.

## Use cases

- Cross-shore profiles show measured colour cues and water/land crossing candidates by distance. The compare tool measures between two apparent crossings on a repeat sample.
- Ground cover ledgers read selected image regions and ground squares. Original masks stay separate from cue classifications.
- Measured channels, isolated pools, edge contrast, sediment ripple direction, and local colour differences support close inspection of field sites.
- Capture quality tools inspect luminance, original support, glint, shadows, focus, colour references and known length/area calibrations.
- Registration and adjacent-overlap tools compare repeat frames on a common image grid. Tide-order checks use recorded metadata and physically measured pixels.
- When an export's horizontal and vertical resampling differ, **Ground scale cross-check (separate axes)** tests each field-measured line against every supplied horizontal/vertical candidate pair. A line only takes part if it clears the original-photo coverage minimum; a pair stays viable only when at least three qualifying lines fall inside the allowed metre error and at most one other does not. All viable pairs are reported with the lines that conflict with each. No viable pair means no usable ground scale is saved. **Known-area calibration (separate axes)** reuses the same matched pairs on a new polygon: it checks cover first, then compares the polygon's geometric pixel area under each single pair against the field square-metre figure, separating the cases where every pair, only some pairs, or no pair is within tolerance and naming the pairs behind the smallest and largest areas. A horizontal choice from one combination is never mixed with a vertical choice from another. Ordinary photographs keep the original single-scale checks.

Upload supported 8-bit PNG, TIFF, JPEG or WebP files. An optional monochrome support mask must have the same dimensions after EXIF orientation. Source images support at most 750,000 pixels, a single dimension up to 1,024 and an upload limit of 18 MiB per image. Individual processing windows have tighter bounds where needed. The RGB methods describe visible evidence within that footprint. Recorded tides come from supplied survey notes rather than forecasts. Site scale, wetness/kind cues and planar registration rely on the survey's own calibration and context.

The tool's Additional parameters exposes structured reference geometry for trained ground-cover patches, known-distance marks and adjacent tiles. A checked exchange with original photo planes can be restored to a separate survey for independent review. Batch import uses captures.json with the paths and metadata of each image it lists.
