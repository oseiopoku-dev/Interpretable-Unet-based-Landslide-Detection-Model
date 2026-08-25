# Interactive-Map-with-OpenCV — Study Guide

Source of truth: the four Python files under
`Interactive_Map/GetCountryPolygons/` — `get_map.py`, `get_countries.py`,
`front_end_logic.py`, `flight_info_backend.py` — plus three checked-in
pickle files (`map.p` in three different folders, `countries.p`). There is
**no `requirements.txt`, no `src/map_detector.py`, no Docker setup, no
YOLO usage anywhere in the code** despite all four being mentioned in the
README's tech stack / usage instructions. The README's "Usage" section
(`python src/map_detector.py`) refers to a file that doesn't exist in this
repo — the real entry point is `GetCountryPolygons/front_end_logic.py`. Be
upfront about that gap if it comes up; don't describe Docker or YOLO as
part of the implementation, because neither is used.

Also worth flagging as a genuine correctness bug if it comes up: a
`__pycache__/` directory with compiled `.pyc` files is committed to the
repo (`GetCountryPolygons/__pycache__/`) — build artifacts that shouldn't
be under version control. And `get_countries.py` hardcodes an absolute,
machine-specific path (`/Users/nosei-opoku/Desktop/MyProjects/...`) for
loading `map.p`, so that script only runs as-is on the original author's
machine — a real portability bug I'd fix by making it a relative path or a
CLI argument like the other two scripts do correctly.

## What it does

A three-stage computer-vision pipeline that turns a physical printed map
plus a webcam into a touch-free, gesture-controlled interactive map. Stage
1 (`get_map.py`) calibrates the camera view to the physical map via a
manual 4-point click + perspective warp. Stage 2 (`get_countries.py`) lets
you manually trace and label country-boundary polygons on the warped
(bird's-eye) view, persisting them to disk. Stage 3 (`front_end_logic.py`)
runs the live app: it tracks a user's fingertip(s) via hand-landmark
detection, transforms the fingertip position into the calibrated map's
coordinate space, checks which labeled country polygon the fingertip is
inside, and — when two fingers land on two different countries
simultaneously — calls a small geocoding/distance backend
(`flight_info_backend.py`) to overlay estimated flight distance and time
between them directly on the video feed.

## Architecture / how it works (as implemented)

### Stage 1 — `get_map.py`: calibration

`mousepoints()` is an OpenCV mouse callback (`cv2.setMouseCallback`) that
records up to 4 click points into a global `points` array. Once 4 points
are collected, `warpImage(image, pts, size=(1920,1080))` computes a
perspective transform (`cv2.getPerspectiveTransform`) mapping those 4
arbitrary quadrilateral corners (the physical map's corners as seen by the
webcam, at whatever angle it's mounted) to a clean axis-aligned
1920×1080 rectangle (`cv2.warpPerspective`), producing a bird's-eye view.
The 4 points are pickled to `../GetCornerPoints/map.p`. This script is
run once, interactively, to calibrate a given camera/map physical setup —
it's a manual calibration tool, not something that runs at app time.

### Stage 2 — `get_countries.py`: labeling regions of interest

Loads the calibrated `map.p` points, re-applies `warpImage` on each live
frame to get the same bird's-eye view, and lets the user click points to
build up a polygon (`current_polygon`), press `s` to save it under a typed
country name (appending `[polygon_points, name]` to a `polygons` list),
`d` to undo the last saved polygon, and `w` to persist all polygons to
`countries.p`. `calculate_centroid()` averages a polygon's point
coordinates to know where to draw that country's name label. This uses
`cvzone.HandTrackingModule.HandDetector` for hand tracking even though
polygon points are actually captured via mouse clicks here — the hand
detector import/instantiation in this file appears unused for its stated
purpose in this script (mouse clicks are what build `current_polygon`);
that's worth acknowledging as leftover/copy-paste code from the final
app rather than claiming gesture input drives labeling — it doesn't.

### Stage 3 — `front_end_logic.py`: the live app

This is the actual "product" — `main()` runs the capture loop:
1. `warpImage(img, map_points)` produces both the warped view and the
   perspective matrix for this frame.
2. `cvzone.HandDetector` (`maxHands=2`) finds up to two hands per frame.
3. `get_finger_locations()` extracts each detected hand's index-fingertip
   landmark (`lmList[8]`, MediaPipe's standard index-fingertip landmark ID
   under the hood via `cvzone`), draws a marker on the raw frame, and maps
   that point into warped-map coordinates via `warp_single_point()` — a
   manual homogeneous-coordinate perspective transform
   (`[x,y,1] · matrix`, then divide by the homogeneous `w` term) applied
   per-point, as an alternative to calling `cv2.perspectiveTransform` on a
   batch (which is what the earlier `get_countries.py` script uses
   instead — two different ways of doing the same warp are used across
   the two scripts, worth knowing if asked to compare them).
4. `create_overlay_image()` checks, for each detected fingertip, whether
   it falls inside any saved country polygon via
   `cv2.pointPolygonTest(polygon, point, False) >= 0` (a `False` measureDist
   flag means it only returns sign, not distance — enough for
   inside/outside testing, cheaper than requesting the actual distance).
   A matched country's polygon gets filled on a separate overlay layer,
   and if exactly two fingertips are down, a connecting line is drawn
   between them.
5. `inverse_warp_image()` warps the overlay (which was drawn in the
   1920×1080 bird's-eye map space) *back* into the original camera
   frame's perspective — the inverse of Stage 1's transform, built by
   swapping the `getPerspectiveTransform` argument order — then blends it
   onto the real camera feed with `cv2.addWeighted` so the highlighted
   countries appear correctly skewed/overlaid on the actual physical map
   as seen by the camera, not on a flat rectangle.
6. If exactly two countries are simultaneously touched, `add_info_box()`
   calls `flight_info_backend.get_flight_info()` and draws a black
   info-box with the two country names, computed flight distance, and
   flight time directly onto the frame with `cv2.putText`.

### `flight_info_backend.py`: geocoding + physics-lite estimate

`get_country_coordinates()` hits the free Nominatim (OpenStreetMap)
geocoding API (`nominatim.openstreetmap.org/search?country=...`) for a
country's lat/lon, with an in-memory `coordinate_cache` dict to avoid
repeat lookups for the same country and a `time.sleep(1)` between
uncached calls specifically to respect Nominatim's usage policy (Nominatim
asks for max 1 request/second from a given client). `calculate_distance()`
uses `geopy.distance.distance()` (defaults to the geodesic/ellipsoidal
Karney distance, not a flat-Earth approximation) to get great-circle
distance in km. `estimate_flight_time()` is a hand-built, deliberately
simple model: base cruise speed of 800 km/h, reduced by up to 20% as the
average absolute latitude of the two points approaches the poles
(`speed_factor = 1 - (avg_lat/90) * 0.2`), plus a flat +0.5 hours for
takeoff/landing. This is a physically-motivated toy heuristic (real
long-haul cruise speeds are roughly in the 800-900 km/h range, and winds/
jet-stream effects do vary with latitude), not a real flight-planning
model — no accounting for actual routing, wind direction, aircraft type,
or layovers.

## Why these tools/libraries

- **OpenCV (`cv2`)** — the whole project's reason to exist; perspective
  warping (`getPerspectiveTransform`/`warpPerspective`), point-in-polygon
  testing (`pointPolygonTest`), drawing primitives (`polylines`,
  `fillPoly`, `putText`, `circle`), and video capture (`VideoCapture`) are
  all core, well-suited OpenCV operations for this problem — no part of
  this needed a heavier CV framework.
- **`cvzone.HandTrackingModule.HandDetector`** (a MediaPipe wrapper) for
  hand/fingertip tracking instead of hand-rolling a detector or training a
  custom one — correct call. Hand landmark detection is a solved,
  well-optimized problem; MediaPipe's hand model (which `cvzone` wraps)
  runs in real time on CPU and gives 21 hand landmarks including the
  index fingertip out of the box. Training a custom detector (the
  README's "Ultralytics YOLO (optional)" mention) would be redoing
  solved work for no accuracy benefit on a fixed task like "find the
  index fingertip," and in fact YOLO isn't actually used anywhere in the
  code — it's listed in the README as an unused/optional alternative, not
  something implemented.
- **`pickle`** for persisting calibration points and country polygons —
  reasonable for small, trusted, locally-generated Python objects (plain
  tuples/lists/numpy arrays) in a personal project; the standard caveat
  applies that pickle files shouldn't be loaded from an untrusted source
  since unpickling can execute arbitrary code, but that's a non-issue
  here since these are self-generated calibration files, not
  user-supplied input.
- **Nominatim/OpenStreetMap for geocoding, over Google Maps/other paid
  APIs** — free, no API key required, sufficient accuracy for
  country-level (not street-level) lookups, which is exactly the
  granularity this feature needs. The tradeoff is Nominatim's strict
  usage policy (1 req/sec, no bulk usage) — correctly respected here via
  the `time.sleep(1)` — and no SLA/uptime guarantee, which would matter
  more for a production deployment than a demo/kiosk project.
- **`geopy.distance`** instead of a hand-rolled haversine formula — gets
  you the more accurate ellipsoidal (Vincenty/Karney) distance calculation
  for free instead of the simpler great-circle-sphere approximation,
  which is a small but real accuracy win for essentially no extra effort.

## Key functions to be able to explain

**1. `warpImage(image, pts, size=(1920, 1080))`** (`get_map.py`) — the
core perspective-correction primitive reused by every other script.
```python
matrix = cv2.getPerspectiveTransform(original_points, destination_points)
warpedOutput = cv2.warpPerspective(image, matrix, (size[0], size[1]))
```

**2. `mousepoints(event, x, y, flags, params)`** (`get_map.py`) — captures
the 4 physical-map corner points via mouse clicks during calibration.
```python
if event == cv2.EVENT_LBUTTONDOWN and counter < 4:
    points[counter] = x, y
    counter += 1
```

**3. `calculate_centroid(Polygon)`** (`get_countries.py`) — averages
polygon vertex coordinates to place a country's name label.
```python
sum_x = np.sum(polygon_array[:, 0])
sum_y = np.sum(polygon_array[:, 1])
return int(sum_x / length), int(sum_y / length)
```

**4. `warp_single_point(point, matrix)`** (`front_end_logic.py`) — manual
homogeneous-coordinate perspective transform for a single fingertip point.
```python
homogenous_point = np.array([*point, 1], dtype=np.float32)
homogenous_point_transformed = np.dot(matrix, homogenous_point)
return homogenous_point_transformed[:2] / homogenous_point_transformed[2]
```

**5. `create_overlay_image(polygons, warped_tips, img_overlay)**` — the
actual hit-testing logic: is a fingertip inside a labeled country?
```python
if cv2.pointPolygonTest(np.array(polygon, np.int32), warped_tip, False) >= 0:
    cv2.fillPoly(img_overlay, [np.array(polygon)], color=(255, 0, 0))
    detected_countries.append(name)
```

**6. `inverse_warp_image(img_overlay, pts, image)`** — warps the highlight
overlay back from the flat bird's-eye map space into the original,
skewed camera perspective, then blends it onto the live frame.
```python
transformation = cv2.getPerspectiveTransform(destination_points, original_points)
warped_overlay = cv2.warpPerspective(img_overlay, transformation, (image.shape[1], image.shape[0]))
return cv2.addWeighted(image, 1, warped_overlay, 0.65, 0)
```

**7. `get_country_coordinates(country_name)`** (`flight_info_backend.py`)
— cached Nominatim geocoding lookup with rate-limit compliance.
```python
url = f"https://nominatim.openstreetmap.org/search?country={country_name}&format=json"
...
time.sleep(1)  # Respect Nominatim usage policy
```

**8. `estimate_flight_time(distance_km, lat1, lat2)`** — the hand-built
flight-time heuristic.
```python
speed_factor = 1 - (avg_lat / 90) * 0.2
avg_speed = 800 * speed_factor
flight_hours = distance_km / avg_speed
return flight_hours + 0.5
```

## Known weaknesses / what I'd do differently

- **README overstates the tech stack.** Docker, YOLO, and a
  `src/map_detector.py` entry point are all mentioned but not present or
  used in the actual code. I'd fix the README to describe
  `GetCountryPolygons/front_end_logic.py` as the real entry point and drop
  the unused-dependency claims, or actually add a `requirements.txt` and
  Dockerfile if I wanted those claims to be true.
- **Hardcoded absolute, machine-specific path** in `get_countries.py`
  (`/Users/nosei-opoku/Desktop/MyProjects/Interactive_Map/GetCornerPoints/
  map.p`) — this script literally cannot run on any other machine without
  editing the source. Trivial fix: a relative path or a CLI arg, the way
  `front_end_logic.py` already does it correctly (`MAP_FILE_PATH =
  "map.p"`).
- **Committed `__pycache__/` build artifacts** — should be gitignored,
  not checked in.
- **`get_countries.py` imports and instantiates `HandDetector` but doesn't
  actually use it for polygon tracing** (tracing is mouse-click driven) —
  dead/leftover code that I should either remove or, if the intent was to
  eventually let you trace polygons with your finger instead of a mouse,
  actually wire up.
- **No automated calibration or map-corner detection.** Every setup
  requires a human to manually click 4 corners and manually trace every
  country boundary by hand, one at a time, with no undo beyond "delete the
  last saved polygon." For anything beyond a handful of fixed regions on
  one specific physical map, this doesn't scale — I'd want either
  ArUco/fiducial-marker-based automatic corner detection for calibration,
  or an image-processing step (edge/contour detection) to semi-automate
  polygon tracing from a printed map's visible borders.
- **Single-webcam, single-threaded, blocking `cv2.imshow` loop** — no
  frame-rate handling, no dropped-frame recovery beyond the basic "retry
  if capture fails" check in `get_map.py`; not resilient to camera
  disconnects mid-session in the other two scripts.
- **The flight-time model is a simplification I'd label as a toy, not a
  real estimate** — no wind/jet-stream direction (only a latitude-based
  magnitude adjustment, which ignores that tailwinds and headwinds differ
  by direction of travel, not just distance from the equator), no actual
  routing around restricted airspace, no distinction between aircraft
  types. Fine for an illustrative info-box overlay, not something I'd
  present as an accurate flight planner.
- **Two fingertip-mapping code paths that do the same job differently**
  (`get_countries.py` uses batched `cv2.perspectiveTransform`,
  `front_end_logic.py` uses a manually-written homogeneous-coordinate
  `warp_single_point`) — I'd consolidate to one shared utility function
  instead of two independent implementations that happen to agree.
- **No tests at all**, automated or otherwise — everything here was
  validated by manually running the interactive loop and eyeballing the
  overlay.
- **Nominatim has no error handling for malformed/empty responses beyond
  the `if data:` truthiness check** — a country name Nominatim can't
  resolve, or a network failure, returns `None` and silently skips the
  flight-info box with no user-facing message explaining why.

## Likely interview questions about this repo

**Q: Walk me through what happens, end to end, from a raw webcam frame to
the highlighted-country overlay on screen.**
A: Every frame gets perspective-warped into a flat, calibrated bird's-eye
view of the map using the 4 corner points saved during calibration. In
parallel, MediaPipe (via `cvzone`) finds hand landmarks on the *raw*
(unwarped) frame and I pull out the index fingertip for up to two hands. I
transform each raw fingertip coordinate into the warped map's coordinate
space using the same perspective matrix (via a manual homogeneous-
coordinate multiply), and test it against every saved country polygon with
`cv2.pointPolygonTest`. Any matched country gets filled on a blank overlay
image, drawn in the warped/flat coordinate space. That overlay then gets
warped *back* into the original camera's skewed perspective — the inverse
transform — and alpha-blended onto the real camera frame, so the
highlight appears correctly aligned with the physical map as the camera
actually sees it, not floating on a flat rectangle.

**Q: Why do the map-corner calibration and country-polygon tracing as
separate manual one-time scripts instead of building it into the live
app?**
A: Because both only need to happen once per physical setup (camera
position + printed map), not on every run. Baking them into the live loop
would mean re-clicking four corners and re-tracing every country boundary
every single time you start the app, which is a much worse UX for
something meant to run repeatedly, e.g. as a kiosk. Persisting to pickle
files means calibration is a one-time cost.

**Q: Why perspective transform instead of, say, training a model to
directly localize a fingertip's map region?**
A: The map's regions are fixed and known in advance — I already have exact
polygon boundaries from manual tracing, so this is a deterministic
geometry problem, not a learning problem. A perspective transform plus
point-in-polygon test is exact, has zero training cost, and is trivially
debuggable. Training a model to do the same job would need labeled
examples for every camera angle/lighting condition and would still be
solving a problem that has a closed-form geometric answer.

**Q: What's the biggest limitation if this had to work as a real museum
kiosk, not a demo?**
A: The fully manual calibration and polygon-tracing workflow. Right now,
if the camera or map physically shifts even slightly, someone has to
re-run the calibration script and re-trace every country by hand. A real
deployment would need automatic corner detection (fiducial markers or
edge detection) so recalibration doesn't require a person with domain
knowledge of the codebase, plus some resilience to a camera disconnecting
or a frame failing to capture beyond the basic retry loop that's there
now.

**Q: How would a country boundary that's concave, or has an enclave
(a country entirely inside another), be handled by `pointPolygonTest`?**
A: `cv2.pointPolygonTest` works correctly for concave (non-convex)
polygons in general — it's not restricted to convex shapes. But an enclave
would be a real problem: polygons are stored as a flat list checked in
whatever order they were saved, so if a fingertip lands inside both an
enclave and its surrounding country's polygon, both would test positive
independently and `create_overlay_image` would append both to
`detected_countries` — there's no "innermost polygon wins" or hole-cutout
logic. That's a real gap I hadn't tested against; a fix would be either
explicit polygon nesting/precedence or checking smallest-area match first.

**Q: Why cache geocoded coordinates but not the computed flight
info/distance itself?**
A: The coordinate lookup is the part that hits an external network API
with a strict rate limit (Nominatim's 1 req/sec policy), so that's the
expensive, rate-limited resource worth caching — once a country's
coordinates are known, they never change. The distance/flight-time
calculation itself is cheap, local math (`geopy.distance` plus a small
formula), so there's no real cost to recomputing it every time two
fingertips land on two countries; caching it wouldn't meaningfully help
performance and would add complexity for no benefit.
