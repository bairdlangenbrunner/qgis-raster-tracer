# QGIS Raster Tracer — Project Instructions for Claude Code

## What this project is

A QGIS Python plugin for semi-automatic digitizing of linear features (pipelines, utilities, contours) on raster maps. The user clicks anchor points on a visible line in a raster image, and the plugin automatically traces the line between those points and commits the result to a vector layer.

The goal is to replicate the behavior of ArcGIS ArcScan's "Vectorization Trace tool," which follows the **centerline** of raster features in a semi-automated fashion, pausing at intersections for the user to choose a direction.

## Repository layout

```
qgis-raster-tracer/
├── __init__.py              # Plugin entry point
├── linetracer.py            # Main plugin class, toolbar, menu
├── linetracer_dock.py       # Dock widget (layer selectors, color, tolerance, start/stop)
├── linetracer_dock.ui       # Qt Designer UI for the dock
├── map_tool.py              # QgsMapTool subclass: click handling, rubber band, segment chain, undo, commit
├── cost_raster.py           # *** BEING REWRITTEN *** Cost surface generation + coordinate transforms
├── pathfinder.py            # Dijkstra / skimage.graph.route_through_array pathfinding
├── metadata.txt             # QGIS plugin metadata
├── resources.qrc            # Qt resource file
├── icons/                   # Toolbar icons
└── testing/                 # Test utilities
```

## Current status and the problem being solved

The plugin scaffold works: dock widget, map tool interaction (click → trace → rubber band → undo → commit) are all functional. **The core problem is that traces wander off the line centerline and hug edges.** This is because the current `cost_raster.py` uses a contrast-based cost surface where every "dark enough" pixel has similar cost, so Dijkstra takes the geometrically shortest path through the foreground rather than following the center.

## Architecture of the fix: skeleton-based tracing

Replace the current cost function pipeline in `cost_raster.py` with a skeleton-based approach:

### New pipeline (replaces `_build_feature_score`, `_score_to_cost`, `_corridor_penalty`, `_arcscan_*` functions)

1. **Binarize** — Compute Euclidean RGB color distance from each pixel to `target_color`. Threshold using `tolerance` (e.g., `mask = color_distance < tolerance * 255`). This replaces the grayscale contrast scoring.

2. **Morphological cleanup** — Apply `scipy.ndimage.binary_closing` with a disk structuring element (radius 2–3) to bridge small gaps. Then `binary_opening` (radius 1) to remove isolated noise. This replaces `_arcscan_foreground_mask`.

3. **Skeletonize** — Call `skimage.morphology.skeletonize(mask)` to thin the foreground to a 1-pixel-wide centerline. This is the key step that was missing — it guarantees the path follows the center of the line, not an edge.

4. **Build cost grid from skeleton** — Set skeleton pixels to cost `1.0`, other foreground pixels to `50.0`, background pixels to `10000.0`. The path will strongly prefer the skeleton (centerline) but can briefly leave it to bridge small gaps.

5. **Remove corridor penalty** — The `_corridor_penalty` function fights curved lines and is no longer needed. The skeleton constrains the path naturally.

6. **Cache the skeleton** — Compute skeleton once when user starts tracing or changes raster/color/tolerance. Cache it. Each click pair just slices the cached skeleton to a local window and runs Dijkstra. Invalidate cache on layer change, color change, or tolerance change.

### What to keep unchanged

- **`pathfinder.py`** — The Dijkstra / `route_through_array` logic is correct. No changes needed.
- **`map_tool.py`** — Click handling, rubber band preview, segment chaining, undo, right-click commit. All good.
- **`linetracer.py`** and **`linetracer_dock.py`** — Plugin scaffolding and UI. Keep as-is.
- **Coordinate conversion functions** in `cost_raster.py` — `map_to_layer_pixel`, `pixel_to_layer_map`, `_map_to_raster_pixel`, `_raster_pixel_to_map`, and the freehand equivalents. These are correct.
- **`block_to_array`** — The QgsRasterBlock → numpy conversion helper. Keep it.
- **`_read_window_rgb`** — The windowed raster reading function. Keep it (adjust if needed to work with the cached skeleton).
- **`_snap_to_foreground`** — Keep, but snap to the skeleton mask instead of the foreground mask.

### Functions to remove or replace

- `_build_feature_score` → Replace with simple RGB color distance binarization
- `_score_to_cost` → Replace with skeleton-based cost assignment
- `_corridor_penalty` → Remove entirely
- `_arcscan_foreground_score` → Remove (replaced by skeletonize)
- `_arcscan_foreground_mask` → Remove (replaced by morphological cleanup + skeletonize)
- `_centerline_cost` → Remove (the skeleton IS the centerline; no need for a box-blur proxy)
- `_box_blur` → Can remove if not used elsewhere (morphological ops replace it)
- `_normalize01` → Can remove if not used in new pipeline

### Updated `build_cost_grid` function signature

The public API of `build_cost_grid` should remain the same so `map_tool.py` doesn't need changes:

```python
def build_cost_grid(raster_layer, pixel_start, pixel_end, target_color, tolerance, padding=100, settings=None):
    """Returns (cost_grid, local_start, local_end, offset)"""
```

Internally it should:
1. Check the skeleton cache — recompute if stale
2. Slice the cached skeleton + foreground mask to the local window (with padding)
3. Snap start/end to nearest skeleton pixel
4. Build local cost grid from skeleton slice
5. Return cost grid + local coordinates + offset

## Dependencies

- `numpy` — already used
- `scikit-image` (`skimage.morphology.skeletonize`, `skimage.graph.route_through_array`) — already optionally imported in `pathfinder.py`; QGIS ships with it on most platforms
- `scipy.ndimage` (`binary_closing`, `binary_opening`) — ships with QGIS

If `skimage` is not available, fall back to a simpler approach: use `scipy.ndimage` morphological thinning, or fall back to the current contrast-based cost surface with a warning.

## Target raster types

The plugin should work with:
- Color pipeline/utility maps (colored lines on varied backgrounds)
- Aerial/satellite imagery (features visible as color-distinct lines)
- PDF-based maps loaded as raster (scanned engineering drawings)
- Scanned B&W engineering drawings

The color-distance binarization handles all of these cases — the user picks the target color via the dock widget's color picker.

## Code style

- Python 3.9+ (QGIS 3.x Python environment)
- Type hints are welcome but not required
- Use `QgsMessageLog` for debug/warning messages
- Follow existing code conventions in the repo (snake_case, docstrings on public functions)

## Testing

- No automated tests exist yet
- Manual testing is done by symlinking the repo into the QGIS plugins directory and reloading
- The README contains a manual test checklist — follow it after making changes
- Test with at least: a dark-line-on-white-background scan, a colored pipeline map, and an aerial image with visible linear features

## Performance considerations

- Skeleton computation on large rasters can be slow. The windowed approach (padding around click points) helps, but caching the skeleton for the full raster extent is better for repeated tracing.
- For very large rasters (>10000x10000 pixels), consider computing the skeleton on a downsampled version and then mapping coordinates back.
- The `QgsTask` background task pattern (see mkondratyev85/raster_tracer's `astar.py` for reference) can be used if skeleton computation blocks the UI.