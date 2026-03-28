---
name: Plugin architecture and phased plan
description: LineTracer plugin architecture decisions, core loop design, and phased build plan agreed upon with user
type: project
---

Building from scratch (not forking old raster_tracer plugin) because the original is abandoned and has fundamental issues.

**Key design decisions:**
- Use QgsRasterDataProvider.block() instead of GDAL arrays (avoids _gdal_array dependency crashes)
- Support single-band (grayscale) and RGB rasters
- Support LineString and MultiLineString geometry types
- All internal work in pixel space; convert to map coords only at output (avoids CRS mismatch bugs)
- Use scipy.ndimage/skimage for pathfinding if available, with numpy fallback
- User picks trace color via color button/eyedropper (not sampled from click position)

**Why:** The old raster_tracer plugin crashes on modern QGIS (3.34+), has GDAL dependency issues, CRS bugs, and limited geometry support.

**Core loop:** User clicks → map_tool converts map→pixel coords → cost_raster builds cost grid via QgsRasterBlock → pathfinder runs least-cost path → result drawn as rubber band → committed to vector layer on confirmation.

**Phased plan:**
- Phase 1 (current): Click-to-click tracing, color picker dock, commits to LineString layer, undo support, RGB + grayscale
- Phase 2 (later): Live rubber band preview on hover, tolerance slider, edge-detection mode, snap to existing features

**How to apply:** All code should follow this architecture. Each file has one clear job as outlined in the file structure.
