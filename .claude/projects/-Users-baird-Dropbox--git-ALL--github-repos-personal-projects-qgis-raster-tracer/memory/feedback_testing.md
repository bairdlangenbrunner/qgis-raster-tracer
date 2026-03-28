---
name: Run tests before delivering changes
description: User expects tests to be written and run to catch issues before they hit QGIS at runtime
type: feedback
---

Always write and run tests for changes to core logic (cost_raster, pathfinder, etc.) before delivering.

**Why:** User got a runtime error in QGIS ("Could not snap one or both clicks onto an eligible raster line") that could have been caught by a unit test with synthetic data. Debugging inside QGIS is slow and frustrating.

**How to apply:** After modifying numpy/algorithmic code, create or update tests in `testing/` that exercise the pipeline with synthetic raster data (no QGIS dependency needed for pure-numpy functions). Run them before declaring work complete.
