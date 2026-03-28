# qgis-raster-tracer

A QGIS plugin for semi-automatic digitizing of linear features on raster maps.

## Current status

This repository currently contains an early working scaffold:

- QGIS plugin entry point and plugin metadata
- Dock widget for raster layer, line layer, trace color, and tolerance
- Least-cost path tracing between clicked anchor points
- Rubber-band preview, segment chaining, segment undo, and feature commit

It has not yet been runtime-verified inside QGIS from this shell session.

## Development install

QGIS loads Python plugins from your user plugin directory, not directly from an arbitrary repo folder. For local development on macOS, the usual plugin path is:

```text
~/Library/Application Support/QGIS/QGIS3/profiles/default/python/plugins/
```

To test this plugin, place or symlink this repo into that directory with the folder name `qgis-raster-tracer`, then restart QGIS and enable the plugin in Plugin Manager.

If you prefer a symlink:

```bash
ln -s "/Users/baird/Dropbox/_git_ALL/_github-repos-personal/projects/qgis-raster-tracer" \
  "$HOME/Library/Application Support/QGIS/QGIS3/profiles/default/python/plugins/qgis-raster-tracer"
```

## Manual test checklist

Use this sequence for the first real QGIS test.

1. Start QGIS and enable `Raster Tracer` in Plugin Manager.
2. Confirm the plugin adds a toolbar button and a `Raster Tracer` menu entry.
3. Open the dock and verify the raster and vector layer selectors appear.
4. Load a georeferenced raster layer with a visible dark line to trace.
5. Load or create an editable line vector layer in the same project.
6. Choose the raster layer and line layer in the dock.
7. Leave the trace color at black for the first test unless the target line is another color.
8. Click `Start Tracing`.
9. Left-click once on the target line to set a start anchor.
10. Left-click a second point farther along the same visible line.
11. Confirm a red preview line appears between the two anchors.
12. Left-click again to extend the trace with another segment.
13. Press `Delete` or `Backspace` and confirm only the most recent segment is removed.
14. Right-click and confirm a line feature is added to the target layer.
15. Stop tracing and confirm the map tool deactivates cleanly.

## Expected behavior

- Clicking outside the selected raster should show a warning instead of tracing to the raster edge.
- If no path can be found, the dock status should suggest trying a closer endpoint or higher tolerance.
- Right-click should save the traced line only when at least two points exist.
- Closing or hiding the dock should stop tracing.

## Current limitations

- The icon is a placeholder.
- No automated tests exist yet.
- The cost function is intentionally simple and may need tuning for noisy scans or multi-colored source imagery.
- There is no path simplification, snapping, or background task execution yet.
- The plugin currently assumes the raster is readable through `QgsRasterDataProvider.block()`.

## Good first debug checks

If the plugin loads but tracing fails, check these first:

- The selected target layer is a line layer, not points or polygons.
- The target layer can enter edit mode.
- The clicked points are inside the raster extent.
- The chosen trace color roughly matches the visible feature.
- The tolerance is high enough for the raster's contrast and scan quality.

If the plugin does not appear in QGIS at all, check:

- the repo is in the QGIS plugin directory
- the folder name is correct
- `metadata.txt` is present
- QGIS Python errors in the QGIS log panel
