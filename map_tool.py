from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QColor
from qgis.core import (
    QgsCoordinateTransform,
    QgsFeature,
    QgsGeometry,
    QgsPointXY,
    QgsProject,
    QgsWkbTypes,
)
from qgis.gui import QgsMapToolEmitPoint, QgsRubberBand

from .cost_raster import build_cost_grid
from .pathfinder import find_path


class TracerMapTool(QgsMapToolEmitPoint):
    """Map tool that traces lines between clicks on a raster layer."""

    def __init__(self, canvas, dock_widget, iface):
        super().__init__(canvas)
        self.canvas = canvas
        self.dock = dock_widget
        self.iface = iface

        # Accumulated path points (map coordinates) across chained segments
        self.path_points = []
        self.segment_breaks = []
        # Last anchor in *raster pixel* coordinates
        self.last_anchor_pixel = None
        # Last anchor in *map* coordinates
        self.last_anchor_map = None

        # Rubber band for visual feedback
        self.rubber_band = QgsRubberBand(canvas, QgsWkbTypes.LineGeometry)
        self.rubber_band.setColor(QColor(255, 0, 0, 180))
        self.rubber_band.setWidth(2)

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------

    def _project_to_raster_transform(self, raster_layer):
        return QgsCoordinateTransform(
            self.canvas.mapSettings().destinationCrs(),
            raster_layer.crs(),
            QgsProject.instance(),
        )

    def _raster_to_project_transform(self, raster_layer):
        return QgsCoordinateTransform(
            raster_layer.crs(),
            self.canvas.mapSettings().destinationCrs(),
            QgsProject.instance(),
        )

    def _map_to_pixel(self, map_point, raster_layer):
        """Convert a map coordinate (project CRS) to raster pixel (row, col)."""
        transform = self._project_to_raster_transform(raster_layer)
        raster_point = transform.transform(map_point)

        extent = raster_layer.extent()
        if not extent.contains(raster_point):
            return None

        width = raster_layer.width()
        height = raster_layer.height()
        if width <= 0 or height <= 0:
            raise ValueError("Selected raster layer has invalid dimensions.")

        x_res = extent.width() / width
        y_res = extent.height() / height

        col = int((raster_point.x() - extent.xMinimum()) / x_res)
        row = int((extent.yMaximum() - raster_point.y()) / y_res)

        # Clamp to valid range
        col = max(0, min(col, width - 1))
        row = max(0, min(row, height - 1))
        return (row, col)

    def _pixel_to_map(self, row, col, raster_layer):
        """Convert raster pixel (row, col) to map coordinate (project CRS)."""
        extent = raster_layer.extent()
        width = raster_layer.width()
        height = raster_layer.height()
        x_res = extent.width() / width
        y_res = extent.height() / height

        x = extent.xMinimum() + (col + 0.5) * x_res
        y = extent.yMaximum() - (row + 0.5) * y_res
        raster_point = QgsPointXY(x, y)

        transform = self._raster_to_project_transform(raster_layer)
        return transform.transform(raster_point)

    # ------------------------------------------------------------------
    # Mouse / keyboard events
    # ------------------------------------------------------------------

    def canvasPressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._handle_left_click(event)
        elif event.button() == Qt.RightButton:
            self._commit_and_reset()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self._reset()
        elif event.key() in (Qt.Key_Backspace, Qt.Key_Delete):
            self._undo_last_segment()

    # ------------------------------------------------------------------
    # Click handling
    # ------------------------------------------------------------------

    def _handle_left_click(self, event):
        raster_layer = self.dock.get_raster_layer()
        vector_layer = self.dock.get_vector_layer()

        if not raster_layer or not vector_layer:
            self.dock.set_status("Select both a raster layer and a line layer first.")
            self.iface.messageBar().pushWarning(
                "Raster Tracer", "Select both a raster and a vector layer first."
            )
            return

        map_point = self.toMapCoordinates(event.pos())
        try:
            pixel = self._map_to_pixel(map_point, raster_layer)
        except Exception as exc:
            self.dock.set_status(f"Could not transform click to raster coordinates: {exc}")
            self.iface.messageBar().pushWarning(
                "Raster Tracer", f"Could not read raster coordinates: {exc}"
            )
            return

        if pixel is None:
            self.dock.set_status("Click inside the selected raster extent to add an anchor.")
            self.iface.messageBar().pushWarning(
                "Raster Tracer", "Click is outside the selected raster layer."
            )
            return

        if self.last_anchor_pixel is None:
            # First click — set the starting anchor
            self.last_anchor_pixel = pixel
            self.last_anchor_map = map_point
            self.path_points.append(map_point)
            self.segment_breaks = [0]
            self.dock.set_status("Start point set. Left-click another point to trace a segment.")
            self._update_rubber_band()
            return

        # Subsequent click — trace from last anchor to here
        target_color = self.dock.get_trace_color()
        tolerance = self.dock.get_tolerance()

        try:
            cost, local_start, local_end, offset = build_cost_grid(
                raster_layer, self.last_anchor_pixel, pixel, target_color, tolerance
            )
            path = find_path(cost, local_start, local_end)
        except Exception as exc:
            self.dock.set_status(f"Tracing failed: {exc}")
            self.iface.messageBar().pushWarning(
                "Raster Tracer", f"Tracing failed: {exc}"
            )
            return

        if path is None:
            self.dock.set_status("No path found. Try a closer endpoint or a higher tolerance.")
            self.iface.messageBar().pushWarning(
                "Raster Tracer", "No path found between anchor points."
            )
            return

        # Convert path pixels back to map coordinates
        # path is in local (windowed) coords — add offset to get full-raster coords
        segment_points = []
        for pr, pc in path:
            full_row = pr + offset[0]
            full_col = pc + offset[1]
            segment_points.append(
                self._pixel_to_map(full_row, full_col, raster_layer)
            )

        # Append segment (skip the first point to avoid duplicates)
        self.path_points.extend(segment_points[1:])
        self.segment_breaks.append(len(self.path_points) - 1)

        # Update anchor for chaining
        self.last_anchor_pixel = pixel
        self.last_anchor_map = map_point

        self.dock.set_status(
            "Segment traced. Left-click to continue, right-click to save, Delete to undo."
        )
        self._update_rubber_band()

    # ------------------------------------------------------------------
    # Commit / reset
    # ------------------------------------------------------------------

    def _commit_and_reset(self):
        """Commit the accumulated path as a feature and reset."""
        if len(self.path_points) < 2:
            self.dock.set_status("Trace canceled.")
            self._reset()
            return

        vector_layer = self.dock.get_vector_layer()
        if not vector_layer:
            self.dock.set_status("No target line layer selected.")
            self._reset()
            return

        if vector_layer.geometryType() != QgsWkbTypes.LineGeometry:
            self.dock.set_status("Selected target layer must be a line layer.")
            self.iface.messageBar().pushWarning(
                "Raster Tracer", "Selected target layer must be a line layer."
            )
            return

        geom = QgsGeometry.fromPolylineXY(self.path_points)

        # Wrap in multi if the layer expects it
        if QgsWkbTypes.isMultiType(vector_layer.wkbType()):
            geom.convertToMultiType()

        if not vector_layer.isEditable():
            if not vector_layer.startEditing():
                self.dock.set_status("Could not start editing on the target layer.")
                self.iface.messageBar().pushWarning(
                    "Raster Tracer", "Could not start editing on the target layer."
                )
                return

        vector_layer.beginEditCommand("Trace line")
        feat = QgsFeature(vector_layer.fields())
        feat.setGeometry(geom)
        if vector_layer.addFeature(feat):
            vector_layer.endEditCommand()
        else:
            vector_layer.destroyEditCommand()
            self.dock.set_status("Failed to add traced feature to the target layer.")
            self.iface.messageBar().pushWarning(
                "Raster Tracer", "Failed to add traced feature to the target layer."
            )
            return

        self.dock.set_status("Line saved. Start another trace or stop tracing.")
        self.iface.messageBar().pushSuccess(
            "Raster Tracer",
            f"Line added ({len(self.path_points)} vertices).",
        )
        self._reset()

    def _undo_last_segment(self):
        """Remove the most recent segment from the accumulated path."""
        if len(self.path_points) <= 1:
            self.dock.set_status("Trace cleared.")
            self._reset()
            return

        if len(self.segment_breaks) <= 1:
            self.dock.set_status("Trace cleared.")
            self._reset()
            return

        self.segment_breaks.pop()
        keep_until = self.segment_breaks[-1] + 1
        self.path_points = self.path_points[:keep_until]

        raster_layer = self.dock.get_raster_layer()
        if raster_layer:
            self.last_anchor_map = self.path_points[-1]
            self.last_anchor_pixel = self._map_to_pixel(
                self.last_anchor_map, raster_layer
            )
        self.dock.set_status("Last segment removed. Left-click to continue tracing.")
        self._update_rubber_band()

    def _reset(self):
        self.path_points = []
        self.segment_breaks = []
        self.last_anchor_pixel = None
        self.last_anchor_map = None
        self.rubber_band.reset(QgsWkbTypes.LineGeometry)
        self.dock.set_status(
            "Tracing idle. Left-click to set a start point, or stop tracing."
        )

    def _update_rubber_band(self):
        self.rubber_band.reset(QgsWkbTypes.LineGeometry)
        for pt in self.path_points:
            self.rubber_band.addPoint(pt)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def deactivate(self):
        self._reset()
        super().deactivate()
