import os

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QAction

from .linetracer_dock import LineTracerDockWidget
from .map_tool import TracerMapTool


class LineTracer:
    """Main QGIS plugin entry point."""

    def __init__(self, iface):
        self.iface = iface
        self.plugin_dir = os.path.dirname(__file__)
        self.canvas = iface.mapCanvas()

        self.action = None
        self.dock_widget = None
        self.map_tool = None
        self.previous_map_tool = None
        self.toolbar = None

    def initGui(self):
        icon_path = os.path.join(self.plugin_dir, "icons", "icon.png")
        icon = QIcon(icon_path) if os.path.exists(icon_path) else QIcon()

        self.action = QAction(icon, "Raster Tracer", self.iface.mainWindow())
        self.action.setObjectName("qgisRasterTracerAction")
        self.action.triggered.connect(self.toggle_dock)

        self.toolbar = self.iface.addToolBar("RasterTracer")
        self.toolbar.setObjectName("RasterTracer")
        self.toolbar.addAction(self.action)

        self.iface.addPluginToMenu("&Raster Tracer", self.action)

    def unload(self):
        self._deactivate_tracing()

        if self.dock_widget is not None:
            self.dock_widget.closingPlugin.disconnect(self.on_dock_closed)
            self.iface.removeDockWidget(self.dock_widget)
            self.dock_widget.deleteLater()
            self.dock_widget = None

        if self.action is not None:
            self.iface.removePluginMenu("&Raster Tracer", self.action)
            if self.toolbar is not None:
                self.toolbar.removeAction(self.action)
            self.action.deleteLater()
            self.action = None

        if self.toolbar is not None:
            del self.toolbar
            self.toolbar = None

    def toggle_dock(self):
        dock = self._ensure_dock()
        if dock.isVisible():
            self._deactivate_tracing()
            dock.hide()
        else:
            dock.show()
            dock.raise_()

    def toggle_tracing(self, checked):
        if checked:
            self._activate_tracing()
        else:
            self._deactivate_tracing()

    def on_dock_closed(self):
        self._deactivate_tracing()

    def _ensure_dock(self):
        if self.dock_widget is not None:
            return self.dock_widget

        self.dock_widget = LineTracerDockWidget(self.iface.mainWindow())
        self.dock_widget.setObjectName("RasterTracerDockWidget")
        self.dock_widget.setAllowedAreas(
            Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea
        )
        self.dock_widget.closingPlugin.connect(self.on_dock_closed)
        self.dock_widget.traceButton.toggled.connect(self.toggle_tracing)

        self.iface.addDockWidget(Qt.RightDockWidgetArea, self.dock_widget)
        return self.dock_widget

    def _activate_tracing(self):
        dock = self._ensure_dock()
        if self.map_tool is None:
            self.map_tool = TracerMapTool(self.canvas, dock, self.iface)

        current_tool = self.canvas.mapTool()
        if current_tool is not self.map_tool:
            self.previous_map_tool = current_tool

        self.canvas.setMapTool(self.map_tool)
        dock.set_tracing_active(True)
        self.iface.messageBar().pushInfo(
            "Raster Tracer",
            "Tracing active. Left-click to add anchors, right-click to save, Esc to cancel.",
        )

    def _deactivate_tracing(self):
        if self.dock_widget is not None:
            self.dock_widget.set_tracing_active(False)

        if self.canvas.mapTool() is self.map_tool:
            if self.previous_map_tool is not None:
                self.canvas.setMapTool(self.previous_map_tool)
            else:
                self.canvas.unsetMapTool(self.map_tool)

        if self.map_tool is not None:
            self.map_tool.deactivate()

        self.previous_map_tool = None
