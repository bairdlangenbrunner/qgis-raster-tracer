import os

from qgis.PyQt import uic
from qgis.PyQt.QtCore import pyqtSignal
from qgis.PyQt.QtWidgets import QDockWidget
from qgis.core import QgsMapLayerProxyModel

from .cost_raster import is_traceable_layer

try:
    _raster_and_plugin = (
        QgsMapLayerProxyModel.RasterLayer | QgsMapLayerProxyModel.PluginLayer
    )
except Exception:
    _raster_and_plugin = QgsMapLayerProxyModel.RasterLayer

UI_FILE = os.path.join(os.path.dirname(__file__), "linetracer_dock.ui")
DockWidgetBase, _ = uic.loadUiType(UI_FILE)


class LineTracerDockWidget(QDockWidget, DockWidgetBase):
    closingPlugin = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setupUi(self)

        # Show raster + plugin layers (for Freehand Raster Georeferencer support)
        self.rasterLayerCombo.setFilters(_raster_and_plugin)
        self.vectorLayerCombo.setFilters(QgsMapLayerProxyModel.LineLayer)

        # Keep the tolerance label in sync with the slider
        self.toleranceSlider.valueChanged.connect(
            lambda v: self.toleranceValue.setText(str(v))
        )
        self.corridorSlider.valueChanged.connect(
            lambda v: self.corridorValue.setText(str(v))
        )
        self.lineWidthSlider.valueChanged.connect(
            lambda v: self.lineWidthValue.setText(str(v))
        )
        self.gapSlider.valueChanged.connect(
            lambda v: self.gapValue.setText(str(v))
        )
        self.holeSlider.valueChanged.connect(
            lambda v: self.holeValue.setText(str(v))
        )
        self.simplifySlider.valueChanged.connect(
            lambda v: self.simplifyValue.setText(str(v))
        )

        self.modeCombo.addItem("Auto Foreground", "auto_foreground")
        self.modeCombo.addItem("Dark Foreground", "dark_foreground")
        self.modeCombo.addItem("Light Foreground", "light_foreground")

    # ------------------------------------------------------------------
    # Public getters used by the map tool
    # ------------------------------------------------------------------

    def get_raster_layer(self):
        layer = self.rasterLayerCombo.currentLayer()
        if is_traceable_layer(layer):
            return layer
        return None

    def get_vector_layer(self):
        return self.vectorLayerCombo.currentLayer()

    def get_tolerance(self):
        """Return tolerance as a float between 0.01 and 1.0."""
        return self.toleranceSlider.value() / 100.0

    def get_trace_mode(self):
        return self.modeCombo.currentData()

    def get_corridor_width(self):
        return self.corridorSlider.value()

    def get_line_width(self):
        return self.lineWidthSlider.value()

    def get_gap_closure(self):
        return self.gapSlider.value()

    def get_hole_size(self):
        return self.holeSlider.value()

    def get_simplify_tolerance(self):
        """Return simplification tolerance in pixels (0 = no simplification)."""
        return self.simplifySlider.value()

    def set_tracing_active(self, active):
        self.traceButton.blockSignals(True)
        self.traceButton.setChecked(active)
        self.traceButton.setText("Stop Tracing" if active else "Start Tracing")
        self.traceButton.blockSignals(False)

    def set_status(self, message):
        self.statusLabel.setText(message)

    def closeEvent(self, event):
        self.closingPlugin.emit()
        super().closeEvent(event)
