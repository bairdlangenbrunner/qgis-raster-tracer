import os

from qgis.PyQt import uic
from qgis.PyQt.QtCore import pyqtSignal
from qgis.PyQt.QtGui import QColor
from qgis.PyQt.QtWidgets import QDockWidget
from qgis.core import QgsMapLayerProxyModel

from .cost_raster import is_traceable_layer

UI_FILE = os.path.join(os.path.dirname(__file__), "linetracer_dock.ui")
DockWidgetBase, _ = uic.loadUiType(UI_FILE)


class LineTracerDockWidget(QDockWidget, DockWidgetBase):
    closingPlugin = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setupUi(self)

        # Leave the raster combo unfiltered so plugin layers like Freehand
        # Raster Georeferencer remain selectable; validity is checked later.
        self.vectorLayerCombo.setFilters(QgsMapLayerProxyModel.LineLayer)

        # Default trace colour: black (good for most scanned maps)
        self.colorButton.setColor(QColor(0, 0, 0))
        self.colorButton.setAllowOpacity(False)

        # Keep the tolerance label in sync with the slider
        self.toleranceSlider.valueChanged.connect(
            lambda v: self.toleranceValue.setText(str(v))
        )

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

    def get_trace_color(self):
        return self.colorButton.color()

    def get_tolerance(self):
        """Return tolerance as a float between 0.01 and 1.0."""
        return self.toleranceSlider.value() / 100.0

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
