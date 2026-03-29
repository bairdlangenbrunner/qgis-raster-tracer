import os

from qgis.PyQt import uic
from qgis.PyQt.QtCore import pyqtSignal
from qgis.PyQt.QtGui import QColor
from qgis.PyQt.QtWidgets import QDockWidget
from qgis.core import QgsMapLayerProxyModel

from .cost_raster import is_traceable_layer, invalidate_cache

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

        # Layer filters
        self.rasterLayerCombo.setFilters(_raster_and_plugin)
        self.vectorLayerCombo.setFilters(QgsMapLayerProxyModel.LineLayer)

        # Default trace colour: black (good for most scanned maps)
        self.colorButton.setColor(QColor(0, 0, 0))
        self.colorButton.setAllowOpacity(False)
        self.colorButton.setEnabled(False)

        # Slider value labels
        self.toleranceSlider.valueChanged.connect(
            lambda v: self.toleranceValue.setText(str(v))
        )
        self.gapSlider.valueChanged.connect(
            lambda v: self.gapValue.setText(str(v))
        )
        self.simplifySlider.valueChanged.connect(
            lambda v: self.simplifyValue.setText(str(v))
        )
        self.autoDarkLineCheck.toggled.connect(self._on_auto_dark_line_toggled)

        # Invalidate skeleton cache when relevant settings change
        self.rasterLayerCombo.layerChanged.connect(lambda _: invalidate_cache())
        self.colorButton.colorChanged.connect(lambda _: invalidate_cache())
        self.autoDarkLineCheck.toggled.connect(lambda _: invalidate_cache())
        self.toleranceSlider.valueChanged.connect(lambda _: invalidate_cache())
        self.gapSlider.valueChanged.connect(lambda _: invalidate_cache())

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
        if self.get_auto_dark_line():
            return None
        return self.colorButton.color()

    def get_auto_dark_line(self):
        return self.autoDarkLineCheck.isChecked()

    def get_tolerance(self):
        """Return tolerance as a float between 0.01 and 1.0."""
        return self.toleranceSlider.value() / 100.0

    def get_gap_closure(self):
        return self.gapSlider.value()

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

    def _on_auto_dark_line_toggled(self, checked):
        self.colorButton.setEnabled(not checked)
