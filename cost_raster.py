import math

import numpy as np
from qgis.PyQt.QtGui import QColor
from qgis.core import QgsMapLayer, QgsPointXY, QgsRectangle


FREEHAND_PLUGIN_LAYER_TYPE = "FreehandRasterGeoreferencerLayer"


def is_traceable_layer(layer):
    if layer is None:
        return False

    if layer.type() == QgsMapLayer.RasterLayer:
        return True

    return (
        layer.type() == QgsMapLayer.PluginLayer
        and getattr(layer, "pluginLayerType", lambda: None)()
        == FREEHAND_PLUGIN_LAYER_TYPE
        and getattr(layer, "image", None) is not None
    )


def map_to_layer_pixel(map_point, layer):
    if layer.type() == QgsMapLayer.RasterLayer:
        return _map_to_raster_pixel(map_point, layer)
    if (
        layer.type() == QgsMapLayer.PluginLayer
        and getattr(layer, "pluginLayerType", lambda: None)()
        == FREEHAND_PLUGIN_LAYER_TYPE
    ):
        return _map_to_freehand_pixel(map_point, layer)
    raise ValueError("Selected layer is not traceable.")


def pixel_to_layer_map(row, col, layer):
    if layer.type() == QgsMapLayer.RasterLayer:
        return _raster_pixel_to_map(row, col, layer)
    if (
        layer.type() == QgsMapLayer.PluginLayer
        and getattr(layer, "pluginLayerType", lambda: None)()
        == FREEHAND_PLUGIN_LAYER_TYPE
    ):
        return _freehand_pixel_to_map(row, col, layer)
    raise ValueError("Selected layer is not traceable.")


def sample_layer_color(layer, pixel):
    row, col = pixel
    if layer.type() == QgsMapLayer.RasterLayer:
        return _sample_raster_color(layer, row, col)
    if (
        layer.type() == QgsMapLayer.PluginLayer
        and getattr(layer, "pluginLayerType", lambda: None)()
        == FREEHAND_PLUGIN_LAYER_TYPE
    ):
        return _sample_freehand_color(layer, row, col)
    return None


def _map_to_raster_pixel(map_point, raster_layer):
    extent = raster_layer.extent()
    if not extent.contains(map_point):
        return None

    width = raster_layer.width()
    height = raster_layer.height()
    if width <= 0 or height <= 0:
        raise ValueError("Selected raster layer has invalid dimensions.")

    x_res = extent.width() / width
    y_res = extent.height() / height

    col = int((map_point.x() - extent.xMinimum()) / x_res)
    row = int((extent.yMaximum() - map_point.y()) / y_res)

    col = max(0, min(col, width - 1))
    row = max(0, min(row, height - 1))
    return (row, col)


def _raster_pixel_to_map(row, col, raster_layer):
    extent = raster_layer.extent()
    width = raster_layer.width()
    height = raster_layer.height()
    x_res = extent.width() / width
    y_res = extent.height() / height

    x = extent.xMinimum() + (col + 0.5) * x_res
    y = extent.yMaximum() - (row + 0.5) * y_res
    return QgsPointXY(x, y)


def _map_to_freehand_pixel(map_point, layer):
    if layer.image is None:
        raise ValueError("Freehand raster image is not initialized.")

    dx = map_point.x() - layer.center.x()
    dy = map_point.y() - layer.center.y()

    rotation_rad = math.radians(layer.rotation)
    cos_rot = math.cos(rotation_rad)
    sin_rot = math.sin(rotation_rad)

    local_x = dx * cos_rot + dy * sin_rot
    local_y = -dx * sin_rot + dy * cos_rot

    image_x = local_x / layer.xScale + (layer.image.width() / 2.0)
    image_y = (layer.image.height() / 2.0) - (local_y / layer.yScale)

    if (
        image_x < 0
        or image_y < 0
        or image_x >= layer.image.width()
        or image_y >= layer.image.height()
    ):
        return None

    return (int(image_y), int(image_x))


def _freehand_pixel_to_map(row, col, layer):
    image_x = col + 0.5 - (layer.image.width() / 2.0)
    image_y = (layer.image.height() / 2.0) - (row + 0.5)

    local_x = image_x * layer.xScale
    local_y = image_y * layer.yScale

    rotation_rad = math.radians(layer.rotation)
    cos_rot = math.cos(rotation_rad)
    sin_rot = math.sin(rotation_rad)

    map_x = layer.center.x() + (local_x * cos_rot - local_y * sin_rot)
    map_y = layer.center.y() + (local_x * sin_rot + local_y * cos_rot)
    return QgsPointXY(map_x, map_y)


def _sample_raster_color(layer, row, col):
    point = _raster_pixel_to_map(row, col, layer)
    provider = layer.dataProvider()
    values = []
    for band in range(1, min(provider.bandCount(), 3) + 1):
        value, ok = provider.sample(point, band)
        if not ok:
            return None
        values.append(int(max(0, min(255, round(value)))))

    if not values:
        return None
    if len(values) == 1:
        return QColor(values[0], values[0], values[0])
    while len(values) < 3:
        values.append(values[-1])
    return QColor(values[0], values[1], values[2])


def _sample_freehand_color(layer, row, col):
    if layer.image is None:
        return None
    if row < 0 or col < 0 or row >= layer.image.height() or col >= layer.image.width():
        return None
    return layer.image.pixelColor(col, row)


def blend_target_color(fallback_color, *sampled_colors):
    valid = [color for color in sampled_colors if color is not None]
    if not valid:
        return fallback_color

    reds = [color.red() for color in valid]
    greens = [color.green() for color in valid]
    blues = [color.blue() for color in valid]
    return QColor(
        int(round(sum(reds) / len(reds))),
        int(round(sum(greens) / len(greens))),
        int(round(sum(blues) / len(blues))),
    )


def build_path_cost(norm_dist, tolerance):
    tol = max(tolerance, 0.01)

    on_line = norm_dist <= tol
    cost = np.empty_like(norm_dist, dtype=np.float64)

    # Keep likely matching pixels cheap and smooth.
    cost[on_line] = 1.0 + 4.0 * (norm_dist[on_line] / tol) ** 2

    # Make non-matching pixels expensive enough that shortcuts lose.
    denom = max(1.0 - tol, 0.01)
    mismatch = (norm_dist[~on_line] - tol) / denom
    cost[~on_line] = 25.0 + 5000.0 * mismatch ** 2

    return np.maximum(cost, 0.001)


def block_to_array(block, width, height):
    """Convert a QgsRasterBlock to a numpy array."""
    try:
        data = bytes(block.data())
        n_pixels = width * height
        bytes_per_pixel = len(data) // n_pixels
        if bytes_per_pixel == 1:
            dtype = np.uint8
        elif bytes_per_pixel == 2:
            dtype = np.uint16
        elif bytes_per_pixel == 4:
            dtype = np.float32
        elif bytes_per_pixel == 8:
            dtype = np.float64
        else:
            raise ValueError(f"Unexpected bytes per pixel: {bytes_per_pixel}")
        return np.frombuffer(data, dtype=dtype).reshape(height, width).copy()
    except Exception:
        # Fallback: read pixel by pixel
        arr = np.zeros((height, width), dtype=np.float64)
        for r in range(height):
            for c in range(width):
                arr[r, c] = block.value(r, c)
        return arr


def build_cost_grid(raster_layer, pixel_start, pixel_end, target_color, tolerance,
                    padding=100):
    """Build a cost grid for the region between two pixel coordinates.

    Parameters
    ----------
    raster_layer : QgsRasterLayer
    pixel_start, pixel_end : tuple of (row, col)
    target_color : QColor
    tolerance : float
        Value between 0 and 1.  Lower = stricter color matching.
    padding : int
        Extra pixels around the bounding box of the two points.

    Returns
    -------
    cost : numpy.ndarray
        2-D cost grid (low values = likely on the target line).
    local_start : tuple of (row, col)
        Start point in cost-grid coordinates.
    local_end : tuple of (row, col)
        End point in cost-grid coordinates.
    offset : tuple of (row_offset, col_offset)
        Offset of the cost grid's top-left corner in full-raster pixel space.
    """
    if raster_layer.type() == QgsMapLayer.PluginLayer:
        return _build_freehand_cost_grid(
            raster_layer, pixel_start, pixel_end, target_color, tolerance, padding
        )

    provider = raster_layer.dataProvider()
    full_width = raster_layer.width()
    full_height = raster_layer.height()
    full_extent = raster_layer.extent()

    # Window in pixel space with padding
    min_row = max(0, min(pixel_start[0], pixel_end[0]) - padding)
    max_row = min(full_height, max(pixel_start[0], pixel_end[0]) + padding + 1)
    min_col = max(0, min(pixel_start[1], pixel_end[1]) - padding)
    max_col = min(full_width, max(pixel_start[1], pixel_end[1]) + padding + 1)

    win_height = max_row - min_row
    win_width = max_col - min_col

    # Convert pixel window to map extent
    x_res = full_extent.width() / full_width
    y_res = full_extent.height() / full_height

    win_xmin = full_extent.xMinimum() + min_col * x_res
    win_xmax = full_extent.xMinimum() + max_col * x_res
    win_ymin = full_extent.yMaximum() - max_row * y_res
    win_ymax = full_extent.yMaximum() - min_row * y_res

    win_extent = QgsRectangle(win_xmin, win_ymin, win_xmax, win_ymax)

    # Read raster bands for the window
    band_count = provider.bandCount()
    if band_count < 1:
        raise ValueError("Selected raster layer has no readable bands.")

    bands = []
    for i in range(1, min(band_count + 1, 4)):
        block = provider.block(i, win_extent, win_width, win_height)
        if block is None:
            raise ValueError(f"Failed to read raster band {i}.")
        bands.append(block_to_array(block, win_width, win_height))

    # Compute colour distance
    if len(bands) >= 3:
        target_r = target_color.red()
        target_g = target_color.green()
        target_b = target_color.blue()
        color_dist = np.sqrt(
            (bands[0].astype(np.float64) - target_r) ** 2
            + (bands[1].astype(np.float64) - target_g) ** 2
            + (bands[2].astype(np.float64) - target_b) ** 2
        )
        max_dist = 441.67  # sqrt(255^2 * 3)
    else:
        target_val = target_color.lightness()
        color_dist = np.abs(bands[0].astype(np.float64) - target_val)
        max_dist = 255.0

    # Normalise to 0–1
    norm_dist = color_dist / max_dist

    cost = build_path_cost(norm_dist, tolerance)

    # Local coordinates
    local_start = (pixel_start[0] - min_row, pixel_start[1] - min_col)
    local_end = (pixel_end[0] - min_row, pixel_end[1] - min_col)
    offset = (min_row, min_col)

    return cost, local_start, local_end, offset


def _build_freehand_cost_grid(layer, pixel_start, pixel_end, target_color, tolerance,
                              padding=100):
    image = layer.image
    if image is None:
        raise ValueError("Freehand raster image is not initialized.")

    full_width = image.width()
    full_height = image.height()

    min_row = max(0, min(pixel_start[0], pixel_end[0]) - padding)
    max_row = min(full_height, max(pixel_start[0], pixel_end[0]) + padding + 1)
    min_col = max(0, min(pixel_start[1], pixel_end[1]) - padding)
    max_col = min(full_width, max(pixel_start[1], pixel_end[1]) + padding + 1)

    win_height = max_row - min_row
    win_width = max_col - min_col

    color_dist = np.zeros((win_height, win_width), dtype=np.float64)
    target_r = target_color.red()
    target_g = target_color.green()
    target_b = target_color.blue()

    for r in range(win_height):
        image_row = min_row + r
        for c in range(win_width):
            image_col = min_col + c
            pixel_color = image.pixelColor(image_col, image_row)
            color_dist[r, c] = math.sqrt(
                (pixel_color.red() - target_r) ** 2
                + (pixel_color.green() - target_g) ** 2
                + (pixel_color.blue() - target_b) ** 2
            )

    max_dist = 441.67
    norm_dist = color_dist / max_dist
    cost = build_path_cost(norm_dist, tolerance)

    local_start = (pixel_start[0] - min_row, pixel_start[1] - min_col)
    local_end = (pixel_end[0] - min_row, pixel_end[1] - min_col)
    offset = (min_row, min_col)
    return cost, local_start, local_end, offset
