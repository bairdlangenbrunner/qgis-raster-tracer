import math

import numpy as np
from qgis.core import QgsMapLayer, QgsPointXY, QgsRectangle


FREEHAND_PLUGIN_LAYER_TYPE = "FreehandRasterGeoreferencerLayer"
DEFAULT_TRACE_SETTINGS = {
    "mode": "blurred_scan",
    "corridor_width": 60,
    "line_width": 8,
    "gap_closure": 4,
    "hole_size": 4,
}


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


def _normalize01(arr):
    arr = arr.astype(np.float64)
    arr_min = np.min(arr)
    arr_max = np.max(arr)
    if arr_max - arr_min < 1e-9:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - arr_min) / (arr_max - arr_min)


def _box_blur(arr, radius):
    if radius <= 0:
        return arr.astype(np.float64)

    arr = arr.astype(np.float64)
    padded = np.pad(arr, ((radius, radius), (radius, radius)), mode="edge")
    integral = np.pad(
        padded, ((1, 0), (1, 0)), mode="constant", constant_values=0.0
    ).cumsum(axis=0).cumsum(axis=1)
    size = 2 * radius + 1
    total = (
        integral[size:, size:]
        - integral[:-size, size:]
        - integral[size:, :-size]
        + integral[:-size, :-size]
    )
    return total / float(size * size)


def _build_feature_score(rgb, mode, line_width=8):
    rgb = rgb.astype(np.float64)
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b

    blur_radius = max(4, int(round(line_width * 1.0)))
    local_mean = _box_blur(gray, blur_radius)
    dark_contrast = np.clip(local_mean - gray, 0.0, None)
    light_contrast = np.clip(gray - local_mean, 0.0, None)
    ink_strength = _normalize01(np.maximum(dark_contrast, light_contrast))

    contrast_source = ink_strength
    grad_y, grad_x = np.gradient(contrast_source)
    edge_strength = np.clip(np.hypot(grad_x, grad_y), 0.0, None)
    edge_strength = _normalize01(edge_strength)

    dark_signal = 0.75 * _normalize01(dark_contrast) + 0.25 * edge_strength
    light_signal = 0.75 * _normalize01(light_contrast) + 0.25 * edge_strength

    if mode == "dark_foreground":
        score = dark_signal
    elif mode == "light_foreground":
        score = light_signal
    else:
        dark_pixels = float(np.count_nonzero(dark_signal > 0.45))
        light_pixels = float(np.count_nonzero(light_signal > 0.45))
        if dark_pixels <= light_pixels:
            score = dark_signal
        else:
            score = light_signal

    score = 0.8 * score + 0.2 * ink_strength
    return np.clip(score, 0.0, 1.0)


def _score_to_cost(score, tolerance):
    tol = max(tolerance, 0.01)
    required = 0.15 + (1.0 - tol) * 0.5

    on_feature = score >= required
    cost = np.empty_like(score, dtype=np.float64)

    if np.any(on_feature):
        match_strength = (score[on_feature] - required) / max(1.0 - required, 0.01)
        cost[on_feature] = 1.0 + 4.0 * (1.0 - match_strength) ** 2
    if np.any(~on_feature):
        miss = (required - score[~on_feature]) / max(required, 0.01)
        cost[~on_feature] = 30.0 + 4000.0 * miss ** 2

    return np.maximum(cost, 0.001)


def _corridor_penalty(shape, start, end, corridor_width):
    rows, cols = shape
    rr, cc = np.indices((rows, cols), dtype=np.float64)

    start_row, start_col = start
    end_row, end_col = end
    dr = end_row - start_row
    dc = end_col - start_col
    length_sq = dr * dr + dc * dc
    if length_sq <= 1e-6:
        return np.zeros((rows, cols), dtype=np.float64)

    dist = np.abs(
        dr * (cc - start_col) - dc * (rr - start_row)
    ) / math.sqrt(length_sq)

    width = max(float(corridor_width), 1.0)
    penalty = np.zeros((rows, cols), dtype=np.float64)
    outside = dist > width
    penalty[outside] = 500.0 * ((dist[outside] - width) / width) ** 2
    return penalty


def _arcscan_foreground_score(score, tolerance, line_width, gap_closure):
    threshold = 0.10 + (1.0 - max(tolerance, 0.01)) * 0.25
    mask = (score >= threshold).astype(np.float64)

    if gap_closure > 0:
        bridge = (_box_blur(mask, gap_closure) >= 0.16).astype(np.float64)
        mask = np.maximum(mask, bridge)

        fill_radius = max(1, gap_closure // 2)
        filled = (_box_blur(mask, fill_radius) >= 0.45).astype(np.float64)
        mask = np.maximum(mask, filled)

    width_radius = max(int(round(line_width / 2.0)), 1)
    density = _box_blur(mask, width_radius)
    target_density = min(0.10 + 0.03 * float(line_width), 0.60)
    width_score = 1.0 - np.clip(
        (density - target_density) / max(1.0 - target_density, 0.01), 0.0, 1.0
    )

    return np.clip(mask * (0.75 + 0.25 * width_score), 0.0, 1.0)


def _arcscan_foreground_mask(score, tolerance, line_width, gap_closure, hole_size):
    threshold = 0.10 + (1.0 - max(tolerance, 0.01)) * 0.25
    mask = score >= threshold

    if gap_closure > 0:
        bridge = _box_blur(mask.astype(np.float64), gap_closure) >= 0.12
        mask = np.logical_or(mask, bridge)

    if hole_size > 0:
        hole_fill = _box_blur(mask.astype(np.float64), hole_size) >= 0.40
        mask = np.logical_or(mask, hole_fill)

    # Only apply density filter for wider lines; skip for thin features
    if line_width > 3:
        width_radius = max(int(round(line_width / 2.0)), 1)
        local_density = _box_blur(mask.astype(np.float64), width_radius)
        density_floor = max(0.04, min(0.20, 0.02 * line_width))
        mask = np.logical_and(mask, local_density >= density_floor)
    return mask


def _snap_to_foreground(pixel, mask, snap_radius):
    row, col = pixel
    rows, cols = mask.shape
    if 0 <= row < rows and 0 <= col < cols and mask[row, col]:
        return pixel

    max_radius = max(int(round(snap_radius)), 1)
    best = None
    best_dist = None
    for radius in range(1, max_radius + 1):
        min_row = max(0, row - radius)
        max_row = min(rows - 1, row + radius)
        min_col = max(0, col - radius)
        max_col = min(cols - 1, col + radius)
        for rr in range(min_row, max_row + 1):
            for cc in range(min_col, max_col + 1):
                if not mask[rr, cc]:
                    continue
                dist = (rr - row) ** 2 + (cc - col) ** 2
                if best is None or dist < best_dist:
                    best = (rr, cc)
                    best_dist = dist
        if best is not None:
            return best
    return None


def _centerline_cost(mask, score, line_width):
    width_radius = max(int(round(line_width / 2.0)), 1)
    center_strength = _box_blur(mask.astype(np.float64), width_radius)

    cost = np.full(mask.shape, 1e6, dtype=np.float64)
    inside = mask
    if np.any(inside):
        center = _normalize01(center_strength[inside])
        signal = score[inside]
        cost[inside] = 1.0 + 8.0 * (1.0 - center) ** 2 + 4.0 * (1.0 - signal) ** 2
    return cost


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


def build_cost_grid(
    raster_layer,
    pixel_start,
    pixel_end,
    target_color,
    tolerance,
    padding=100,
    settings=None,
):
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
    settings = {**DEFAULT_TRACE_SETTINGS, **(settings or {})}

    rgb_window, offset = _read_window_rgb(raster_layer, pixel_start, pixel_end, padding)
    local_start = (pixel_start[0] - offset[0], pixel_start[1] - offset[1])
    local_end = (pixel_end[0] - offset[0], pixel_end[1] - offset[1])

    score = _build_feature_score(rgb_window, settings["mode"], settings["line_width"])
    foreground_score = _arcscan_foreground_score(
        score,
        tolerance,
        settings["line_width"],
        settings["gap_closure"],
    )
    combined_score = np.maximum(score * 0.65, foreground_score)
    foreground_mask = _arcscan_foreground_mask(
        combined_score,
        tolerance,
        settings["line_width"],
        settings["gap_closure"],
        settings["hole_size"],
    )

    snap_radius = max(
        settings["line_width"] * 3 + settings["gap_closure"], 30
    )
    snapped_start = _snap_to_foreground(local_start, foreground_mask, snap_radius)
    snapped_end = _snap_to_foreground(local_end, foreground_mask, snap_radius)

    # Fallback: if snapping fails, use raw click positions and a simpler cost
    if snapped_start is None or snapped_end is None:
        snapped_start = snapped_start or local_start
        snapped_end = snapped_end or local_end
        # Use score-based cost directly instead of centerline cost
        cost = _score_to_cost(combined_score, tolerance)
        cost += _corridor_penalty(
            cost.shape, snapped_start, snapped_end, settings["corridor_width"]
        )
        return cost, snapped_start, snapped_end, offset

    cost = _centerline_cost(foreground_mask, combined_score, settings["line_width"])
    cost += _corridor_penalty(
        cost.shape, snapped_start, snapped_end, settings["corridor_width"]
    )

    return cost, snapped_start, snapped_end, offset


def _read_window_rgb(layer, pixel_start, pixel_end, padding):
    if layer.type() == QgsMapLayer.PluginLayer:
        return _read_freehand_window_rgb(layer, pixel_start, pixel_end, padding)
    return _read_raster_window_rgb(layer, pixel_start, pixel_end, padding)


def _read_raster_window_rgb(raster_layer, pixel_start, pixel_end, padding):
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
    while len(bands) < 3:
        bands.append(bands[-1])
    rgb = np.stack(bands[:3], axis=2).astype(np.float64)
    return rgb, (min_row, min_col)


def _read_freehand_window_rgb(layer, pixel_start, pixel_end, padding):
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

    # Try fast path: crop to QImage, read raw pixel data via bits()
    try:
        from qgis.PyQt.QtGui import QImage
        from qgis.PyQt.QtCore import QRect

        crop = image.copy(QRect(min_col, min_row, win_width, win_height))
        # Ensure ARGB32 format for predictable byte layout
        crop = crop.convertToFormat(QImage.Format_ARGB32)
        ptr = crop.bits()
        ptr.setsize(win_height * win_width * 4)
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape(win_height, win_width, 4).copy()
        # ARGB32 byte order is B, G, R, A on little-endian
        rgb = np.stack([arr[:, :, 2], arr[:, :, 1], arr[:, :, 0]], axis=2).astype(
            np.float64
        )
        return rgb, (min_row, min_col)
    except Exception:
        pass

    # Fallback: pixel-by-pixel (slow but safe)
    rgb = np.zeros((win_height, win_width, 3), dtype=np.float64)
    for r in range(win_height):
        for c in range(win_width):
            pixel_color = image.pixelColor(min_col + c, min_row + r)
            rgb[r, c, 0] = pixel_color.red()
            rgb[r, c, 1] = pixel_color.green()
            rgb[r, c, 2] = pixel_color.blue()

    return rgb, (min_row, min_col)
