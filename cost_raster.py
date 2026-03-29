import math
from collections import deque

import numpy as np
from qgis.core import QgsMapLayer, QgsMessageLog, QgsPointXY, QgsRectangle

# Optional dependencies — graceful fallback if missing
try:
    from skimage.morphology import skeletonize as _skeletonize

    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

try:
    from scipy.ndimage import binary_closing, binary_opening, uniform_filter

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


FREEHAND_PLUGIN_LAYER_TYPE = "FreehandRasterGeoreferencerLayer"

# Skeleton cache — keyed by (layer_id, target_color_rgb, tolerance)
_skeleton_cache = {
    "key": None,
    "skeleton": None,
    "foreground": None,
}


# =========================================================================
# Public API
# =========================================================================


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


def invalidate_cache():
    """Force skeleton recomputation on next call."""
    _skeleton_cache["key"] = None
    _skeleton_cache["skeleton"] = None
    _skeleton_cache["foreground"] = None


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
    raster_layer : QgsRasterLayer or PluginLayer
    pixel_start, pixel_end : tuple of (row, col)
    target_color : QColor
        The colour to trace.  Used for RGB distance binarization.
    tolerance : float
        Value between 0 and 1.  Lower = stricter colour matching.
    padding : int
        Extra pixels around the bounding box of the two points.
    settings : dict, optional
        Additional parameters: ``gap_closure`` (int, default 3).

    Returns
    -------
    cost : numpy.ndarray
    local_start : tuple of (row, col)
    local_end : tuple of (row, col)
    offset : tuple of (row_offset, col_offset)
    """
    settings = settings or {}
    auto_dark_line = bool(settings.get("auto_dark_line", False))
    gap_closure = int(settings.get("gap_closure", 3))

    # ------------------------------------------------------------------
    # 1.  Read the windowed RGB data
    # ------------------------------------------------------------------
    rgb_window, offset = _read_window_rgb(
        raster_layer, pixel_start, pixel_end, padding
    )
    local_start = (pixel_start[0] - offset[0], pixel_start[1] - offset[1])
    local_end = (pixel_end[0] - offset[0], pixel_end[1] - offset[1])

    snap_radius = max(padding // 2, 30)

    attempts = _build_attempts(
        rgb_window,
        target_color,
        tolerance,
        auto_dark_line,
        local_start,
        local_end,
        gap_closure,
    )

    foreground = np.zeros(rgb_window.shape[:2], dtype=bool)
    skeleton = foreground.copy()
    cost = None
    snapped_start = None
    snapped_end = None

    for attempt_foreground in attempts:
        attempt_skeleton = _safe_skeletonize(attempt_foreground)
        attempt_start, attempt_end, component = _choose_connected_snaps(
            local_start,
            local_end,
            attempt_skeleton,
            attempt_foreground,
            snap_radius,
        )
        if component is not None:
            foreground = attempt_foreground & component
            skeleton = attempt_skeleton & component
            snapped_start = attempt_start
            snapped_end = attempt_end
            cost = _skeleton_cost_grid(skeleton, foreground)
            break

        if snapped_start is None and attempt_start is not None:
            foreground = attempt_foreground
            skeleton = attempt_skeleton
            snapped_start = attempt_start
            snapped_end = attempt_end

    # Final fallback: use raw click positions
    if snapped_start is None:
        snapped_start = local_start
    if snapped_end is None:
        snapped_end = local_end

    # If the strict skeleton passes did not produce a connected component,
    # fall back to a softer darkness-guided corridor cost for blurry scans.
    if cost is None:
        cost = _soft_dark_line_cost(
            rgb_window,
            local_start,
            local_end,
            tolerance,
            gap_closure,
        )
        snapped_start = _snap_to_best_cost(local_start, cost, snap_radius)
        snapped_end = _snap_to_best_cost(local_end, cost, snap_radius)

        if snapped_start is None:
            snapped_start = local_start
        if snapped_end is None:
            snapped_end = local_end

    return cost, snapped_start, snapped_end, offset


def _build_attempts(
    rgb_window,
    target_color,
    tolerance,
    auto_dark_line,
    local_start,
    local_end,
    gap_closure,
):
    """Generate progressively more permissive foreground masks."""
    base_half_width = _corridor_half_width(local_start, local_end, gap_closure)
    attempt_params = [
        (1.0, tolerance, gap_closure),
        (1.35, min(tolerance + 0.08, 1.0), gap_closure + 1),
        (1.75, min(tolerance + 0.16, 1.0), gap_closure + 2),
    ]

    attempts = []
    for corridor_scale, attempt_tolerance, attempt_gap in attempt_params:
        if auto_dark_line:
            foreground = _binarize_dark_line(rgb_window, attempt_tolerance)
        elif target_color is not None:
            target_rgb = np.array(
                [target_color.red(), target_color.green(), target_color.blue()],
                dtype=np.float64,
            )
            threshold = max(attempt_tolerance, 0.01) * 255.0
            foreground = _binarize(rgb_window, target_rgb, threshold)
        else:
            foreground = _binarize_dark_line(rgb_window, attempt_tolerance)

        foreground = _morph_cleanup(foreground, attempt_gap)
        corridor = _make_corridor_mask(
            foreground.shape,
            local_start,
            local_end,
            half_width=int(round(base_half_width * corridor_scale)),
        )
        foreground = foreground & corridor
        attempts.append(foreground)
    return attempts


def _soft_dark_line_cost(rgb_window, local_start, local_end, tolerance, gap_closure):
    """Fallback cost grid for blurry lines when the skeleton is disconnected."""
    gray = _rgb_to_luminance(rgb_window)
    local_bg = _local_mean(gray, radius=11)
    local_rgb = _local_mean_rgb(rgb_window.astype(np.float64), radius=11)
    darkness = np.maximum(local_bg - gray, 0.0)
    color_delta = np.sqrt(
        np.sum((local_rgb - rgb_window.astype(np.float64)) ** 2, axis=2)
    )

    score = darkness + 0.35 * color_delta
    score = score - np.min(score)
    max_score = np.max(score)
    if max_score > 0:
        score = score / max_score

    corridor = _make_corridor_mask(
        gray.shape,
        local_start,
        local_end,
        half_width=int(round(_corridor_half_width(local_start, local_end, gap_closure) * 2.2)),
    )

    tolerance = float(np.clip(tolerance, 0.01, 1.0))
    # Lower score => higher cost. Keep the corridor traversable but expensive
    # away from the dark stroke so the path still prefers the visible line.
    cost = np.full(gray.shape, np.inf, dtype=np.float64)
    corridor_floor = 0.08 + tolerance * 0.06
    corridor_score = np.maximum(score[corridor], corridor_floor)
    cost[corridor] = 1.0 / corridor_score
    return cost


def _snap_to_best_cost(pixel, cost, snap_radius):
    """Snap to the lowest-cost reachable cell near a pixel."""
    row, col = pixel
    rows, cols = cost.shape
    row = max(0, min(row, rows - 1))
    col = max(0, min(col, cols - 1))

    if np.isfinite(cost[row, col]):
        return (row, col)

    max_radius = max(int(round(snap_radius)), 1)
    best = None
    best_cost = None
    best_dist = None
    for radius in range(1, max_radius + 1):
        r_lo = max(0, row - radius)
        r_hi = min(rows - 1, row + radius)
        c_lo = max(0, col - radius)
        c_hi = min(cols - 1, col + radius)
        for rr in range(r_lo, r_hi + 1):
            for cc in range(c_lo, c_hi + 1):
                if not np.isfinite(cost[rr, cc]):
                    continue
                cell_cost = cost[rr, cc]
                dist = (rr - row) ** 2 + (cc - col) ** 2
                if (
                    best is None
                    or cell_cost < best_cost
                    or (cell_cost == best_cost and dist < best_dist)
                ):
                    best = (rr, cc)
                    best_cost = cell_cost
                    best_dist = dist
        if best is not None:
            return best
    return None


# =========================================================================
# Coordinate conversion helpers  (unchanged)
# =========================================================================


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


# =========================================================================
# New skeleton pipeline
# =========================================================================


def _binarize(rgb, target_rgb, threshold):
    """Binarize an RGB image by Euclidean colour distance.

    Parameters
    ----------
    rgb : ndarray, shape (H, W, 3), float64
    target_rgb : ndarray, shape (3,), float64
    threshold : float
        Maximum Euclidean distance to be considered foreground.

    Returns
    -------
    mask : ndarray, shape (H, W), bool
    """
    diff = rgb.astype(np.float64) - target_rgb[np.newaxis, np.newaxis, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=2))
    return dist <= threshold


def _binarize_dark_line(rgb, tolerance):
    """Detect dark strokes against a lighter local background."""
    gray = _rgb_to_luminance(rgb)
    rgb = rgb.astype(np.float64)
    local_rgb = _local_mean_rgb(rgb, radius=9)
    local_bg = _local_mean(gray, radius=9)
    darkness = local_bg - gray
    color_delta = np.sqrt(np.sum((local_rgb - rgb) ** 2, axis=2))

    tolerance = float(np.clip(tolerance, 0.01, 1.0))
    darkness_threshold = 4.0 + (1.0 - tolerance) * 18.0
    color_threshold = 6.0 + (1.0 - tolerance) * 16.0

    # Detect pixels that are darker than their local surround and also stand out
    # chromatically from the tan map background.
    global_cap = np.percentile(gray, 82) - tolerance * 20.0
    dark_mask = (darkness >= darkness_threshold) & (gray <= global_cap)
    contrast_mask = (
        (darkness >= darkness_threshold * 0.55)
        & (color_delta >= color_threshold)
        & (gray <= np.percentile(gray, 90))
    )
    mask = dark_mask | contrast_mask

    if not np.any(mask):
        fallback_cap = np.percentile(gray, max(5, int(20 * tolerance)))
        mask = gray <= fallback_cap
    return mask


def _rgb_to_luminance(rgb):
    """Convert RGB data to perceived luminance."""
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float64)
    return np.tensordot(rgb.astype(np.float64), weights, axes=([2], [0]))


def _local_mean(gray, radius):
    """Compute a local mean image for adaptive dark-line detection."""
    size = max(int(radius) * 2 + 1, 1)
    if HAS_SCIPY:
        return uniform_filter(gray.astype(np.float64), size=size, mode="nearest")

    padded = np.pad(gray.astype(np.float64), radius, mode="edge")
    integral = np.pad(
        padded, ((1, 0), (1, 0)), mode="constant", constant_values=0.0
    ).cumsum(axis=0).cumsum(axis=1)
    total = (
        integral[size:, size:]
        - integral[:-size, size:]
        - integral[size:, :-size]
        + integral[:-size, :-size]
    )
    return total / float(size * size)


def _local_mean_rgb(rgb, radius):
    """Compute a local RGB mean image for adaptive color-contrast detection."""
    channels = [_local_mean(rgb[:, :, idx], radius) for idx in range(rgb.shape[2])]
    return np.stack(channels, axis=2)


def _morph_cleanup(mask, gap_closure=3):
    """Clean up a binary mask with closing (bridge gaps) then opening (remove noise).

    Uses scipy.ndimage if available, otherwise a simple box-filter approximation.
    """
    if not np.any(mask):
        return mask

    if HAS_SCIPY:
        if gap_closure > 0:
            struct_close = _disk_structuring_element(max(gap_closure, 2))
            mask = binary_closing(mask, structure=struct_close)
        struct_open = _disk_structuring_element(1)
        mask = binary_opening(mask, structure=struct_open)
        return mask.astype(bool)

    # Fallback: box-filter approximation of morphological ops
    if gap_closure > 0:
        # Dilate then erode ≈ closing
        dilated = _box_filter_threshold(mask, gap_closure, 0.12)
        mask = _box_filter_threshold(dilated, gap_closure, 0.88)
    # Open: erode then dilate
    eroded = _box_filter_threshold(mask, 1, 0.88)
    mask = _box_filter_threshold(eroded, 1, 0.12)
    return mask


def _disk_structuring_element(radius):
    """Create a disk-shaped structuring element."""
    size = 2 * radius + 1
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (x ** 2 + y ** 2) <= radius ** 2


def _box_filter_threshold(mask, radius, threshold):
    """Approximate morphological op: box-blur the mask and threshold."""
    if radius <= 0:
        return mask
    mask_f = mask.astype(np.float64)
    padded = np.pad(mask_f, radius, mode="edge")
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
    blurred = total / float(size * size)
    return blurred >= threshold


def _safe_skeletonize(mask):
    """Skeletonize a binary mask, with fallback if skimage is unavailable."""
    if not np.any(mask):
        return mask.copy()

    if HAS_SKIMAGE:
        return _skeletonize(mask)

    # Fallback: use distance-transform medial axis approximation via scipy
    if HAS_SCIPY:
        from scipy.ndimage import distance_transform_edt

        dt = distance_transform_edt(mask)
        # Approximate skeleton: local maxima of distance transform
        from scipy.ndimage import maximum_filter

        local_max = maximum_filter(dt, size=3)
        skeleton = (dt == local_max) & (dt > 0) & mask
        return skeleton

    # Last resort: return the mask itself (traces will hug edges, but won't crash)
    QgsMessageLog.logMessage(
        "Neither scikit-image nor scipy available — skeleton-based tracing disabled. "
        "Install scikit-image for best results.",
        "Raster Tracer",
    )
    return mask.copy()


def _skeleton_cost_grid(skeleton, foreground):
    """Build a cost grid from skeleton and foreground masks.

    Skeleton pixels:   cost = 1.0   (strongly preferred)
    Foreground pixels: cost = 50.0  (can traverse to bridge gaps)
    Background pixels: cost = inf  (impassable)
    """
    cost = np.full(skeleton.shape, np.inf, dtype=np.float64)
    cost[foreground] = 50.0
    cost[skeleton] = 1.0
    return cost


def _corridor_half_width(start, end, gap_closure):
    """Pick a generous corridor width from click spacing and gap settings."""
    dr = float(end[0] - start[0])
    dc = float(end[1] - start[1])
    segment_len = math.hypot(dr, dc)
    return int(max(12, min(60, segment_len * 0.12 + gap_closure * 3)))


def _make_corridor_mask(shape, start, end, half_width):
    """Return a pill-shaped mask around the segment from start to end."""
    rows, cols = shape
    rr, cc = np.indices((rows, cols), dtype=np.float64)
    sr = float(start[0])
    sc = float(start[1])
    er = float(end[0])
    ec = float(end[1])
    dr = er - sr
    dc = ec - sc
    seg_len_sq = dr * dr + dc * dc

    if seg_len_sq < 1.0:
        return ((rr - sr) ** 2 + (cc - sc) ** 2) <= float(half_width ** 2)

    t = ((rr - sr) * dr + (cc - sc) * dc) / seg_len_sq
    t = np.clip(t, 0.0, 1.0)
    proj_r = sr + t * dr
    proj_c = sc + t * dc
    dist_sq = (rr - proj_r) ** 2 + (cc - proj_c) ** 2
    return dist_sq <= float(half_width ** 2)


def _candidate_pixels(pixel, mask, snap_radius, limit=24):
    """Return nearby True pixels sorted by squared distance."""
    row, col = pixel
    rows, cols = mask.shape
    row = max(0, min(row, rows - 1))
    col = max(0, min(col, cols - 1))

    if mask[row, col]:
        return [(row, col, 0)]

    max_radius = max(int(round(snap_radius)), 1)
    candidates = []
    for radius in range(1, max_radius + 1):
        r_lo = max(0, row - radius)
        r_hi = min(rows - 1, row + radius)
        c_lo = max(0, col - radius)
        c_hi = min(cols - 1, col + radius)
        for rr in range(r_lo, r_hi + 1):
            for cc in range(c_lo, c_hi + 1):
                if not mask[rr, cc]:
                    continue
                dist = (rr - row) ** 2 + (cc - col) ** 2
                candidates.append((rr, cc, dist))
        if candidates:
            break

    candidates.sort(key=lambda item: item[2])
    return candidates[:limit]


def _label_connected_components(mask):
    """Label 8-connected components in a binary mask."""
    rows, cols = mask.shape
    labels = np.zeros((rows, cols), dtype=np.int32)
    next_label = 0
    neighbors = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ]

    for row in range(rows):
        for col in range(cols):
            if not mask[row, col] or labels[row, col] != 0:
                continue
            next_label += 1
            queue = deque([(row, col)])
            labels[row, col] = next_label
            while queue:
                rr, cc = queue.popleft()
                for dr, dc in neighbors:
                    nr = rr + dr
                    nc = cc + dc
                    if (
                        0 <= nr < rows
                        and 0 <= nc < cols
                        and mask[nr, nc]
                        and labels[nr, nc] == 0
                    ):
                        labels[nr, nc] = next_label
                        queue.append((nr, nc))
    return labels


def _choose_connected_snaps(start, end, skeleton, foreground, snap_radius):
    """Choose start/end snaps that land on the same foreground component."""
    labels = _label_connected_components(foreground)

    start_candidates = _candidate_pixels(start, skeleton, snap_radius)
    end_candidates = _candidate_pixels(end, skeleton, snap_radius)

    if not start_candidates:
        start_candidates = _candidate_pixels(start, foreground, snap_radius)
    if not end_candidates:
        end_candidates = _candidate_pixels(end, foreground, snap_radius)

    best_pair = None
    best_score = None
    best_label = 0

    for sr, sc, sdist in start_candidates:
        component_label = labels[sr, sc]
        if component_label == 0:
            continue
        for er, ec, edist in end_candidates:
            if labels[er, ec] != component_label:
                continue
            score = sdist + edist
            if best_pair is None or score < best_score:
                best_pair = ((sr, sc), (er, ec))
                best_score = score
                best_label = component_label

    if best_pair is None:
        snapped_start = start_candidates[0][:2] if start_candidates else None
        snapped_end = end_candidates[0][:2] if end_candidates else None
        component = None
        if snapped_start is not None:
            component_label = labels[snapped_start[0], snapped_start[1]]
            if component_label != 0:
                component = labels == component_label
        return snapped_start, snapped_end, component

    return best_pair[0], best_pair[1], labels == best_label


# =========================================================================
# Snap helper  (kept from previous version)
# =========================================================================


def _snap_to_foreground(pixel, mask, snap_radius):
    """Snap a pixel coordinate to the nearest True cell in *mask*."""
    row, col = pixel
    rows, cols = mask.shape

    # Clamp to valid range
    row = max(0, min(row, rows - 1))
    col = max(0, min(col, cols - 1))

    if mask[row, col]:
        return (row, col)

    max_radius = max(int(round(snap_radius)), 1)
    best = None
    best_dist = None
    for radius in range(1, max_radius + 1):
        r_lo = max(0, row - radius)
        r_hi = min(rows - 1, row + radius)
        c_lo = max(0, col - radius)
        c_hi = min(cols - 1, col + radius)
        for rr in range(r_lo, r_hi + 1):
            for cc in range(c_lo, c_hi + 1):
                if not mask[rr, cc]:
                    continue
                dist = (rr - row) ** 2 + (cc - col) ** 2
                if best is None or dist < best_dist:
                    best = (rr, cc)
                    best_dist = dist
        if best is not None:
            return best
    return None


# =========================================================================
# Raster reading helpers  (unchanged)
# =========================================================================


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
        arr = np.zeros((height, width), dtype=np.float64)
        for r in range(height):
            for c in range(width):
                arr[r, c] = block.value(r, c)
        return arr


def _read_window_rgb(layer, pixel_start, pixel_end, padding):
    if layer.type() == QgsMapLayer.PluginLayer:
        return _read_freehand_window_rgb(layer, pixel_start, pixel_end, padding)
    return _read_raster_window_rgb(layer, pixel_start, pixel_end, padding)


def _read_raster_window_rgb(raster_layer, pixel_start, pixel_end, padding):
    provider = raster_layer.dataProvider()
    full_width = raster_layer.width()
    full_height = raster_layer.height()
    full_extent = raster_layer.extent()

    min_row = max(0, min(pixel_start[0], pixel_end[0]) - padding)
    max_row = min(full_height, max(pixel_start[0], pixel_end[0]) + padding + 1)
    min_col = max(0, min(pixel_start[1], pixel_end[1]) - padding)
    max_col = min(full_width, max(pixel_start[1], pixel_end[1]) + padding + 1)

    win_height = max_row - min_row
    win_width = max_col - min_col

    x_res = full_extent.width() / full_width
    y_res = full_extent.height() / full_height

    win_xmin = full_extent.xMinimum() + min_col * x_res
    win_xmax = full_extent.xMinimum() + max_col * x_res
    win_ymin = full_extent.yMaximum() - max_row * y_res
    win_ymax = full_extent.yMaximum() - min_row * y_res

    win_extent = QgsRectangle(win_xmin, win_ymin, win_xmax, win_ymax)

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

    try:
        from qgis.PyQt.QtCore import QRect
        from qgis.PyQt.QtGui import QImage

        crop = image.copy(QRect(min_col, min_row, win_width, win_height))
        crop = crop.convertToFormat(QImage.Format_ARGB32)
        ptr = crop.bits()
        ptr.setsize(win_height * win_width * 4)
        arr = (
            np.frombuffer(ptr, dtype=np.uint8)
            .reshape(win_height, win_width, 4)
            .copy()
        )
        rgb = np.stack(
            [arr[:, :, 2], arr[:, :, 1], arr[:, :, 0]], axis=2
        ).astype(np.float64)
        return rgb, (min_row, min_col)
    except Exception:
        pass

    rgb = np.zeros((win_height, win_width, 3), dtype=np.float64)
    for r in range(win_height):
        for c in range(win_width):
            pixel_color = image.pixelColor(min_col + c, min_row + r)
            rgb[r, c, 0] = pixel_color.red()
            rgb[r, c, 1] = pixel_color.green()
            rgb[r, c, 2] = pixel_color.blue()
    return rgb, (min_row, min_col)
