import numpy as np
from qgis.core import QgsRectangle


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

    # Cost function: pixels within tolerance are cheap; others are expensive
    tol = max(tolerance, 0.01)
    cost = 1.0 + (norm_dist / tol) ** 2 * 100.0
    cost = np.maximum(cost, 0.001)

    # Local coordinates
    local_start = (pixel_start[0] - min_row, pixel_start[1] - min_col)
    local_end = (pixel_end[0] - min_row, pixel_end[1] - min_col)
    offset = (min_row, min_col)

    return cost, local_start, local_end, offset
