"""Unit tests for the skeleton-based tracing pipeline (no QGIS dependency).

Tests exercise the pure-numpy functions in cost_raster and pathfinder
using synthetic raster data.
"""

import sys
import os
import types

import numpy as np

# ---------------------------------------------------------------------------
# Stub out qgis so cost_raster can be imported outside QGIS
# ---------------------------------------------------------------------------
PLUGIN_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PLUGIN_ROOT)

_qgis = types.ModuleType("qgis")
_qgis_core = types.ModuleType("qgis.core")


class _FakeMapLayer:
    RasterLayer = 1
    PluginLayer = 2


class _FakeMessageLog:
    @staticmethod
    def logMessage(msg, tag="", level=0):
        pass


_qgis_core.QgsMapLayer = _FakeMapLayer
_qgis_core.QgsMessageLog = _FakeMessageLog
_qgis_core.QgsPointXY = lambda x, y: (x, y)
_qgis_core.QgsRectangle = lambda *a: None
sys.modules["qgis"] = _qgis
sys.modules["qgis.core"] = _qgis_core

from cost_raster import (
    _binarize,
    _binarize_dark_line,
    _corridor_half_width,
    _local_mean,
    _make_corridor_mask,
    _morph_cleanup,
    _rgb_to_luminance,
    _safe_skeletonize,
    _skeleton_cost_grid,
    _soft_dark_line_cost,
    _snap_to_foreground,
    _snap_to_best_cost,
    _disk_structuring_element,
    _box_filter_threshold,
)
from pathfinder import find_path, _find_path_dijkstra


# ---------------------------------------------------------------------------
# Helpers to create synthetic raster images
# ---------------------------------------------------------------------------


def make_line_image(height, width, row, thickness=2, bg=220, fg=30):
    """RGB image with a horizontal dark line."""
    img = np.full((height, width, 3), bg, dtype=np.float64)
    r_start = max(0, row - thickness // 2)
    r_end = min(height, row + thickness // 2 + 1)
    img[r_start:r_end, :, :] = fg
    return img


def make_diagonal_image(height, width, thickness=3, bg=220, fg=30):
    """RGB image with a diagonal dark line from top-left to bottom-right."""
    img = np.full((height, width, 3), bg, dtype=np.float64)
    for i in range(min(height, width)):
        r_start = max(0, i - thickness // 2)
        r_end = min(height, i + thickness // 2 + 1)
        c_start = max(0, i - thickness // 2)
        c_end = min(width, i + thickness // 2 + 1)
        img[r_start:r_end, c_start:c_end, :] = fg
    return img


def make_gap_image(height, width, row, thickness=2, gap_col=None, gap_width=6,
                   bg=220, fg=30):
    """RGB image with a horizontal line that has a gap."""
    img = make_line_image(height, width, row, thickness, bg, fg)
    if gap_col is None:
        gap_col = width // 2
    c_start = max(0, gap_col - gap_width // 2)
    c_end = min(width, gap_col + gap_width // 2)
    r_start = max(0, row - thickness // 2)
    r_end = min(height, row + thickness // 2 + 1)
    img[r_start:r_end, c_start:c_end, :] = bg
    return img


def make_colored_line_image(height, width, row, thickness=4,
                            bg=(220, 220, 220), fg=(200, 30, 30)):
    """RGB image with a coloured line (e.g. red pipeline on light background)."""
    img = np.full((height, width, 3), 0, dtype=np.float64)
    img[:, :, 0] = bg[0]
    img[:, :, 1] = bg[1]
    img[:, :, 2] = bg[2]
    r_start = max(0, row - thickness // 2)
    r_end = min(height, row + thickness // 2 + 1)
    img[r_start:r_end, :, 0] = fg[0]
    img[r_start:r_end, :, 1] = fg[1]
    img[r_start:r_end, :, 2] = fg[2]
    return img


# ---------------------------------------------------------------------------
# Tests: _binarize
# ---------------------------------------------------------------------------

class TestBinarize:
    def test_exact_match(self):
        img = make_line_image(50, 100, 25, thickness=4, fg=30, bg=220)
        target = np.array([30.0, 30.0, 30.0])
        mask = _binarize(img, target, threshold=10.0)
        assert mask[25, 50]
        assert not mask[0, 50]

    def test_threshold_controls_width(self):
        img = make_line_image(50, 100, 25, thickness=4, fg=30, bg=220)
        target = np.array([30.0, 30.0, 30.0])
        strict = _binarize(img, target, threshold=5.0)
        loose = _binarize(img, target, threshold=100.0)
        assert np.sum(loose) >= np.sum(strict)

    def test_colored_target(self):
        img = make_colored_line_image(50, 100, 25, thickness=4,
                                      fg=(200, 30, 30), bg=(220, 220, 220))
        target = np.array([200.0, 30.0, 30.0])
        mask = _binarize(img, target, threshold=20.0)
        assert mask[25, 50], "Should match the red line"
        assert not mask[0, 50], "Should not match the background"

    def test_output_shape_and_dtype(self):
        img = np.ones((30, 40, 3), dtype=np.float64) * 128
        mask = _binarize(img, np.array([0, 0, 0]), threshold=50.0)
        assert mask.shape == (30, 40)
        assert mask.dtype == bool

    def test_auto_dark_line_detects_thin_stroke(self):
        img = np.full((60, 120, 3), 220.0, dtype=np.float64)
        img[30, 15:105, :] = 40.0
        mask = _binarize_dark_line(img, tolerance=0.35)
        assert np.sum(mask[30, 15:105]) > 60
        assert not mask[0, 0]

    def test_auto_dark_line_handles_soft_background_gradient(self):
        img = np.zeros((80, 120, 3), dtype=np.float64)
        gradient = np.linspace(210.0, 240.0, 120)
        for band in range(3):
            img[:, :, band] = gradient[np.newaxis, :]
        img[40, 20:100, :] = 70.0
        mask = _binarize_dark_line(img, tolerance=0.4)
        assert np.sum(mask[40, 20:100]) > 50

    def test_auto_dark_line_detects_greenish_line_on_tan(self):
        img = np.full((70, 140, 3), [226.0, 214.0, 190.0], dtype=np.float64)
        img[35, 15:125, 0] = 134.0
        img[35, 15:125, 1] = 144.0
        img[35, 15:125, 2] = 112.0
        mask = _binarize_dark_line(img, tolerance=0.32)
        assert np.sum(mask[35, 15:125]) > 70
        assert not mask[5, 5]


# ---------------------------------------------------------------------------
# Tests: _morph_cleanup
# ---------------------------------------------------------------------------

class TestMorphCleanup:
    def test_removes_isolated_noise(self):
        mask = np.zeros((50, 50), dtype=bool)
        mask[10, 10] = True  # single isolated pixel
        mask[23:27, 10:40] = True  # 4px-wide line (survives opening)
        cleaned = _morph_cleanup(mask, gap_closure=0)
        assert not cleaned[10, 10], "Isolated pixel should be removed"
        assert np.sum(cleaned[23:27, :]) > 0, "Line should survive"

    def test_bridges_small_gap(self):
        mask = np.zeros((50, 100), dtype=bool)
        mask[23:27, 10:45] = True  # 4px-wide line segments
        mask[23:27, 50:90] = True  # 5-pixel gap at cols 45-49
        closed = _morph_cleanup(mask, gap_closure=4)
        # Gap should be bridged
        gap_coverage = np.sum(closed[23:27, 44:51])
        assert gap_coverage > 0, "Gap closure should bridge the gap"

    def test_empty_mask_survives(self):
        mask = np.zeros((20, 20), dtype=bool)
        result = _morph_cleanup(mask, gap_closure=3)
        assert not np.any(result)


# ---------------------------------------------------------------------------
# Tests: _safe_skeletonize
# ---------------------------------------------------------------------------

class TestSkeletonize:
    def test_thick_line_becomes_thin(self):
        mask = np.zeros((50, 100), dtype=bool)
        mask[20:30, 10:90] = True  # 10-pixel-wide horizontal band
        skeleton = _safe_skeletonize(mask)
        # Skeleton should be much thinner
        assert np.sum(skeleton) < np.sum(mask)
        # Skeleton should still span most of the line's length
        skel_cols = np.any(skeleton, axis=0)
        assert np.sum(skel_cols[10:90]) > 60, "Skeleton should span most of the line"

    def test_thin_line_preserved(self):
        mask = np.zeros((50, 100), dtype=bool)
        mask[25, 10:90] = True  # already 1px thin
        skeleton = _safe_skeletonize(mask)
        # Should be roughly the same
        assert np.sum(skeleton) > 0

    def test_empty_mask(self):
        mask = np.zeros((20, 20), dtype=bool)
        skeleton = _safe_skeletonize(mask)
        assert not np.any(skeleton)

    def test_skeleton_is_subset_of_mask(self):
        mask = np.zeros((50, 100), dtype=bool)
        mask[20:30, 10:90] = True
        skeleton = _safe_skeletonize(mask)
        assert np.all(skeleton <= mask), "Skeleton should be a subset of the mask"


# ---------------------------------------------------------------------------
# Tests: _skeleton_cost_grid
# ---------------------------------------------------------------------------

class TestSkeletonCostGrid:
    def test_cost_hierarchy(self):
        skeleton = np.zeros((30, 30), dtype=bool)
        foreground = np.zeros((30, 30), dtype=bool)
        skeleton[15, 15] = True
        foreground[14:17, 14:17] = True

        cost = _skeleton_cost_grid(skeleton, foreground)
        assert cost[15, 15] == 1.0, "Skeleton pixel should have cost 1"
        assert cost[14, 14] == 50.0, "Foreground pixel should have cost 50"
        assert np.isinf(cost[0, 0]), "Background pixel should be impassable"

    def test_shape_preserved(self):
        s = np.zeros((25, 35), dtype=bool)
        f = np.zeros((25, 35), dtype=bool)
        cost = _skeleton_cost_grid(s, f)
        assert cost.shape == (25, 35)


# ---------------------------------------------------------------------------
# Tests: _snap_to_foreground
# ---------------------------------------------------------------------------

class TestSnapToForeground:
    def test_already_on_foreground(self):
        mask = np.zeros((50, 50), dtype=bool)
        mask[25, 25] = True
        assert _snap_to_foreground((25, 25), mask, 10) == (25, 25)

    def test_snaps_to_nearest(self):
        mask = np.zeros((50, 50), dtype=bool)
        mask[25, 25] = True
        assert _snap_to_foreground((25, 28), mask, 10) == (25, 25)

    def test_returns_none_outside_radius(self):
        mask = np.zeros((50, 50), dtype=bool)
        mask[25, 25] = True
        assert _snap_to_foreground((0, 0), mask, 5) is None

    def test_empty_mask(self):
        mask = np.zeros((50, 50), dtype=bool)
        assert _snap_to_foreground((25, 25), mask, 10) is None

    def test_clamps_out_of_bounds(self):
        mask = np.zeros((50, 50), dtype=bool)
        mask[0, 0] = True
        result = _snap_to_foreground((-5, -5), mask, 20)
        assert result == (0, 0)


# ---------------------------------------------------------------------------
# Tests: pathfinder
# ---------------------------------------------------------------------------

class TestPathfinder:
    def test_straight_line_path(self):
        cost = np.ones((50, 50), dtype=np.float64)
        path = find_path(cost, (0, 0), (49, 49))
        assert path is not None
        assert path[0] == (0, 0)
        assert path[-1] == (49, 49)

    def test_follows_cheap_corridor(self):
        cost = np.full((50, 50), 100.0, dtype=np.float64)
        cost[25, :] = 1.0
        path = find_path(cost, (25, 0), (25, 49))
        assert path is not None
        rows = [p[0] for p in path]
        on_corridor = sum(1 for r in rows if r == 25)
        assert on_corridor > len(path) * 0.8

    def test_dijkstra_matches_start_end(self):
        cost = np.ones((20, 20), dtype=np.float64)
        path = _find_path_dijkstra(cost, (5, 5), (15, 15))
        assert path[0] == (5, 5)
        assert path[-1] == (15, 15)


# ---------------------------------------------------------------------------
# Integration: full skeleton pipeline on synthetic images
# ---------------------------------------------------------------------------

class TestFullPipeline:
    def _run_pipeline(self, img, target_rgb, tolerance_pct=20, gap_closure=3):
        """Run the full pipeline and return (path, skeleton, foreground)."""
        threshold = (tolerance_pct / 100.0) * 255.0
        foreground = _binarize(img, np.array(target_rgb, dtype=np.float64), threshold)
        foreground = _morph_cleanup(foreground, gap_closure)
        skeleton = _safe_skeletonize(foreground)
        return skeleton, foreground

    def test_dark_line_on_white(self):
        img = make_line_image(100, 200, row=50, thickness=6)
        skeleton, fg = self._run_pipeline(img, [30, 30, 30])

        assert np.any(skeleton), "Skeleton should have pixels"

        start = _snap_to_foreground((50, 10), skeleton, 30)
        end = _snap_to_foreground((50, 190), skeleton, 30)
        assert start is not None, "Start should snap to skeleton"
        assert end is not None, "End should snap to skeleton"

        cost = _skeleton_cost_grid(skeleton, fg)
        path = find_path(cost, start, end)
        assert path is not None, "Should find a path"
        assert len(path) > 50, "Path should span most of the line"

        # Path should stay near row 50
        rows = [p[0] for p in path]
        assert all(40 <= r <= 60 for r in rows), (
            f"Path deviated: rows {min(rows)}-{max(rows)}"
        )

    def test_colored_line(self):
        img = make_colored_line_image(100, 200, row=50, thickness=6,
                                      fg=(200, 30, 30), bg=(220, 220, 220))
        skeleton, fg = self._run_pipeline(img, [200, 30, 30])

        start = _snap_to_foreground((50, 10), skeleton, 30)
        end = _snap_to_foreground((50, 190), skeleton, 30)
        assert start is not None
        assert end is not None

        cost = _skeleton_cost_grid(skeleton, fg)
        path = find_path(cost, start, end)
        assert path is not None
        assert len(path) > 50

    def test_diagonal_line(self):
        img = make_diagonal_image(100, 100, thickness=5)
        skeleton, fg = self._run_pipeline(img, [30, 30, 30])

        start = _snap_to_foreground((10, 10), skeleton, 30)
        end = _snap_to_foreground((90, 90), skeleton, 30)
        assert start is not None
        assert end is not None

        cost = _skeleton_cost_grid(skeleton, fg)
        path = find_path(cost, start, end)
        assert path is not None
        assert len(path) > 20

    def test_gap_closure(self):
        img = make_gap_image(100, 200, row=50, thickness=6, gap_width=5)
        # Without gap closure the skeleton may be disconnected
        skeleton_no_gap, fg_no_gap = self._run_pipeline(img, [30, 30, 30], gap_closure=0)
        # With gap closure it should connect
        skeleton_gap, fg_gap = self._run_pipeline(img, [30, 30, 30], gap_closure=4)

        start = _snap_to_foreground((50, 10), skeleton_gap, 30)
        end = _snap_to_foreground((50, 190), skeleton_gap, 30)
        assert start is not None
        assert end is not None

        cost = _skeleton_cost_grid(skeleton_gap, fg_gap)
        path = find_path(cost, start, end)
        assert path is not None, "Gap closure should allow tracing across the gap"

    def test_fallback_on_no_features(self):
        """When no features match, no path should be invented through whitespace."""
        img = np.full((50, 50, 3), 200.0, dtype=np.float64)
        target = np.array([30.0, 30.0, 30.0])
        threshold = 0.10 * 255.0  # very strict — nothing matches
        fg = _binarize(img, target, threshold)
        fg = _morph_cleanup(fg, 0)
        skeleton = _safe_skeletonize(fg)

        assert not np.any(skeleton), "No skeleton expected on uniform image"

        cost = _skeleton_cost_grid(skeleton, fg)
        path = find_path(cost, (5, 5), (45, 45))
        assert path is None, "Should not route through pure background"

    def test_centerline_preference(self):
        """Path should follow the skeleton (centerline) even when foreground
        pixels provide a shorter geometric path along the edge."""
        mask = np.zeros((50, 100), dtype=bool)
        mask[20:30, 10:90] = True  # 10px wide band
        skeleton = _safe_skeletonize(mask)

        cost = _skeleton_cost_grid(skeleton, mask)

        # Find path from left to right through the band
        start = _snap_to_foreground((25, 10), skeleton, 10)
        end = _snap_to_foreground((25, 89), skeleton, 10)
        assert start is not None
        assert end is not None

        path = find_path(cost, start, end)
        assert path is not None

        # Count how many path points are on the skeleton
        on_skeleton = sum(1 for r, c in path if skeleton[r, c])
        total = len(path)
        ratio = on_skeleton / total
        assert ratio > 0.7, (
            f"Only {ratio:.0%} of path on skeleton — should prefer centerline"
        )


# ---------------------------------------------------------------------------
# Tests: utility functions
# ---------------------------------------------------------------------------

class TestDiskStructuringElement:
    def test_radius_1(self):
        se = _disk_structuring_element(1)
        assert se.shape == (3, 3)
        # Corners should be False for a disk
        assert not se[0, 0]
        assert se[1, 1]

    def test_radius_2(self):
        se = _disk_structuring_element(2)
        assert se.shape == (5, 5)
        assert se[2, 2]


class TestBoxFilterThreshold:
    def test_basic(self):
        mask = np.zeros((20, 20), dtype=bool)
        mask[10, 10] = True
        result = _box_filter_threshold(mask, 1, 0.1)
        # Should spread slightly around the pixel
        assert np.sum(result) >= 1


class TestDarkLineHelpers:
    def test_rgb_to_luminance_shape(self):
        rgb = np.ones((10, 15, 3), dtype=np.float64) * 128.0
        gray = _rgb_to_luminance(rgb)
        assert gray.shape == (10, 15)

    def test_local_mean_preserves_uniform_image(self):
        gray = np.full((20, 20), 150.0, dtype=np.float64)
        mean = _local_mean(gray, radius=4)
        assert np.allclose(mean, 150.0)

    def test_soft_dark_line_cost_follows_greenish_stroke(self):
        img = np.full((90, 160, 3), [226.0, 214.0, 190.0], dtype=np.float64)
        img[45, 20:140, 0] = 134.0
        img[45, 20:140, 1] = 144.0
        img[45, 20:140, 2] = 112.0

        cost = _soft_dark_line_cost(img, (45, 20), (45, 139), tolerance=0.3, gap_closure=2)
        start = _snap_to_best_cost((45, 20), cost, 20)
        end = _snap_to_best_cost((45, 139), cost, 20)

        assert start is not None
        assert end is not None

        path = find_path(cost, start, end)
        assert path is not None
        rows = [r for r, _c in path]
        assert max(abs(r - 45) for r in rows) <= 8


class TestCorridorMask:
    def test_contains_segment_endpoints(self):
        mask = _make_corridor_mask((60, 60), (10, 10), (50, 45), half_width=8)
        assert mask[10, 10]
        assert mask[50, 45]

    def test_excludes_distant_pixels(self):
        mask = _make_corridor_mask((80, 80), (20, 20), (20, 60), half_width=6)
        assert not mask[60, 60]

    def test_width_scales_with_segment_length(self):
        short_width = _corridor_half_width((10, 10), (20, 20), 0)
        long_width = _corridor_half_width((10, 10), (100, 100), 0)
        assert long_width > short_width


# ---------------------------------------------------------------------------
# Run tests
# ---------------------------------------------------------------------------

def run_all():
    import traceback

    test_classes = [
        TestBinarize,
        TestMorphCleanup,
        TestSkeletonize,
        TestSkeletonCostGrid,
        TestSnapToForeground,
        TestPathfinder,
        TestFullPipeline,
        TestDiskStructuringElement,
        TestBoxFilterThreshold,
        TestDarkLineHelpers,
        TestCorridorMask,
    ]

    total = 0
    passed = 0
    failed = 0
    errors = []

    for cls in test_classes:
        instance = cls()
        methods = [m for m in dir(instance) if m.startswith("test_")]
        for method_name in sorted(methods):
            total += 1
            test_id = f"{cls.__name__}.{method_name}"
            try:
                getattr(instance, method_name)()
                passed += 1
                print(f"  PASS  {test_id}")
            except Exception as e:
                failed += 1
                errors.append((test_id, traceback.format_exc()))
                print(f"  FAIL  {test_id}: {e}")

    print(f"\n{'=' * 60}")
    print(f"Results: {passed}/{total} passed, {failed} failed")
    if errors:
        print(f"\n{'=' * 60}")
        print("FAILURES:\n")
        for test_id, tb in errors:
            print(f"--- {test_id} ---")
            print(tb)

    return failed == 0


if __name__ == "__main__":
    success = run_all()
    sys.exit(0 if success else 1)
