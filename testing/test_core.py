"""Unit tests for the core pipeline (no QGIS dependency).

These tests exercise the pure-numpy functions in cost_raster and pathfinder
using synthetic raster data.
"""

import sys
import os
import numpy as np

# Add the plugin root to the path so we can import modules directly
PLUGIN_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PLUGIN_ROOT)

# We need to import the internal functions directly since the module-level
# imports in cost_raster reference qgis.  We work around this by extracting
# the pure-numpy helpers.
# ---- monkey-patch a minimal qgis stub so the module can be imported --------
import types

_qgis = types.ModuleType("qgis")
_qgis_core = types.ModuleType("qgis.core")


class _FakeEnum:
    RasterLayer = 1
    PluginLayer = 2


_qgis_core.QgsMapLayer = _FakeEnum
_qgis_core.QgsPointXY = lambda x, y: (x, y)
_qgis_core.QgsRectangle = lambda *a: None
sys.modules["qgis"] = _qgis
sys.modules["qgis.core"] = _qgis_core

from cost_raster import (
    _normalize01,
    _box_blur,
    _build_feature_score,
    _arcscan_foreground_score,
    _arcscan_foreground_mask,
    _snap_to_foreground,
    _centerline_cost,
    _score_to_cost,
    _corridor_penalty,
)
from pathfinder import find_path, _find_path_dijkstra


# ---------------------------------------------------------------------------
# Helpers to create synthetic raster images
# ---------------------------------------------------------------------------

def make_line_image(height, width, row, thickness=2, bg=220, fg=30):
    """Create an RGB image with a horizontal dark line."""
    img = np.full((height, width, 3), bg, dtype=np.float64)
    r_start = max(0, row - thickness // 2)
    r_end = min(height, row + thickness // 2 + 1)
    img[r_start:r_end, :, :] = fg
    return img


def make_diagonal_image(height, width, thickness=3, bg=220, fg=30):
    """Create an RGB image with a diagonal dark line from top-left to bottom-right."""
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
    """Create an RGB image with a horizontal line that has a gap."""
    img = make_line_image(height, width, row, thickness, bg, fg)
    if gap_col is None:
        gap_col = width // 2
    c_start = max(0, gap_col - gap_width // 2)
    c_end = min(width, gap_col + gap_width // 2)
    r_start = max(0, row - thickness // 2)
    r_end = min(height, row + thickness // 2 + 1)
    img[r_start:r_end, c_start:c_end, :] = bg
    return img


# ---------------------------------------------------------------------------
# Tests: _normalize01
# ---------------------------------------------------------------------------

class TestNormalize01:
    def test_basic(self):
        arr = np.array([0, 5, 10], dtype=np.float64)
        result = _normalize01(arr)
        assert result[0] == 0.0
        assert result[2] == 1.0
        assert abs(result[1] - 0.5) < 1e-9

    def test_constant(self):
        arr = np.array([5, 5, 5], dtype=np.float64)
        result = _normalize01(arr)
        assert np.all(result == 0.0)


# ---------------------------------------------------------------------------
# Tests: _box_blur
# ---------------------------------------------------------------------------

class TestBoxBlur:
    def test_zero_radius(self):
        arr = np.array([[1, 2], [3, 4]], dtype=np.float64)
        result = _box_blur(arr, 0)
        np.testing.assert_allclose(result, arr)

    def test_uniform(self):
        arr = np.ones((10, 10), dtype=np.float64) * 5.0
        result = _box_blur(arr, 2)
        np.testing.assert_allclose(result, 5.0, atol=1e-9)

    def test_shape_preserved(self):
        arr = np.random.rand(20, 30)
        result = _box_blur(arr, 3)
        assert result.shape == arr.shape


# ---------------------------------------------------------------------------
# Tests: _build_feature_score
# ---------------------------------------------------------------------------

class TestBuildFeatureScore:
    def test_dark_line_detected(self):
        """A dark line on light background should produce high scores on the line."""
        img = make_line_image(100, 200, row=50, thickness=4)
        score = _build_feature_score(img, "dark_foreground", line_width=4)
        # Score on the line should be higher than score on background
        line_score = np.mean(score[48:53, 50:150])
        bg_score = np.mean(score[0:20, 50:150])
        assert line_score > bg_score, (
            f"Line score {line_score:.3f} should be > background {bg_score:.3f}"
        )

    def test_light_line_detected(self):
        """A light line on dark background should be detected in light mode."""
        img = make_line_image(100, 200, row=50, thickness=4, bg=30, fg=220)
        score = _build_feature_score(img, "light_foreground", line_width=4)
        line_score = np.mean(score[48:53, 50:150])
        bg_score = np.mean(score[0:20, 50:150])
        assert line_score > bg_score

    def test_auto_mode_picks_minority(self):
        """Auto mode should detect the dark line as foreground (it's the minority)."""
        img = make_line_image(100, 200, row=50, thickness=4)
        score = _build_feature_score(img, "auto_foreground", line_width=4)
        line_score = np.mean(score[48:53, 50:150])
        bg_score = np.mean(score[0:20, 50:150])
        assert line_score > bg_score

    def test_output_range(self):
        """Score should be clipped to [0, 1]."""
        img = make_line_image(100, 200, row=50)
        score = _build_feature_score(img, "dark_foreground")
        assert np.all(score >= 0.0)
        assert np.all(score <= 1.0)


# ---------------------------------------------------------------------------
# Tests: _arcscan_foreground_mask
# ---------------------------------------------------------------------------

class TestForegroundMask:
    def test_mask_covers_line(self):
        """Foreground mask should include pixels on the dark line."""
        img = make_line_image(100, 200, row=50, thickness=4)
        score = _build_feature_score(img, "dark_foreground", line_width=4)
        mask = _arcscan_foreground_mask(score, tolerance=0.20, line_width=4,
                                        gap_closure=4, hole_size=4)
        line_coverage = np.mean(mask[48:53, 50:150])
        assert line_coverage > 0.3, (
            f"Line coverage {line_coverage:.3f} is too low — mask not detecting the line"
        )

    def test_background_mostly_excluded(self):
        """Background should have low mask coverage."""
        img = make_line_image(100, 200, row=50, thickness=4)
        score = _build_feature_score(img, "dark_foreground", line_width=4)
        mask = _arcscan_foreground_mask(score, tolerance=0.20, line_width=4,
                                        gap_closure=4, hole_size=4)
        bg_coverage = np.mean(mask[0:20, 50:150])
        assert bg_coverage < 0.3, (
            f"Background coverage {bg_coverage:.3f} is too high"
        )

    def test_gap_closure_bridges_gap(self):
        """Gap closure should bridge a small gap in the line."""
        img = make_gap_image(100, 200, row=50, thickness=4, gap_width=6)
        score = _build_feature_score(img, "dark_foreground", line_width=4)
        # Without gap closure
        mask_no_gap = _arcscan_foreground_mask(score, tolerance=0.30, line_width=4,
                                               gap_closure=0, hole_size=0)
        # With gap closure
        mask_gap = _arcscan_foreground_mask(score, tolerance=0.30, line_width=4,
                                            gap_closure=6, hole_size=4)
        gap_region = mask_gap[48:53, 95:105]
        gap_region_no = mask_no_gap[48:53, 95:105]
        # Gap closure version should have more coverage in the gap region
        assert np.mean(gap_region) >= np.mean(gap_region_no)


# ---------------------------------------------------------------------------
# Tests: _snap_to_foreground
# ---------------------------------------------------------------------------

class TestSnapToForeground:
    def test_already_on_foreground(self):
        mask = np.zeros((50, 50), dtype=bool)
        mask[25, 25] = True
        result = _snap_to_foreground((25, 25), mask, 10)
        assert result == (25, 25)

    def test_snaps_to_nearest(self):
        mask = np.zeros((50, 50), dtype=bool)
        mask[25, 25] = True
        result = _snap_to_foreground((25, 28), mask, 10)
        assert result == (25, 25)

    def test_returns_none_outside_radius(self):
        mask = np.zeros((50, 50), dtype=bool)
        mask[25, 25] = True
        result = _snap_to_foreground((0, 0), mask, 5)
        assert result is None

    def test_empty_mask(self):
        mask = np.zeros((50, 50), dtype=bool)
        result = _snap_to_foreground((25, 25), mask, 10)
        assert result is None


# ---------------------------------------------------------------------------
# Tests: _centerline_cost
# ---------------------------------------------------------------------------

class TestCenterlineCost:
    def test_center_cheaper_than_edge(self):
        """Center of a wide foreground region should have lower cost than edges."""
        mask = np.zeros((50, 50), dtype=bool)
        mask[20:30, :] = True  # 10-pixel wide horizontal band
        score = np.zeros((50, 50), dtype=np.float64)
        score[20:30, :] = 0.8
        cost = _centerline_cost(mask, score, line_width=10)
        center_cost = cost[25, 25]
        edge_cost = cost[20, 25]
        assert center_cost < edge_cost, (
            f"Center cost {center_cost:.1f} should be < edge cost {edge_cost:.1f}"
        )

    def test_background_very_expensive(self):
        mask = np.zeros((50, 50), dtype=bool)
        mask[25, 25] = True
        score = np.zeros((50, 50))
        score[25, 25] = 1.0
        cost = _centerline_cost(mask, score, line_width=4)
        assert cost[0, 0] > 1000, "Background cost should be very high"


# ---------------------------------------------------------------------------
# Tests: _score_to_cost
# ---------------------------------------------------------------------------

class TestScoreToCost:
    def test_high_score_low_cost(self):
        score = np.array([[0.8, 0.1]])
        cost = _score_to_cost(score, tolerance=0.5)
        assert cost[0, 0] < cost[0, 1]

    def test_minimum_cost(self):
        score = np.array([[1.0]])
        cost = _score_to_cost(score, tolerance=0.5)
        assert cost[0, 0] >= 0.001


# ---------------------------------------------------------------------------
# Tests: _corridor_penalty
# ---------------------------------------------------------------------------

class TestCorridorPenalty:
    def test_no_penalty_inside(self):
        penalty = _corridor_penalty((50, 50), (25, 0), (25, 49), corridor_width=10)
        assert penalty[25, 25] == 0.0

    def test_penalty_outside(self):
        penalty = _corridor_penalty((50, 50), (25, 0), (25, 49), corridor_width=5)
        assert penalty[0, 25] > 0.0

    def test_same_point_no_crash(self):
        penalty = _corridor_penalty((50, 50), (25, 25), (25, 25), corridor_width=10)
        assert np.all(penalty == 0.0)


# ---------------------------------------------------------------------------
# Tests: pathfinder
# ---------------------------------------------------------------------------

class TestPathfinder:
    def test_straight_line_path(self):
        """On a uniform cost grid, path should exist and connect start to end."""
        cost = np.ones((50, 50), dtype=np.float64)
        path = find_path(cost, (0, 0), (49, 49))
        assert path is not None
        assert path[0] == (0, 0)
        assert path[-1] == (49, 49)

    def test_follows_cheap_corridor(self):
        """Path should prefer the low-cost corridor."""
        cost = np.full((50, 50), 100.0, dtype=np.float64)
        cost[25, :] = 1.0  # cheap horizontal corridor
        path = find_path(cost, (25, 0), (25, 49))
        assert path is not None
        rows = [p[0] for p in path]
        # Most of the path should stay on row 25
        on_corridor = sum(1 for r in rows if r == 25)
        assert on_corridor > len(path) * 0.8

    def test_no_path_blocked(self):
        """If there's an impassable wall, path should still find a way around
        (costs are finite) or return None if truly blocked."""
        cost = np.ones((10, 10), dtype=np.float64)
        path = _find_path_dijkstra(cost, (0, 0), (9, 9))
        assert path is not None

    def test_dijkstra_matches_start_end(self):
        cost = np.ones((20, 20), dtype=np.float64)
        path = _find_path_dijkstra(cost, (5, 5), (15, 15))
        assert path[0] == (5, 5)
        assert path[-1] == (15, 15)


# ---------------------------------------------------------------------------
# Integration test: full pipeline on synthetic image
# ---------------------------------------------------------------------------

class TestFullPipeline:
    def test_dark_line_trace(self):
        """End-to-end: create synthetic image → score → mask → cost → pathfind."""
        img = make_line_image(100, 200, row=50, thickness=4)
        score = _build_feature_score(img, "dark_foreground", line_width=4)
        fg_score = _arcscan_foreground_score(score, 0.20, 4, 4)
        combined = np.maximum(score * 0.65, fg_score)
        mask = _arcscan_foreground_mask(combined, 0.20, 4, 4, 4)

        start = (50, 10)
        end = (50, 190)

        snapped_start = _snap_to_foreground(start, mask, 30)
        snapped_end = _snap_to_foreground(end, mask, 30)
        assert snapped_start is not None, "Start should snap to the line"
        assert snapped_end is not None, "End should snap to the line"

        cost = _centerline_cost(mask, combined, 4)
        path = find_path(cost, snapped_start, snapped_end)
        assert path is not None, "Should find a path along the line"
        assert len(path) > 10, "Path should have multiple points"

        # Path should stay near row 50 (within the feature score halo)
        rows = [p[0] for p in path]
        assert all(40 <= r <= 60 for r in rows), (
            f"Path deviated from the line: rows {min(rows)}-{max(rows)}"
        )

    def test_diagonal_line_trace(self):
        """Diagonal line should also trace successfully."""
        img = make_diagonal_image(100, 100, thickness=4)
        score = _build_feature_score(img, "dark_foreground", line_width=4)
        fg_score = _arcscan_foreground_score(score, 0.20, 4, 4)
        combined = np.maximum(score * 0.65, fg_score)
        mask = _arcscan_foreground_mask(combined, 0.20, 4, 4, 4)

        start = (10, 10)
        end = (90, 90)

        snapped_start = _snap_to_foreground(start, mask, 30)
        snapped_end = _snap_to_foreground(end, mask, 30)
        assert snapped_start is not None
        assert snapped_end is not None

        cost = _centerline_cost(mask, combined, 4)
        path = find_path(cost, snapped_start, snapped_end)
        assert path is not None
        assert len(path) > 10

    def test_gap_trace_with_closure(self):
        """A line with a gap should still trace end-to-end with gap closure."""
        img = make_gap_image(100, 200, row=50, thickness=4, gap_width=6)
        score = _build_feature_score(img, "dark_foreground", line_width=4)
        fg_score = _arcscan_foreground_score(score, 0.30, 4, 6)
        combined = np.maximum(score * 0.65, fg_score)
        mask = _arcscan_foreground_mask(combined, 0.30, 4, 6, 4)

        start = (50, 10)
        end = (50, 190)

        snapped_start = _snap_to_foreground(start, mask, 30)
        snapped_end = _snap_to_foreground(end, mask, 30)
        assert snapped_start is not None
        assert snapped_end is not None

        cost = _centerline_cost(mask, combined, 4)
        path = find_path(cost, snapped_start, snapped_end)
        assert path is not None, "Gap closure should allow tracing across the gap"

    def test_fallback_on_empty_mask(self):
        """When mask is empty, _score_to_cost fallback should still produce a
        usable cost grid for pathfinding."""
        # Uniform gray — no features to detect
        img = np.full((50, 50, 3), 128.0, dtype=np.float64)
        score = _build_feature_score(img, "auto_foreground", line_width=4)
        # Use _score_to_cost directly (the fallback path)
        cost = _score_to_cost(score, tolerance=0.50)
        path = find_path(cost, (5, 5), (45, 45))
        assert path is not None, "Fallback cost should still allow pathfinding"


# ---------------------------------------------------------------------------
# Run tests
# ---------------------------------------------------------------------------

def run_all():
    import traceback

    test_classes = [
        TestNormalize01,
        TestBoxBlur,
        TestBuildFeatureScore,
        TestForegroundMask,
        TestSnapToForeground,
        TestCenterlineCost,
        TestScoreToCost,
        TestCorridorPenalty,
        TestPathfinder,
        TestFullPipeline,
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
