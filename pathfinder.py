import heapq
import numpy as np

# Try to use skimage for faster pathfinding
try:
    from skimage.graph import route_through_array
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False


def find_path(cost_grid, start, end):
    """Find the least-cost path through a 2-D cost grid.

    Parameters
    ----------
    cost_grid : numpy.ndarray
        2-D array where each cell value is the cost to traverse it.
    start : tuple of (row, col)
    end : tuple of (row, col)

    Returns
    -------
    list of (row, col) tuples, or None if no path found.
    """
    if HAS_SKIMAGE:
        return _find_path_skimage(cost_grid, start, end)
    return _find_path_dijkstra(cost_grid, start, end)


def _find_path_skimage(cost_grid, start, end):
    """Use scikit-image's route_through_array (MCP algorithm)."""
    try:
        path, _cost = route_through_array(
            cost_grid, start, end, fully_connected=True
        )
        return path
    except Exception:
        return _find_path_dijkstra(cost_grid, start, end)


def _find_path_dijkstra(cost_grid, start, end):
    """Pure-Python Dijkstra over an 8-connected pixel grid."""
    rows, cols = cost_grid.shape
    dist = np.full((rows, cols), np.inf)
    dist[start[0], start[1]] = 0.0
    prev = np.full((rows, cols, 2), -1, dtype=np.int32)
    visited = np.zeros((rows, cols), dtype=bool)

    heap = [(0.0, start[0], start[1])]

    NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1),
                 (0, -1),           (0, 1),
                 (1, -1),  (1, 0),  (1, 1)]
    SQRT2 = np.sqrt(2.0)

    while heap:
        d, r, c = heapq.heappop(heap)

        if visited[r, c]:
            continue
        visited[r, c] = True

        if r == end[0] and c == end[1]:
            break

        for dr, dc in NEIGHBORS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr, nc]:
                step = SQRT2 if (dr != 0 and dc != 0) else 1.0
                new_dist = d + cost_grid[nr, nc] * step
                if new_dist < dist[nr, nc]:
                    dist[nr, nc] = new_dist
                    prev[nr, nc] = [r, c]
                    heapq.heappush(heap, (new_dist, nr, nc))

    # Reconstruct path
    if not visited[end[0], end[1]]:
        return None

    path = []
    r, c = end
    while not (r == start[0] and c == start[1]):
        path.append((r, c))
        pr, pc = prev[r, c]
        r, c = int(pr), int(pc)
    path.append(start)
    path.reverse()
    return path
