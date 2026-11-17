"""Sparse waypoint indices on an unchanged dense centreline, in millimetres."""
import numpy as np

DEFAULT_WAYPOINT_SPACING_MM = 5.


def waypoint_indices(points, spacing_mm=DEFAULT_WAYPOINT_SPACING_MM, corner_degrees=25.):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('Path must contain finite XYZ points')
    if not np.isfinite(spacing_mm) or spacing_mm <= 0.:
        raise ValueError('Waypoint spacing must be positive')
    if len(points) <= 2:
        return np.arange(len(points), dtype=int)
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta,axis=1)
    arc = np.r_[0.,np.cumsum(lengths)]
    directions = delta/np.maximum(lengths[:,None],1e-12)
    corners = np.flatnonzero((np.sum(directions[:-1]*directions[1:],axis=1)
                             < np.cos(np.radians(corner_degrees)))
                            & (lengths[:-1]>1e-9) & (lengths[1:]>1e-9))+1
    anchors = np.r_[0,corners,len(points)-1]
    selected = [0]
    for stop in anchors[1:]:
        while arc[stop]-arc[selected[-1]] > spacing_mm*1.35:
            index = int(np.searchsorted(arc,arc[selected[-1]]+spacing_mm))
            if index >= stop or index <= selected[-1]:
                break
            selected.append(index)
        if stop != selected[-1]:
            selected.append(int(stop))
    return np.asarray(selected,dtype=int)


def next_waypoint_index(points, current_index, spacing_mm=DEFAULT_WAYPOINT_SPACING_MM):
    indices = waypoint_indices(points,spacing_mm)
    later = indices[indices > current_index]
    return int(later[0]) if len(later) else len(points)-1
