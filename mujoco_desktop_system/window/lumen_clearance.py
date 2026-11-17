"""Conservative, centreline-referenced lumen queries for hollow wall meshes.

The bronchus STL encloses *wall material*, not the air-filled lumen. Both the
lumen and the exterior have positive vtkImplicitPolyDataDistance values. A
point is therefore accepted only when it is in free space, has an unobstructed
segment to its closest centreline reference, and is not beyond a leaf endpoint.
Leaf planes are virtual classification boundaries; no collision caps are added.
This is a conservative local visibility test, not whole-robot reachability.
"""
from collections import Counter

import numpy as np
import vtk


class LumenClearance:
    def __init__(self, wall, curves, tolerance_mm=1e-5):
        self.tolerance_mm = float(tolerance_mm)
        edges = vtk.vtkFeatureEdges()
        edges.SetInputData(wall)
        edges.FeatureEdgesOff()
        edges.ManifoldEdgesOff()
        edges.BoundaryEdgesOn()
        edges.NonManifoldEdgesOn()
        edges.Update()
        edge_count = edges.GetOutput().GetNumberOfCells()
        if edge_count:
            raise ValueError('Lumen queries require a closed manifold wall-material mesh; '
                             f'found {edge_count} boundary/non-manifold edges')
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(wall)
        normals.SplittingOff()
        normals.ConsistencyOn()
        normals.AutoOrientNormalsOn()
        normals.ComputePointNormalsOn()
        normals.Update()
        self.wall = vtk.vtkPolyData()
        self.wall.DeepCopy(normals.GetOutput())
        self.distance = vtk.vtkImplicitPolyDataDistance()
        self.distance.SetInput(self.wall)
        self.locator = vtk.vtkStaticCellLocator()
        self.locator.SetDataSet(self.wall)
        self.locator.BuildLocator()
        curves = [np.asarray(curve, dtype=float) for curve in curves if len(curve) >= 2]
        if not curves:
            raise ValueError('Lumen queries require a centreline reference')
        degrees = Counter(tuple(np.round(p, 6)) for c in curves for p in (c[0], c[-1]))
        starts, ends, start_leaf, end_leaf = [], [], [], []
        for curve in curves:
            for i, (a, b) in enumerate(zip(curve[:-1], curve[1:])):
                if np.linalg.norm(b-a) < 1e-9:
                    continue
                starts.append(a)
                ends.append(b)
                start_leaf.append(i == 0 and degrees[tuple(np.round(a, 6))] == 1)
                end_leaf.append(i == len(curve)-2 and degrees[tuple(np.round(b, 6))] == 1)
        if not starts:
            raise ValueError('Lumen queries require nonzero centreline segments')
        self.starts = np.asarray(starts)
        self.delta = np.asarray(ends)-self.starts
        self.length2 = np.sum(self.delta**2, axis=1)
        self.start_leaf = np.asarray(start_leaf)
        self.end_leaf = np.asarray(end_leaf)
        self.metadata = dict(method='centreline_visibility_with_terminal_planes',
                             wall_boundary_or_nonmanifold_edges=int(edge_count),
                             virtual_portal_count=sum(n == 1 for n in degrees.values()),
                             virtual_caps_affect_collision=False,
                             wall_material_is_not_lumen=True,
                             conservative_local_test=True,
                             global_self_intersections_checked=False)

    def _reference(self, point):
        alpha = np.sum((point-self.starts)*self.delta, axis=1)/self.length2
        projected = self.starts+np.clip(alpha, 0., 1.)[:, None]*self.delta
        index = int(np.argmin(np.sum((projected-point)**2, axis=1)))
        beyond = ((self.start_leaf[index] and alpha[index] < 0.) or
                  (self.end_leaf[index] and alpha[index] > 1.))
        axial_excess = (max(-alpha[index], alpha[index]-1., 0.) *
                        np.sqrt(self.length2[index])) if beyond else 0.
        outward = self.delta[index]/np.sqrt(self.length2[index])
        if alpha[index] < 0.:
            outward = -outward
        return projected[index], axial_excess, outward

    def crosses_wall(self, a, b):
        if np.linalg.norm(np.asarray(a)-b) <= self.tolerance_mm:
            return False
        t, sub_id, cell_id = vtk.mutable(0.), vtk.mutable(0), vtk.mutable(0)
        return bool(self.locator.IntersectWithLine(a, b, self.tolerance_mm,
                    t, [0., 0., 0.], [0., 0., 0.], sub_id, cell_id))

    def query(self, point, gradient=False):
        p = np.asarray(point, dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError('Expected a finite 3D point in mesh millimetres')
        reference, portal_excess, portal_outward = self._reference(p)
        wall_distance = float(self.distance.EvaluateFunction(p))
        reference_distance = float(self.distance.EvaluateFunction(reference))
        if portal_excess > self.tolerance_mm:
            reason = 'beyond_terminal_plane'
        elif wall_distance < -self.tolerance_mm:
            reason = 'wall_material'
        elif reference_distance < -self.tolerance_mm:
            reason = 'reference_in_wall'
        elif reference_distance <= self.tolerance_mm:
            reason = 'reference_on_wall_uncertain'
        elif self.crosses_wall(reference, p):
            reason = 'wall_between_point_and_lumen'
        else:
            reason = 'lumen'
        inside = reason == 'lumen'
        distance = max(wall_distance, 0.) if inside else -max(
            abs(wall_distance), portal_excess, self.tolerance_mm)
        result = dict(inside=inside, clearance_mm=distance, reason=reason,
                      reliable=not reason.startswith('reference_'),
                      wall_distance_mm=wall_distance, reference=reference)
        if gradient:
            g = [0., 0., 0.]
            self.distance.EvaluateGradient(p, g)
            g = np.asarray(g, dtype=float)
            if not inside:
                g = (-portal_outward if portal_excess > abs(wall_distance)
                     else -np.sign(wall_distance)*g)
            result['gradient'] = g
        return result

    def clearance(self, point):
        return self.query(point)['clearance_mm']
