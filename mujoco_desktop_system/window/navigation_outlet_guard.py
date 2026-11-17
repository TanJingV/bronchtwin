"""Forward-only navigation stop requests near an unintended terminal outlet.

This does not add collision caps, change the original target, reverse, or write
MuJoCo state. Centreline leaf planes are conservative approach boundaries, not
claims about the exact physical opening or proof that a wall was crossed.
"""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _default_curves():
    from export_terminal_branch_trajectories import DEFAULT_INPUT, read_centerline_curves
    return tuple(np.asarray(c, dtype=float) for c in read_centerline_curves(DEFAULT_INPUT))


class TerminalOutletGeometry:
    """Immutable centreline association and optional real-wall visibility index."""

    def __init__(self, curves, *, wall=None):
        from export_terminal_branch_trajectories import build_endpoint_tree
        curves = [np.asarray(c, dtype=float) for c in curves]
        if any(c.ndim != 2 or c.shape[1] != 3 or not np.isfinite(c).all() for c in curves):
            raise ValueError("Outlet centrelines must be finite Nx3 arrays")
        adjacency, self.root, terminals, self.parent = build_endpoint_tree(curves)
        self.curves, self.terminals = curves, terminals
        self.endpoints = np.asarray(terminals, dtype=float)
        self.tangents = []
        owners = {}
        for branch, leaf in enumerate(terminals, 1):
            curve_index = adjacency[leaf][0][1]
            curve = curves[curve_index]
            oriented = curve if np.allclose(curve[-1], leaf, atol=1e-8, rtol=0) else curve[::-1]
            distances = np.linalg.norm(oriented[-1]-oriented[:-1], axis=1)
            previous = np.flatnonzero(distances > 1e-8)
            if not len(previous):
                raise ValueError("Terminal centreline has no nonzero tangent")
            direction = oriented[-1]-oriented[previous[-1]]
            self.tangents.append(direction/np.linalg.norm(direction))
            owners[curve_index] = branch
        self.tangents = np.asarray(self.tangents)
        starts, ends, branch_owners, curve_ids = [], [], [], []
        for curve_index, curve in enumerate(curves):
            for a, b in zip(curve[:-1], curve[1:]):
                if np.linalg.norm(b-a) > 1e-8:
                    starts.append(a); ends.append(b)
                    branch_owners.append(owners.get(curve_index, 0))
                    curve_ids.append(curve_index)
        self.starts = np.asarray(starts)
        self.delta = np.asarray(ends)-self.starts
        self.length2 = np.sum(self.delta*self.delta, axis=1)
        self.segment_owner = np.asarray(branch_owners, dtype=int)
        self.segment_curve = np.asarray(curve_ids, dtype=int)
        self.wall = wall
        self.locator = self.wall_distance = None
        # Without a wall, synthetic tests use an explicit 4 mm reference radius.
        self.outlet_radii_mm = np.full(len(terminals), 4.)
        if wall is not None:
            import vtk
            self.locator = vtk.vtkStaticCellLocator()
            self.locator.SetDataSet(wall); self.locator.BuildLocator()
            self.wall_distance = vtk.vtkImplicitPolyDataDistance()
            self.wall_distance.SetInput(wall)
            self.outlet_radii_mm = np.array([
                abs(float(self.wall_distance.EvaluateFunction(p))) for p in self.endpoints])

    def reference(self, point):
        alpha = np.clip(np.einsum('ij,ij->i', point-self.starts, self.delta)/self.length2, 0., 1.)
        projected = self.starts+alpha[:, None]*self.delta
        distance2 = np.sum((projected-point)**2, axis=1)
        segment = int(np.argmin(distance2))
        return int(self.segment_owner[segment]), projected[segment], float(np.sqrt(distance2[segment]))

    def route_to_target(self, target):
        """Original tree route to the nearest target projection, without leaf exemption."""
        from export_terminal_branch_trajectories import build_trajectory, orient_curve
        alpha = np.clip(np.einsum('ij,ij->i', target-self.starts, self.delta)/self.length2, 0., 1.)
        projected = self.starts+alpha[:, None]*self.delta
        segment = int(np.argmin(np.sum((projected-target)**2, axis=1)))
        curve = self.curves[int(self.segment_curve[segment])]
        a, b = tuple(curve[0]), tuple(curve[-1])
        upstream = a if self.parent[b][0] == a else b
        _, records = build_trajectory(self.curves, self.root, upstream, self.parent)
        prefix = [r['point'] for r in records] if records else [np.asarray(self.root)]
        oriented = orient_curve(curve, upstream)
        projection, _, edge = self.project_polyline(target, oriented)
        points = prefix+list(oriented[1:edge+1])+[projection]
        route = np.asarray(points, dtype=float)
        return route[np.r_[True, np.linalg.norm(np.diff(route, axis=0), axis=1) > 1e-8]]

    @staticmethod
    def project_polyline(point, points):
        if len(points) == 1:
            return points[0], float(np.linalg.norm(point-points[0])), 0
        start, delta = points[:-1], np.diff(points, axis=0)
        length2 = np.sum(delta*delta, axis=1)
        alpha = np.clip(np.einsum('ij,ij->i', point-start, delta)/length2, 0., 1.)
        projected = start+alpha[:, None]*delta
        distance2 = np.sum((projected-point)**2, axis=1)
        edge = int(np.argmin(distance2))
        return projected[edge], float(np.sqrt(distance2[edge])), edge

    def local_wall_radius(self, point):
        return 4. if self.wall_distance is None else abs(float(self.wall_distance.EvaluateFunction(point)))

    def visible(self, point, reference):
        if self.locator is None or np.linalg.norm(point-reference) < 1e-5:
            return True
        import vtk
        t, sub_id, cell_id = vtk.mutable(0.), vtk.mutable(0), vtk.mutable(0)
        return not bool(self.locator.IntersectWithLine(
            point, reference, 1e-5, t, [0., 0., 0.], [0., 0., 0.], sub_id, cell_id))


class TerminalOutletGuard:
    """Stateless checks of the physical distal capsule in lung-model millimetres.

    Wrong outlets stop before the virtual terminal plane. A selected terminal
    is allowed to approach its original goal, but is not exempt from overrun.
    Check before computing or issuing the next navigation action. Target
    overrun requires the physical capsule to reach the terminal plane; the
    camera's forward offset is not used as a physical outlet probe.
    """

    def __init__(self, geometry, *, wrong_outlet_margin_mm=12., target_overrun_mm=0.,
                 target_match_mm=3., inner_wrong_outlet_margin_mm=8.):
        self.geometry = geometry
        self.wrong_outlet_margin_mm = float(wrong_outlet_margin_mm)
        self.target_overrun_mm = float(target_overrun_mm)
        self.target_match_mm = float(target_match_mm)
        self.inner_wrong_outlet_margin_mm = min(float(inner_wrong_outlet_margin_mm), self.wrong_outlet_margin_mm)
        if not np.isfinite([wrong_outlet_margin_mm, target_overrun_mm, target_match_mm,
                            inner_wrong_outlet_margin_mm]).all():
            raise ValueError("Outlet margins must be finite")
        if wrong_outlet_margin_mm < 0. or target_match_mm < 0. or inner_wrong_outlet_margin_mm < 0.:
            raise ValueError("Approach and target matching margins must be nonnegative")
        self.reset(None)

    def reset(self, target_model_mm, route_model_mm=None):
        self.target = None
        self.target_branch = None
        self.route = None
        if target_model_mm is None:
            return
        target = np.asarray(target_model_mm, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("Navigation target must be a finite 3D point")
        self.target = target.copy()
        route = (self.geometry.route_to_target(target) if route_model_mm is None
                 else np.asarray(route_model_mm, dtype=float))
        if route.ndim != 2 or route.shape[1] != 3 or not len(route) or not np.isfinite(route).all():
            raise ValueError("Selected navigation route must be a finite nonempty Nx3 array")
        self.route = route[np.r_[True, np.linalg.norm(np.diff(route, axis=0), axis=1) > 1e-8]].copy()
        distances = np.linalg.norm(self.geometry.endpoints-target, axis=1)
        nearest = int(np.argmin(distances))
        if distances[nearest] <= self.target_match_mm:
            self.target_branch = nearest+1

    def snapshot(self):
        # No motion history or latch: identical model state + target gives the
        # same result, including after a StallLab checkpoint restore.
        return {"target_model_mm": None if self.target is None else self.target.tolist(),
                "route_model_mm": None if self.route is None else self.route.tolist()}

    def restore(self, state):
        self.reset(state.get("target_model_mm"), state.get("route_model_mm"))

    def check_capsule(self, center_mm, axis, half_axis_mm, radius_mm, sim_s=0., *,
                      probe_mm=None, expected_branch=None, allow_target_overrun=True):
        if self.target is None:
            return None
        center, axis = np.asarray(center_mm, dtype=float), np.asarray(axis, dtype=float)
        if center.shape != (3,) or axis.shape != (3,) or not np.isfinite(np.r_[center, axis, half_axis_mm, radius_mm, sim_s]).all():
            raise ValueError("Distal capsule state must be finite")
        norm = np.linalg.norm(axis)
        if norm < 1e-9 or half_axis_mm < 0. or radius_mm <= 0.:
            raise ValueError("Invalid distal capsule dimensions or axis")
        axis = axis/norm
        leading_axis_point = center+float(half_axis_mm)*axis if probe_mm is None else np.asarray(probe_mm, dtype=float)
        if leading_axis_point.shape != (3,) or not np.isfinite(leading_axis_point).all():
            raise ValueError("Capsule association probe must be a finite 3D point")
        branch, reference, reference_distance = self.geometry.reference(leading_axis_point)
        if not branch or (expected_branch is not None and branch != expected_branch):
            return None
        leaf, outward = self.geometry.endpoints[branch-1], self.geometry.tangents[branch-1]
        offset = leading_axis_point-leaf
        signed_axial = float(np.dot(offset, outward))
        radial = float(np.linalg.norm(offset-signed_axial*outward))
        # A finite terminal corridor avoids confusing a distant or neighbouring
        # branch with the candidate outlet. Visibility below rejects walls
        # between the actual robot point and this terminal curve's reference.
        radial_limit = float(self.geometry.outlet_radii_mm[branch-1])+float(radius_mm)+.5
        if radial > radial_limit:
            return None
        support = float(np.dot(center-leaf, outward)
                        +half_axis_mm*abs(np.dot(axis, outward))+radius_mm)
        selected_outlet = branch == self.target_branch
        if selected_outlet and not allow_target_overrun:
            return None
        threshold = self.target_overrun_mm if selected_outlet else -self.wrong_outlet_margin_mm
        if support < threshold or not self.geometry.visible(leading_axis_point, reference):
            return None
        route_evidence = {}
        if not selected_outlet and support < -self.inner_wrong_outlet_margin_mm:
            selected_reference, route_distance, _ = self.geometry.project_polyline(leading_axis_point, self.route)
            route_radius = self.geometry.local_wall_radius(selected_reference)
            route_visible = self.geometry.visible(leading_axis_point, selected_reference)
            # Farther out, a nearby visible selected route can pass beside a
            # different terminal curve. Require independent wrong-route evidence.
            if route_visible or route_distance <= route_radius+radius_mm:
                return None
            route_evidence = dict(selected_route_reference_mm=selected_reference.tolist(),
                                  selected_route_distance_mm=route_distance,
                                  selected_route_local_wall_radius_mm=route_radius,
                                  selected_route_visible=route_visible)
        return dict(reason="target_outlet_overrun" if selected_outlet else "wrong_outlet_approach",
                    outlet_branch=branch, target_branch=self.target_branch,
                    sim_s=float(sim_s), clearance_mm=-support,
                    distance_mm=float(np.linalg.norm(offset)), radial_distance_mm=radial,
                    stop_margin_mm=0. if selected_outlet else self.wrong_outlet_margin_mm,
                    distal_surface_plane_support_mm=support, distal_axis_axial_mm=signed_axial,
                    distal_axis_tip_mm=leading_axis_point.tolist(), outlet_endpoint_mm=leaf.tolist(),
                    capsule_plane_support_mm=support, axis_probe_mm=leading_axis_point.tolist(),
                    target_model_mm=self.target.tolist(), reference_mm=reference.tolist(),
                    reference_distance_mm=reference_distance,
                    boundary_kind="conservative_terminal_approach_plane",
                    real_wall_visibility_checked=self.geometry.locator is not None,
                    approach_band="outer_route_confirmed" if route_evidence else "inner",
                    **route_evidence,
                    interpretation="Stop request for outlet approach risk; not a wall-crossing diagnosis.")


def _triangle_elements(model, flex):
    """Read one 2D flex from the packed mixed-dimension element index array."""
    if int(model.flex_dim[flex]) != 2:
        raise ValueError("Triangle wall requires a 2D flex")
    count = int(model.flex_elemnum[flex])
    # flex_elemadr counts elements, not packed vertex indices. A preceding
    # 1D rod contributes 2 indices per element rather than 3.
    if hasattr(model, 'flex_elemdataadr'):
        start = int(model.flex_elemdataadr[flex])
    else:
        start = int(np.sum((model.flex_dim[:flex]+1)*model.flex_elemnum[:flex]))
    result = np.asarray(model.flex_elem[start:start+3*count]).reshape(-1, 3)
    if result.shape != (count, 3) or np.any(result < 0) or np.any(result >= model.flex_vertnum[flex]):
        raise ValueError("Invalid triangle indices in bronchial wall")
    return result


class MujocoOutletMonitor:
    """Whole-body physical capsule checks per control frame without mutating state."""

    def __init__(self, model, data, curves=None):
        import mujoco
        self.model, self.data = model, data
        self.tip_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'distal_tip_rigid_collision')
        self.visual_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'bronchial_visual')
        self.flex = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, 'bronchial_wall_nonconvex')
        if min(self.tip_geom, self.visual_geom, self.flex) < 0:
            raise ValueError("Outlet monitoring requires the physical distal capsule and bronchial collision flex")
        if model.geom_type[self.tip_geom] != mujoco.mjtGeom.mjGEOM_CAPSULE or model.flex_dim[self.flex] != 2:
            raise ValueError("Outlet monitoring expects a capsule tip and a triangle airway wall")
        mesh = int(model.geom_dataid[self.visual_geom])
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.mesh_quat[mesh])
        self.mesh_rotation = rotation.reshape(3, 3).copy()
        self.mesh_position = model.mesh_pos[mesh].copy()
        # The known distal body's local +X points towards its tip_center site.
        # Capsule local Z can have either sign; compute that sign once.
        mujoco.mju_quat2Mat(rotation, model.geom_quat[self.tip_geom])
        self.axis_sign = 1. if rotation.reshape(3, 3)[0, 2] >= 0 else -1.
        self.radius_mm, self.half_axis_mm = model.geom_size[self.tip_geom, :2]*1000.
        self.robot_geoms = np.array([i for i in range(model.ngeom)
            if model.geom_contype[i] and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE], dtype=int)
        self.robot_radii_mm = model.geom_size[self.robot_geoms, 0]*1000.
        self.robot_half_axes_mm = model.geom_size[self.robot_geoms, 1]*1000.
        # The generator's coaxial core cylinders are wholly contained in these
        # capsules; they add contact coverage but no additional physical envelope.
        self.robot_names = [model.geom(int(i)).name for i in self.robot_geoms]
        reference = mujoco.MjData(model)
        mujoco.mj_forward(model, reference)
        lung_rotation, lung_position = self._lung_transform(reference)
        start, count = int(model.flex_vertadr[self.flex]), int(model.flex_vertnum[self.flex])
        vertices = (reference.flexvert_xpos[start:start+count]-lung_position) @ lung_rotation*1000.
        element_count = int(model.flex_elemnum[self.flex])
        triangles = _triangle_elements(model, self.flex)
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
        wall = vtk.vtkPolyData(); points = vtk.vtkPoints()
        points.SetData(numpy_to_vtk(np.ascontiguousarray(vertices), deep=True)); wall.SetPoints(points)
        cells = vtk.vtkCellArray()
        packed = np.column_stack((np.full(element_count, 3, dtype=np.int64), triangles)).ravel()
        cells.SetCells(element_count, numpy_to_vtkIdTypeArray(packed, deep=True)); wall.SetPolys(cells)
        self.geometry = TerminalOutletGeometry(_default_curves() if curves is None else curves, wall=wall)
        self.guard = TerminalOutletGuard(self.geometry)

    def _lung_transform(self, data):
        compiled = data.geom_xmat[self.visual_geom].reshape(3, 3)
        rotation = compiled @ self.mesh_rotation.T
        position = data.geom_xpos[self.visual_geom]-rotation @ self.mesh_position
        return rotation, position

    def reset(self, target_model_mm, route_model_mm=None):
        self.guard.reset(target_model_mm, route_model_mm)

    def snapshot(self):
        return self.guard.snapshot()

    def restore(self, state):
        self.guard.restore(state)

    def check(self):
        if self.guard.target is None:
            return None
        rotation, position = self._lung_transform(self.data)
        center = (self.data.geom_xpos[self.tip_geom]-position) @ rotation*1000.
        axis_world = self.data.geom_xmat[self.tip_geom].reshape(3, 3)[:, 2]*self.axis_sign
        axis = axis_world @ rotation
        event = self.guard.check_capsule(center, axis, self.half_axis_mm, self.radius_mm,
                                         sim_s=float(self.data.time))
        if event is not None:
            return dict(event, geom=self.model.geom(self.tip_geom).name, geom_id=int(self.tip_geom),
                        probe="distal_leading_axis_endpoint", monitored_capsule_count=len(self.robot_geoms))
        centers = (self.data.geom_xpos[self.robot_geoms]-position) @ rotation*1000.
        axes = self.data.geom_xmat[self.robot_geoms].reshape(-1,3,3)[:,:,2] @ rotation
        outward = self.geometry.tangents
        offsets = centers[:,None,:]-self.geometry.endpoints[None,:,:]
        axial = np.einsum('ijk,jk->ij', offsets, outward)
        axis_cos = axes @ outward.T
        support = axial+self.robot_half_axes_mm[:,None]*np.abs(axis_cos)+self.robot_radii_mm[:,None]
        radial = np.sqrt(np.maximum(0., np.einsum('ijk,ijk->ij',offsets,offsets)-axial*axial))
        radial_bound = (self.geometry.outlet_radii_mm[None,:]+self.robot_radii_mm[:,None]
                        +self.robot_half_axes_mm[:,None]+.5)
        candidates = (support >= -self.guard.wrong_outlet_margin_mm) & (radial <= radial_bound)
        if self.guard.target_branch is not None:
            candidates[:,self.guard.target_branch-1] = False
        rows, columns = np.nonzero(candidates)
        # Most exposed envelope first. Detailed association/visibility is only
        # evaluated for this small broad-phase set, not all 63 x 1011 segments.
        for order in np.argsort(-support[rows, columns]):
            row, column = int(rows[order]), int(columns[order])
            direction = 1. if axis_cos[row,column] >= 0. else -1.
            for fraction, label in ((direction,"outlet_facing_axis_endpoint"), (0.,"axis_center"),
                                    (-direction,"opposite_axis_endpoint")):
                probe = centers[row]+fraction*self.robot_half_axes_mm[row]*axes[row]
                event = self.guard.check_capsule(centers[row],axes[row],self.robot_half_axes_mm[row],
                    self.robot_radii_mm[row],float(self.data.time),probe_mm=probe,
                    expected_branch=column+1,allow_target_overrun=False)
                if event is not None:
                    return dict(event, geom=self.robot_names[row], geom_id=int(self.robot_geoms[row]),
                                probe=label, monitored_capsule_count=len(self.robot_geoms))
        return None
