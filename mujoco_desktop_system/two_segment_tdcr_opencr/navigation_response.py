"""Read-only candidate tangent for the existing sleeve springs and one-way follower.

The follower Jacobian is the derivative of its applied torque w.r.t. the
MuJoCo tangent coordinates at fixed velocity. The orientation filters can
either follow their steady targets or start an actual 2-ms step with fixed
history. The full static matrix can be nonsymmetric because the follower
only applies torques at the passive joints.
"""
import mujoco
import numpy as np
from .coordinated_task_jacobian import CoordinatedTaskObserver


def sleeve_stiffness(model, dofs):
    """Hessian of the actual fixed, linear, zero-slack sleeve tendons."""
    dofs = np.asarray(dofs, dtype=int)
    h = np.zeros((len(dofs), len(dofs)))
    if int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_SPRING):
        return h
    slots = {int(d): i for i, d in enumerate(dofs)}
    for i in range(model.ntendon):
        if not (model.tendon(i).name or '').startswith('sleeve_continuity_'):
            continue
        indices = np.arange(model.tendon_adr[i], model.tendon_adr[i]+model.tendon_num[i])
        if (np.any(model.wrap_type[indices] != mujoco.mjtWrap.mjWRAP_JOINT)
                or model.tendon_lengthspring[i, 0] != model.tendon_lengthspring[i, 1]
                or np.any(model.tendon_stiffnesspoly[i])):
            raise ValueError('Expected linear, fixed, zero-slack sleeve tendon')
        row = np.zeros(len(dofs))
        for joint, coef in zip(model.wrap_objid[indices], model.wrap_prm[indices]):
            if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError('Sleeve spring must join hinge coordinates')
            j = slots.get(int(model.jnt_dofadr[joint]))
            if j is not None:
                row[j] += coef
        h += model.tendon_stiffness[i]*np.outer(row, row)
    return h


def _skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def _log_tangent(rotation, left):
    # SO(3) inverse left/right Jacobian for a left/world or right/body perturbation.
    angle = np.linalg.norm(rotation)
    a = (1./12. + angle**2/720. if angle < 1e-3
         else (1.-.5*angle/np.tan(.5*angle))/angle**2)
    s = _skew(rotation)
    return np.eye(3) + (-.5 if left else .5)*s + a*(s@s)


def _limit_ball(vec, jac, radius):
    norm = np.linalg.norm(vec)
    if norm > radius:
        n = vec/norm
        return radius*n, radius/norm*(jac-np.outer(n, n@jac))
    return vec, jac


def follower_tangent(follower, dofs, *, steady=True, data=None):
    """Return d(existing applied follower torque)/dq, same DoFs on rows/cols.

    A steady filter follows the instantaneous active and upstream curvature
    targets. With steady=False use the same previous filter state and timestep
    as one physical apply(). The derivative includes frame rotations, roll
    suppression, and tangential components of both vector norm clamps.
    """
    f = follower
    m, d = f.model, f.data if data is None else data
    dofs = np.asarray(dofs, dtype=int)
    n = len(dofs)
    slots = np.full(m.nv, -1, dtype=int)
    slots[dofs] = np.arange(n)
    q_cols = slots[f._dof_axes]
    out = np.zeros((n, n))
    rotations = d.xmat.reshape(-1, 3, 3)
    jac_buffer = np.empty((3, m.nv))
    body_jacs = {}

    def angular(body):
        if body not in body_jacs:
            mujoco.mj_jacBody(m, d, None, jac_buffer, int(body))
            body_jacs[body] = jac_buffer[:, dofs].copy()
        return body_jacs[body]

    def ball(i):
        qp = f.qpos_ids[i]
        rv = f._quaternion_rotation_vector(d.qpos[qp:qp+4])
        cols = q_cols[i]
        a = np.zeros((3, n))
        mask = cols >= 0
        a[:, cols[mask]] = _log_tangent(rv, left=False)[:, mask]
        return rv, a

    alpha = 1. if steady else float(np.clip(m.opt.timestep/(f.filter_time_constant_s+m.opt.timestep), 0., 1.))
    rb = rotations[f.base_body_id]
    jb = angular(f.base_body_id)
    active = f._rotation_vector(rb.T @ rotations[f.proximal_end_body_id])
    da = _log_tangent(active, left=True) @ (rb.T @ (angular(f.proximal_end_body_id)-jb))
    active[0] = 0.
    da[0] = 0.
    active_world = rb @ ((1.-alpha)*f.filtered_active_rotation+alpha*active)
    ja_world = -_skew(active_world)@jb + rb@(alpha*da)
    upstream = f.tip_start_index-1
    cur, dcur = ball(upstream)
    cur[0] = 0.
    dcur[0] = 0.
    parent = f.parent_body_ids[upstream]
    up_world = rotations[parent] @ cur/f.upstream_length
    ju = alpha*(-_skew(up_world)@angular(parent)+rotations[parent]@dcur/f.upstream_length)
    up_world = (1.-alpha)*f.filtered_upstream_curvature+alpha*up_world
    for i, parent in enumerate(f.parent_body_ids):
        rows = q_cols[i]
        valid = rows >= 0
        if not np.any(valid):
            continue
        tip = i >= f.tip_start_index
        if tip:
            blend = f.tip_blend[i-f.tip_start_index]
            a = f.tip_length*blend/f.proximal_length
            b = f.tip_length*(1.-blend)
            world = a*active_world + b*up_world
            jworld = a*ja_world + b*ju
        else:
            a = f.follow_ratio*f.weights[i]
            world = a*active_world
            jworld = a*ja_world
        # A derivative of R.T @ v includes R.T @ (v cross omega).
        desired = rotations[parent].T @ world
        deriv = rotations[parent].T @ (jworld+_skew(world)@angular(parent))
        desired[0] = 0.
        deriv[0] = 0.
        if f.maximum_joint_angles[i] > 0.:
            desired, deriv = _limit_ball(desired, deriv, f.maximum_joint_angles[i])
        q, dq = ball(i)
        k = min(f.coupling_stiffness, 8.) if tip else f.coupling_stiffness
        kd = min(f.coupling_damping, .1) if tip else f.coupling_damping
        kref = k + (m.jnt_stiffness[f.joint_ids[i]] if tip else 0.)
        torque = kref*desired-k*q-kd*d.qvel[f._dof_axes[i]]
        _, dtau = _limit_ball(torque, kref*deriv-k*dq, f.maximum_torque)
        out[rows[valid]] = dtau[valid]
    return out


class SleeveFollowerObserver(CoordinatedTaskObserver):
    """Standalone comparison observer with the original task/force output schema."""

    def __init__(self, controller, follower, *, steady=True):
        super().__init__(controller)
        self.follower = follower
        self.steady = steady
        self._sleeve_k = sleeve_stiffness(self.model, self.dofs)

    def sample(self):
        result = super().sample()
        if result is None:
            return result
        model, data = self.model, self.data
        tip = model.site('tip_center').id
        lung = model.geom('bronchial_visual').id
        jp, jr = np.empty((3, model.nv)), np.empty((3, model.nv))
        mujoco.mj_jacSite(model, data, jp, None, tip)
        tip_velocity = 1000.*(jp@data.qvel)
        mujoco.mj_jacGeom(model, data, jp, jr, lung)
        lung_velocity = 1000.*(jp@data.qvel)+np.cross(
            jr@data.qvel, 1000.*(data.site_xpos[tip]-data.geom_xpos[lung]))
        result['relative_tip_velocity_local_mm_s'] = result['probe_rotation_world'].T@(tip_velocity-lung_velocity)
        return result

    def _joint_response(self):
        m, d = self.model, self.data
        law = self.actuator_linearization(include_motor_map=True)
        self._moment.fill(0.)
        for i, actuator in enumerate(self.actuator_ids):
            start, count = int(d.moment_rowadr[actuator]), int(d.moment_rownnz[actuator])
            self._moment[i, d.moment_colind[start:start+count]] = d.actuator_moment[start:start+count]
        free = np.ones(len(self.dofs), dtype=bool)
        guided = self.guide_equality >= 0
        free[guided] = ~d.eq_active[self.guide_equality[guided]].astype(bool)
        dofs = self.dofs[free]
        moment = self._moment[:, dofs]
        length_gain = law['length_stiffness_n_per_m']
        motor_rhs = moment.T @ (law['control_gain_n_per_m'][:, None]*self._inputs)
        feed_rhs = -moment.T @ (length_gain*self._moment[:, self.feed_dof])
        k = np.maximum(m.jnt_stiffness[self.dof_joint_ids[free]], 1e-6)
        h = np.diag(k) + self._sleeve_k[np.ix_(free, free)] + moment.T @ (length_gain[:, None]*moment)
        h -= follower_tangent(self.follower, dofs, data=d, steady=self.steady)
        rows, gains, feeds = [], [], []
        wall_indices, wall_jacobians = [], []
        wall = (self.wall_flex_id >= 0) & (d.contact.dim == 1) & np.any(d.contact.flex == self.wall_flex_id, axis=1)
        selected = np.r_[dofs, self.feed_dof]
        for i, contact in enumerate(d.contact):
            row = int(contact.efc_address)
            if row < 0 or d.efc_force[row] <= 0.:
                continue
            jac = self.constraint_row(row, selected)
            if wall[i]:
                wall_indices.append(i)
                wall_jacobians.append(jac)
            if d.efc_force[row] > 1e-7 and np.linalg.norm(jac) >= 1e-12:
                depth = max(1e-5, float(contact.includemargin-contact.dist))
                rows.append(jac[:-1])
                feeds.append(jac[-1])
                gains.append(np.clip(d.efc_force[row]/depth, 100., 1e7))
        rows = np.asarray(rows).reshape(-1,len(dofs))
        gains = np.asarray(gains)
        h += rows.T @ (gains[:,None]*rows)
        feed_rhs -= rows.T @ (gains*feeds)
        response = np.zeros((len(self.dofs), 5))
        response[free] = np.linalg.solve(h, np.column_stack([motor_rhs,feed_rhs]))
        self.feed_joint_response = response[:,4]
        law.update(wall_response=self._wall_response(wall_indices, wall_jacobians, response[free]),
                   joint_response_rank=int(np.linalg.matrix_rank(response[:,:4])),
                   all_control_sensitivity_zero=not bool(np.any(response[:,:4])),
                   loaded_contact_rows=len(rows), free_passive_dofs=int(np.count_nonzero(free & self.passive_mask)))
        self.last_tendon_response = law
        return response[:,:4]


def make_observer(backend):
    return SleeveFollowerObserver(backend.sim.tendon_controller, backend.sim.passive_follower_controller)
