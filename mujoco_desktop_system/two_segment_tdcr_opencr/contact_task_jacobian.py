"""Experimental local compliance including loaded wall normals and free shaft.

This is a quasi-static spring approximation, not MuJoCo's exact derivative.
Normal stiffness is a bounded secant of measured force versus contact depth.
Contact-set changes, inertia and follower coupling derivatives are omitted.
It reads the live state; it never changes geometry, force limits or poses.
"""
import numpy as np
import mujoco
from .tension_aware_task_jacobian import TensionAwareTaskObserver


def compliance_response(stiffness, moment, length_gain, command_gain, inputs,
                        contact_rows, contact_stiffness):
    hessian = np.diag(np.maximum(stiffness, 1e-6)) + moment.T @ (length_gain[:, None]*moment)
    hessian += contact_rows.T @ (contact_stiffness[:, None]*contact_rows)
    rhs = moment.T @ (command_gain[:, None]*inputs)
    return np.linalg.solve(hessian, rhs)


class ContactTaskObserver(TensionAwareTaskObserver):
    def __init__(self, controller, passive_extra_stiffness=.25):
        super().__init__(controller)
        m = self.model
        self.passive_extra_stiffness = float(passive_extra_stiffness)
        self.dofs = np.asarray([d for d in range(m.nv) if
            (m.joint(int(m.dof_jntid[d])).name or '').startswith(('section_', 'cable_stiffJ'))])
        self.dof_joint_ids = m.dof_jntid[self.dofs].copy()
        self.guide_equality = np.full(len(self.dofs), -1, dtype=int)
        self.passive_mask = np.zeros(len(self.dofs), dtype=bool)
        for i, joint in enumerate(self.dof_joint_ids):
            name = m.joint(int(joint)).name
            if name.startswith('cable_stiffJ'):
                self.passive_mask[i] = True
                self.guide_equality[i] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, 'native_guide_'+name)
        self.sparse = bool(mujoco.mj_isSparse(m))

    def constraint_row(self, row, dofs):
        d = self.data
        if not self.sparse:
            return d.efc_J.reshape(d.nefc, self.model.nv)[row, dofs].copy()
        start, count = int(d.efc_J_rowadr[row]), int(d.efc_J_rownnz[row])
        full = np.zeros(self.model.nv)
        full[d.efc_J_colind[start:start+count]] = d.efc_J[start:start+count]
        return full[dofs]

    def sample(self):
        result = super().sample()
        if result is not None:
            keys = (*result['shape_site_keys'], 'active_base')
            result['shape_site_keys'] = keys
            result['shape_offsets_mm'] = np.asarray([self.offsets_mm[k] for k in keys])
            result['shape_positions_local_mm'] = np.asarray([
                result['tasks'][k]['position_probe_mm'] for k in keys])
            result['shape_position_jacobians_local'] = np.asarray([
                result['tasks'][k]['position_jacobian_mm'] for k in keys])
            result['response_model'] = 'loaded normal secants with passive shaft compliance'
        return result

    def _joint_response(self):
        m, d = self.model, self.data
        law = self.actuator_linearization()
        self._moment.fill(0.)
        for i, actuator in enumerate(self.actuator_ids):
            start, count = int(d.moment_rowadr[actuator]), int(d.moment_rownnz[actuator])
            self._moment[i, d.moment_colind[start:start+count]] = d.actuator_moment[start:start+count]
        free = np.ones(len(self.dofs), dtype=bool)
        guided = self.guide_equality >= 0
        free[guided] = ~d.eq_active[self.guide_equality[guided]].astype(bool)
        dofs = self.dofs[free]
        stiffness = np.maximum(m.jnt_stiffness[self.dof_joint_ids[free]], 1e-6).copy()
        stiffness += self.passive_mask[free]*self.passive_extra_stiffness
        rows, gains = [], []
        for contact in d.contact:
            row = int(contact.efc_address)
            if row < 0 or d.efc_force[row] <= 1e-7:
                continue
            jac = self.constraint_row(row, dofs)
            if np.linalg.norm(jac) < 1e-12:
                continue
            depth = max(1e-5, float(contact.includemargin-contact.dist))
            rows.append(jac)
            gains.append(float(np.clip(d.efc_force[row]/depth, 100., 1e7)))
        contact_rows = np.asarray(rows).reshape(-1, len(dofs))
        response = np.zeros((len(self.dofs), 4))
        response[free] = compliance_response(stiffness, self._moment[:, dofs],
            law['length_stiffness_n_per_m'], law['control_gain_n_per_m'], self._inputs,
            contact_rows, np.asarray(gains))
        law.update(joint_response_rank=int(np.linalg.matrix_rank(response)),
            all_control_sensitivity_zero=not bool(np.any(response)),
            loaded_contact_rows=len(rows), free_passive_dofs=int(np.count_nonzero(free & self.passive_mask)),
            compliance_model='measured normal secants plus active tendons and free shaft springs')
        self.last_tendon_response = law
        return response
