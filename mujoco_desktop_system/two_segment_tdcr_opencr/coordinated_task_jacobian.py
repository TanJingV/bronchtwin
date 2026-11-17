"""Experimental motor and insertion response in one local compliance model.

The feed column is per mm of slider displacement, with the slider prescribed
and free joint motion solved under loaded contact normals. It is a local
quasi-static approximation; joint-limit changes and dynamics remain omitted.
"""
import mujoco
import numpy as np
from .contact_task_jacobian import ContactTaskObserver


def coupled_response(stiffness, moment, length_gain, command_gain, inputs,
                     contact_rows, contact_stiffness, tendon_feed, contact_feed):
    h = np.diag(np.maximum(stiffness, 1e-6)) + moment.T @ (length_gain[:, None]*moment)
    h += contact_rows.T @ (contact_stiffness[:, None]*contact_rows)
    motor_rhs = moment.T @ (command_gain[:, None]*inputs)
    feed_rhs = -(moment.T @ (length_gain*tendon_feed)
                 + contact_rows.T @ (contact_stiffness*contact_feed))
    return np.linalg.solve(h, np.column_stack([motor_rhs, feed_rhs]))


class CoordinatedTaskObserver(ContactTaskObserver):
    def __init__(self, controller):
        super().__init__(controller)
        self.feed_dof = int(self.model.jnt_dofadr[self.model.joint('slid_M').id])
        self.feed_joint_response = np.zeros(len(self.dofs))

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
        rows, gains, feeds = [], [], []
        for contact in d.contact:
            row = int(contact.efc_address)
            if row < 0 or d.efc_force[row] <= 1e-7:
                continue
            jac = self.constraint_row(row, np.r_[dofs, self.feed_dof])
            if np.linalg.norm(jac) < 1e-12:
                continue
            rows.append(jac[:-1]); feeds.append(jac[-1])
            depth = max(1e-5, float(contact.includemargin-contact.dist))
            gains.append(float(np.clip(d.efc_force[row]/depth, 100., 1e7)))
        response = np.zeros((len(self.dofs), 5))
        response[free] = coupled_response(stiffness, self._moment[:, dofs],
            law['length_stiffness_n_per_m'], law['control_gain_n_per_m'], self._inputs,
            np.asarray(rows).reshape(-1, len(dofs)), np.asarray(gains),
            self._moment[:, self.feed_dof], np.asarray(feeds))
        self.feed_joint_response = response[:, 4]
        law.update(joint_response_rank=int(np.linalg.matrix_rank(response[:, :4])),
            all_control_sensitivity_zero=not bool(np.any(response[:, :4])),
            loaded_contact_rows=len(rows),
            free_passive_dofs=int(np.count_nonzero(free & self.passive_mask)))
        self.last_tendon_response = law
        return response[:, :4]

    def sample(self):
        result = super().sample()
        if result is None:
            return result
        frame = result['probe_rotation_world']
        for key, task in result['tasks'].items():
            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, task['site_id'])
            # Position: metres/metre == millimetres/millimetre.
            task['feed_position_jacobian'] = frame.T @ (
                self._jacp[:, self.feed_dof] + self._jacp[:, self.dofs]@self.feed_joint_response)
            # Angular: radians per millimetre of commanded slide.
            task['feed_angular_jacobian'] = frame.T @ (
                self._jacr[:, self.feed_dof] + self._jacr[:, self.dofs]@self.feed_joint_response)/1000.
        result['tip_feed_position_jacobian_local'] = result['tasks']['tip']['feed_position_jacobian']
        result['tip_feed_angular_jacobian_local'] = result['tasks']['tip']['feed_angular_jacobian']
        result['shape_feed_position_jacobians_local'] = np.array([
            result['tasks'][key]['feed_position_jacobian'] for key in result['shape_site_keys']])
        result['response_model'] = 'joint motor/insertion loaded-contact compliance'
        return result
