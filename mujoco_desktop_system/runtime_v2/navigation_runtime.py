"""Captured-shape station keeping through existing physical actuator references.

This model's breathing translation and insertion axes must be aligned. Accepted
tendon references remain fixed while insertion follows lung translation.
Original endpoint qualification remains outside this class.
"""
import numpy as np


class NavigationRuntime:
    def __init__(self, backend, observer_factory):
        self.backend = backend
        self.sim, self.data = backend.sim, backend.data
        self.panel = self.sim.physics_panel
        observer = observer_factory(backend)
        backend._navigation_observer = observer
        backend._navigation_dofs = np.r_[observer.dofs, observer.feed_dof]
        self.reset()

    def reset(self):
        self.state = dict(target=None, motor=None, origin_world=None, origin_slide=None,
                          lengths=None, axis=None, anchor=None, last_time=None)
        self.command = None

    def _holding_allowed(self):
        panel = self.panel
        if panel.virtual_feed or panel.dragging or panel.sync_zeroing:
            return False
        capture = bool((panel.auto_action or {}).get('endpoint_contact_settling'))
        return capture or (panel.auto_hold_vectors is not None and np.array_equal(
            np.asarray([s['ctrl_vec'] for s in panel.segments]), panel.auto_hold_inputs))

    def after_input(self, payload):
        state, sim, panel = self.state, self.sim, self.panel
        capture = bool((payload['auto_action'] or {}).get('endpoint_contact_settling'))
        holding = capture or bool(payload.get('parked_navigation'))
        entering = holding and state['target'] is None
        if not holding:
            state['target'] = None
        if payload['virtual_feed'] or payload['dragging'] or payload['sync_zeroing']:
            state['target'] = None
            entering = False
        if entering:
            rotation, shift = sim.get_lung_auto_registration(refresh=False)
            state.update(target=rotation@sim._navigation_tip_matrix()[:3, 3]+shift,
                         motor=sim.tendon_controller.segment_vectors.copy(),
                         origin_world=None, lengths=None, last_time=None)
        if state['target'] is not None and payload['auto_action'] is None:
            panel.auto_hold_vectors = state['motor'].copy()

    def before_control(self):
        state, sim, panel, data = self.state, self.sim, self.panel, self.data
        self.command = None
        if state['target'] is not None and not self._holding_allowed():
            state['target'] = None
        if state['target'] is None:
            state.update(origin_world=None, lengths=None, last_time=None)
            return
        rotation, shift = sim.get_lung_auto_registration(refresh=False)
        world = rotation.T@(state['target']-shift)
        actual = float(data.qpos[panel.slider_qpos_adr])
        now = float(data.time)
        if state['origin_world'] is None:
            model = self.backend.model
            axis = data.xaxis[model.joint('slid_M').id].copy()
            if float(axis@data.xaxis[model.joint('lung_breath_translation').id]) < .99:
                raise ValueError('Station translation requires aligned insertion/breathing axes')
            state.update(origin_world=world.copy(), origin_slide=actual,
                         lengths=data.ctrl[sim.tendon_controller.actuator_ids].copy(),
                         anchor=actual, last_time=now, axis=axis)
        requested = state['origin_slide']+float(state['axis']@(world-state['origin_world']))/1000.
        dt = max(0., min(.004, now-state['last_time']))
        anchor = float(np.clip(requested, max(0., state['origin_slide']-.008, actual-.0015),
                               min(.577, state['origin_slide']+.008, actual+.0015)))
        anchor = float(np.clip(anchor, state['anchor']-.010*dt, state['anchor']+.010*dt))
        state.update(anchor=anchor, last_time=now)
        self.command = anchor

    def after_control(self):
        if self.command is None:
            return
        if not self._holding_allowed():
            self.state.update(target=None, origin_world=None, lengths=None, last_time=None)
            self.command = None
            return
        tendon = self.sim.tendon_controller
        tendon.target_lengths[:] = self.state['lengths']
        self.data.ctrl[tendon.actuator_ids] = self.state['lengths']
        self.panel.slider_command = self.command
        self.panel.slider_val = self.command/.577
        self.data.ctrl[self.panel.slider_act] = self.command
        self.sim.navigation_contact_guard.command = self.command
