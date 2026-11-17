"""Display-only motor position targets before simulated elastic compensation.

These are operator/navigation targets in millimetres, not encoder readings,
forces or the solver's feedback-adjusted tendon controls. Reading this module
does not change the controller, real-device synchronization or recording.
"""
from __future__ import annotations

import numpy as np


def motor_command_values(simulator):
    """Return six tendon shortening targets and one feed target, all in mm."""
    panel = simulator.physics_panel
    if panel is None:
        return [float('nan')] * 7
    controller = simulator.tendon_controller
    stamp = float(simulator.data.time)
    state = getattr(simulator, '_motor_command_plot_state', None)
    if state is None or stamp < state['time']:
        state = {'feed_mm': 0., 'feeding': False, 'time': stamp, 'mode': None}
        simulator._motor_command_plot_state = state
    state['time'] = stamp
    if panel.sync_zeroing:
        state.update(feed_mm=0., feeding=False)
        return [0.] * 7

    action = panel.auto_action
    inputs = np.asarray([s['ctrl_vec'] for s in panel.segments], dtype=float)
    held = (panel.auto_hold_vectors is not None and
            np.array_equal(inputs, panel.auto_hold_inputs))
    if panel.navigation_failure_hold:
        mode = 'failed'
        vectors = np.asarray(panel._failure_hold_vectors, dtype=float)
        feed = float(panel._failure_hold_slider_m) * 1000.
    elif held:
        mode = 'held'
        vectors = np.asarray(panel.auto_hold_vectors, dtype=float)
        neutral_rate_input = panel.input_mode == 'gamepad' or panel.dragging == 2
        if (state['mode'] != 'held' or panel.virtual_feed or state['feeding']
                or not neutral_rate_input):
            feed = float(panel.slider_val) * 577.
        else:
            feed = state['feed_mm']
    elif action is not None:
        mode = 'automatic'
        vectors = np.asarray([
            action.get('steering_proximal', action.get('steering', [0., 0.])),
            action.get('steering_distal', action.get('steering', [0., 0.]))], dtype=float)
        # Automatic feed is already advanced as an active command in physical
        # time by the navigation controller; do not integrate it a second time.
        feed = float(panel.slider_val) * 577.
    else:
        mode = 'manual'
        vectors = np.asarray([
            panel.manual_compass_motor_map @ panel._manual_bend_vector(vector, index)
            for index, vector in enumerate(inputs)
        ])
        feeding = bool(panel.virtual_feed)
        # In neutral gamepad/feed-pad mode the physics controller continually
        # follows measured feed to stop safely. Capture the explicit stop once,
        # then keep its displayed target fixed while passive settling continues.
        neutral_rate_input = panel.input_mode == 'gamepad' or panel.dragging == 2
        if feeding or state['feeding'] or not neutral_rate_input:
            feed = float(panel.slider_val) * 577.
        else:
            feed = state['feed_mm']
    state['feed_mm'] = feed
    state['feeding'] = bool(panel.virtual_feed) if action is None else False
    state['mode'] = mode

    lengths = np.concatenate([
        controller.lengths_for_vector(index, vector)
        for index, vector in enumerate(vectors)
    ])
    pulls = (controller.baseline_lengths - lengths) * 1000.
    return [*map(float, pulls), float(feed)]
