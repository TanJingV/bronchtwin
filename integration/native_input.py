"""Blender mouse controls write the existing panel state, without control math."""
from __future__ import annotations

import math
import time

import numpy as np


class NativeInput:
    """Receive new, acknowledged-session packets after SharedControls validation."""

    def __init__(self, simulator):
        self.sim = simulator
        self.drag = None
        self.feed = 0
        self.stopped = False

    def _manual(self):
        p = self.sim.physics_panel
        return p.input_mode == 'ui' and p.auto_action is None and not p.sync_zeroing

    def _available(self):
        return (self._manual() and not self.sim._runtime_failed and
                (not self.sim.physics_panel.navigation_failure_hold or self.stopped))

    def _anchor_feed(self):
        p = self.sim.physics_panel
        p.virtual_feed = 0
        if p.slider_qpos_adr >= 0:
            p.slider_command = float(p.data.qpos[p.slider_qpos_adr])
            p.slider_val = min(1., max(0., p.slider_command / .577))

    def _release_drag(self):
        p = self.sim.physics_panel
        owned, self.drag = self.drag, None
        if owned is None or not self._manual():
            return
        index, vector = owned
        # A new owner may have replaced the vector since the last mouse packet.
        if p.dragging == index and np.allclose(p.segments[index]['ctrl_vec'], vector,
                                               rtol=0., atol=1e-10):
            p.dragging = None
            if not p.virtual_hold:
                p.segments[index]['ctrl_vec'][:] = 0.

    def _release_feed(self):
        p = self.sim.physics_panel
        owned, self.feed = self.feed, 0
        if owned and self._manual() and p.dragging == 2 and p.virtual_feed == owned:
            p.dragging = None
            self._anchor_feed()

    def clear(self):
        """Release only mouse state owned here; never reset navigation/gamepad."""
        self._release_drag()
        self._release_feed()

    def tick(self, now=None):
        now = time.monotonic() if now is None else now
        if not self.sim.physics_panel.navigation_failure_hold:
            self.stopped = False
        last = self.sim._keyboard.received_at
        if (last is None or now - last > self.sim._keyboard.timeout or
                not self._manual() or self.sim._runtime_failed):
            self.clear()

    def _resume(self):
        if self.stopped:
            self.sim.set_navigation_failure_hold(False)
            self.stopped = False

    def receive(self, message, now=None):
        """Only call for a new sequence; retransmitted heartbeats must not replay."""
        p = self.sim.physics_panel
        command = message.get('control')
        if command is None:
            if message.get('event') == 'reset':
                self.clear()
                self.stopped = False
            elif message.get('event') == 'center' and self._available():
                self._resume()
                self.clear()
            # A deliberate new keyboard input may resume our own Stop latch.
            elif message.get('keys') and self._available():
                self._resume()
            return False
        if not isinstance(command, dict) or not isinstance(command.get('action'), str):
            return False
        action = command['action']
        if action == 'release':
            self.clear()
            self.sim._keyboard.clear(p)
            return True
        if action == 'stop':
            was_held = p.navigation_failure_hold
            self.clear()
            self.sim._keyboard.clear(p)
            self.sim.set_navigation_failure_hold(True)
            self.stopped = self.stopped or not was_held
            return True
        if action == 'reset':
            self.clear()
            self.sim._keyboard.clear(p)
            self.stopped = False
            reset = self.sim.initial_pose_reset_callback or self.sim.set_robot_initial_pose
            reset(self.sim.robot_translation_mm.copy(), self.sim.robot_rotation_rpy_deg.copy())
            return True
        if action == 'compass':
            index, dragging = command.get('index'), command.get('dragging')
            if type(index) is not int or index not in (0, 1) or type(dragging) is not bool:
                return False
            if not dragging:
                if self.drag is not None and self.drag[0] == index:
                    self._release_drag()
                return True
            try:
                vector = np.asarray(command.get('vector'), dtype=float)
            except (ValueError, TypeError, OverflowError):
                return False
            if vector.shape != (2,) or not np.isfinite(vector).all():
                return False
            if not self._available():
                return False
            self._resume()
            self.clear()
            vector = vector / max(1., float(np.linalg.norm(vector)))
            p.segments[index]['ctrl_vec'][:] = vector
            p.dragging = index
            self.drag = (index, tuple(vector))
            return True
        if action == 'feed':
            value = command.get('value')
            if type(value) not in (int, float) or not math.isfinite(value) or value not in (-1, 0, 1):
                return False
            if not value:
                self._release_feed()
                return True
            if not self._available():
                return False
            self._resume()
            self._release_drag()
            p.dragging = 2
            p.virtual_feed = self.feed = int(value)
            return True
        if action in ('hold', 'passive_lock', 'lung') and type(command.get('enabled')) is not bool:
            return False
        if not self._available():
            return False
        if action == 'hold':
            p.virtual_hold = command['enabled']
            if not p.virtual_hold:
                self._release_drag()
                for segment in p.segments:
                    segment['ctrl_vec'][:] = 0.
        elif action == 'center':
            self._resume()
            self.clear()
            self.sim._keyboard.clear(p)
            for segment in p.segments:
                segment['ctrl_vec'][:] = 0.
            self._anchor_feed()
        elif action == 'passive_lock':
            self.clear()
            p.set_passive_debug_lock(command['enabled'])
        elif action == 'lung':
            self.clear()
            p.set_lung_model_enabled(command['enabled'])
        elif action == 'pose_editor':
            self.clear()
            self.sim.show_robot_pose_control()
        else:
            return False
        return True
