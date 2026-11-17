"""Keyboard input changes the existing compass state; V1 still maps it to motors."""
from __future__ import annotations

import math
import time


GROUPS = (frozenset(('W', 'A', 'S', 'D')), frozenset(('I', 'J', 'K', 'L')),
          frozenset(('UP_ARROW', 'DOWN_ARROW')))
SUPPORTED = frozenset().union(*GROUPS)


class SharedControls:
    def __init__(self, rate=1.0, timeout=.35):
        self.rate, self.timeout = float(rate), float(timeout)
        self.ack = 0
        self.keys = set()
        self.received_at = None
        self.last_tick = None
        self.pending_event = None
        self.suppressed = set()
        self.owned = {}

    def receive(self, message, now=None):
        """Duplicate packets are heartbeats; reliable events execute only once."""
        now = time.monotonic() if now is None else now
        seq, keys = message.get('seq'), message.get('keys')
        if type(seq) is not int or seq < self.ack or not isinstance(keys, list):
            return False
        if any(not isinstance(k, str) or k not in SUPPORTED for k in keys):
            return False
        if message.get('event') not in (None, 'reset', 'center'):
            return False
        new_keys = set(keys)
        if seq > self.ack:
            pressed = new_keys - self.keys
            self.suppressed.difference_update(i for i, group in enumerate(GROUPS) if pressed & group)
            self.pending_event = message.get('event') or self.pending_event
            self.keys = new_keys
            self.ack = seq
        self.received_at = now
        return True

    @staticmethod
    def _same(a, b):
        return all(abs(float(x)-float(y)) < 1e-10 for x, y in zip(a, b))

    def _release(self, panel, group):
        previous = self.owned.pop(group, None)
        if previous is None or panel.dragging == group:
            return
        if group < 2:
            current = panel.segments[group]['ctrl_vec']
            if not panel.virtual_hold and self._same(current, previous):
                current[:] = 0.
        elif panel.virtual_feed == previous:
            panel.virtual_feed = 0
            # The UI is a state mirror. Anchor release to measured feed so
            # its previous target cannot re-enter the worker after stopping.
            address = getattr(panel, 'slider_qpos_adr', -1)
            if address >= 0 and hasattr(panel, 'data'):
                actual = float(panel.data.qpos[address])
                panel.slider_command = actual
                panel.slider_val = min(1., max(0., actual/.577))

    def clear(self, panel):
        for group in tuple(self.owned):
            self._release(panel, group)
        self.keys.clear()
        self.suppressed.clear()
        self.pending_event = None
        self.last_tick = None

    def apply(self, panel, now=None):
        """Return 'reset' for the workbench to execute through its existing reset path."""
        now = time.monotonic() if now is None else now
        dt = min(.05, max(0., now-self.last_tick)) if self.last_tick is not None else 0.
        self.last_tick = now
        if self.pending_event == 'reset':
            self.clear(panel)
            return 'reset'
        available = (panel.input_mode == 'ui' and panel.auto_action is None
                     and not panel.sync_zeroing and not panel.navigation_failure_hold)
        if not available:
            # Do not modify targets already owned by navigation or the gamepad.
            self.owned.clear()
            self.keys.clear()
            self.pending_event = None
            return None
        if self.received_at is None or now-self.received_at > self.timeout:
            for group in tuple(self.owned):
                self._release(panel, group)
            self.keys.clear()
            self.pending_event = None
            return None
        event, self.pending_event = self.pending_event, None
        if event:
            self.clear(panel)
            if event == 'center':
                for segment in panel.segments:
                    segment['ctrl_vec'][:] = 0.
                panel.virtual_feed = 0
            return event
        directions = ((int('D' in self.keys)-int('A' in self.keys),
                       int('W' in self.keys)-int('S' in self.keys)),
                      (int('L' in self.keys)-int('J' in self.keys),
                       int('I' in self.keys)-int('K' in self.keys)))
        for group, group_keys in enumerate(GROUPS):
            held = bool(self.keys & group_keys)
            if panel.dragging == group:
                self.suppressed.add(group)
                self.owned.pop(group, None)
                continue
            if not held or group in self.suppressed:
                self._release(panel, group)
                if not held:
                    self.suppressed.discard(group)
                continue
            if group == 2:
                value = int('UP_ARROW' in self.keys)-int('DOWN_ARROW' in self.keys)
                panel.virtual_feed = value
                self.owned[group] = value
                continue
            value = panel.segments[group]['ctrl_vec']
            dx, dy = directions[group]
            length = max(1., math.hypot(dx, dy))
            x = float(value[0])+dx/length*self.rate*dt
            y = float(value[1])+dy/length*self.rate*dt
            scale = max(1., math.hypot(x, y))
            value[:] = (x/scale, y/scale)
            self.owned[group] = tuple(value)
        return None
