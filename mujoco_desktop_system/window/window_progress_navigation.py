"""Experimental shape navigation with a net-progress feed supervisor.

Oscillatory instantaneous velocity is not sustained route advancement. The
supervisor compares actual arc displacement over a fixed time window with the
commanded insertion distance over the same window. No force, geometry or live
state is overwritten; the existing nonnegative velocity servo remains active.
"""
import numpy as np
from geometric_shape_navigation import GeometricShapeNavigator, configure_lab


class NetProgressWindow:
    def __init__(self, duration_s=.8):
        self.duration_s = float(duration_s)
        if not np.isfinite(self.duration_s) or self.duration_s <= 0.:
            raise ValueError('Window duration must be finite and positive')
        self.samples = []
        self.command_distance_mm = 0.
        self.previous_command_mm_s = 0.

    def observe(self, time_s, progress_mm, command_mm_s):
        values = np.asarray([time_s, progress_mm, command_mm_s], dtype=float)
        if not np.isfinite(values).all() or command_mm_s < 0.:
            raise ValueError('Expected finite time/progress and a nonnegative command')
        if self.samples and time_s <= self.samples[-1][0]:
            raise ValueError('Each observation must be a new physical frame')
        if self.samples:
            self.command_distance_mm += self.previous_command_mm_s*(time_s-self.samples[-1][0])
        self.samples.append((float(time_s), float(progress_mm), self.command_distance_mm))
        self.previous_command_mm_s = float(command_mm_s)
        while len(self.samples) > 2 and self.samples[1][0] <= time_s-self.duration_s:
            self.samples.pop(0)
        first = self.samples[0]
        elapsed = time_s-first[0]
        net = progress_mm-first[1]
        commanded = self.command_distance_mm-first[2]
        return dict(ready=elapsed >= self.duration_s-1e-8,
            elapsed_s=elapsed, net_progress_mm=net,
            net_speed_mm_s=net/max(elapsed, 1e-9),
            commanded_distance_mm=commanded,
            efficiency=net/max(commanded, .1))


class WindowProgressNavigator(GeometricShapeNavigator):
    def reset(self, path=None, position=None, rotation=None):
        super().reset(path, position, rotation)
        # Plain serializable state is used instead of retaining a simulator.
        self.net_progress_state = dict(samples=[], command_distance_mm=0., previous_command_mm_s=0.)
        self.window_feed_limit_mm_s = None

    def compute(self, *args, **kwargs):
        time_s = kwargs.get('control_time_s')
        cached = time_s is not None and time_s == self.last_control_time
        previous_command = self.navigator.previous_command.copy()
        previous_speed = self.speed
        action = super().compute(*args, **kwargs)
        if action is None or cached or time_s is None:
            return action
        window = NetProgressWindow()
        vars(window).update(self.net_progress_state)
        evidence = window.observe(time_s, action['path_progress_mm'], previous_speed)
        self.net_progress_state = {k: v for k, v in vars(window).items() if k != 'duration_s'}
        nominal = min(action['cruise_speed_mm_s'], action['curve_speed_limit_mm_s'])
        limit = nominal
        if evidence['ready'] and evidence['commanded_distance_mm'] > .4 and evidence['efficiency'] < .35:
            limit = max(self.feedback.min_forward_speed_mm_s,
                        .6 + 1.5*max(0., evidence['net_speed_mm_s']))
        if self.window_feed_limit_mm_s is None:
            self.window_feed_limit_mm_s = nominal
        self.window_feed_limit_mm_s += self.dt/(.15+self.dt)*(limit-self.window_feed_limit_mm_s)
        if kwargs.get('feed_reference') is None:
            desired = max(0., min(self.speed, self.window_feed_limit_mm_s))
            speed = max(desired, previous_speed-self.feedback.deceleration_mm_s2*self.dt)
            self.speed = self.task_speed = speed
            if self.task_speed_filtered is not None:
                self.task_speed_filtered = min(self.task_speed_filtered, speed)
            self.navigator.feed = self.navigator.feed_target = speed*self.dt
            self.navigator.previous_command[-1] = self.navigator.feed
            self.navigator.previous_command_delta = self.navigator.previous_command-previous_command
            action.update(forward_speed_mm_s=speed, insertion_step_mm=speed*self.dt,
                          insertion_delta=speed*self.dt/577.)
        action.update(net_progress_window=evidence, window_speed_limit_mm_s=self.window_feed_limit_mm_s)
        self.net_progress_state['previous_command_mm_s'] = action['forward_speed_mm_s']
        self.last_action = dict(action)
        return action
