"""Experimental joint bend/feed resolved-rate tracking, never a pose override.

Existing path association, waypoint semantics, force servo and outlet monitor
are retained. A five-input bounded velocity solve replaces independent bend
position chasing and feed scheduling. Requires physical branch validation.
"""
import math
from dataclasses import dataclass
import numpy as np
from scipy.optimize import lsq_linear
from closed_loop_navigation import ClosedLoopNavigator
from task_space_navigation import TaskSpaceFeedbackConfig, TaskSpaceNavigator
from window_progress_navigation import NetProgressWindow


@dataclass
class CoordinatedVelocityFeedbackConfig(TaskSpaceFeedbackConfig):
    turn_min_speed_ratio: float = .35
    lateral_acceleration_mm_s2: float = 30.
    terminal_capture_mm: float = 8.
    # Kept experimental: the four-route comparison made final capture slower.
    progress_supervision_enabled: bool = False


def bounded_velocity_solve(matrix, target, motor_rate_limits, feed_maximum,
                           feed_minimum=.0, damping=1.):
    matrix, target = np.asarray(matrix), np.asarray(target)
    if matrix.ndim != 2 or matrix.shape[1] != 5 or target.shape != (len(matrix),):
        raise ValueError('Expected a finite Nx5 task and N-vector target')
    limits = np.asarray(motor_rate_limits, dtype=float)
    if limits.shape != (4,) or not np.isfinite(matrix).all() or not np.isfinite(target).all():
        raise ValueError('Invalid task or motor rate limits')
    if np.any(limits <= 0.) or not 0. <= feed_minimum <= feed_maximum or damping <= 0.:
        raise ValueError('Invalid velocity bounds')
    # Each XY pair stays inside its circular rate bound even at box corners.
    scales = np.r_[limits / math.sqrt(2.), max(feed_maximum, 1e-9)]
    a = np.vstack([matrix*scales, damping*np.eye(5)])
    b = np.r_[target, np.zeros(4), damping]  # weak preference for nominal feed
    low = np.r_[-np.ones(4), feed_minimum/max(feed_maximum, 1e-9)]
    high = np.ones(5)
    # scipy requires strict bounds; zero feed is a separate fixed-input solve.
    if feed_maximum <= feed_minimum+1e-10:
        reduced = matrix[:, :4]*scales[:4]
        fixed_target = target-matrix[:, 4]*feed_minimum
        fit = lsq_linear(np.vstack([reduced, damping*np.eye(4)]),
            np.r_[fixed_target, np.zeros(4)], bounds=(-1., 1.), method='bvls', tol=1e-7)
        command = np.r_[fit.x*scales[:4], feed_minimum]
    else:
        fit = lsq_linear(a, b, bounds=(low, high), method='bvls', tol=1e-7)
        command = fit.x*scales
    return command, dict(cost=float(np.linalg.norm(matrix@command-target)),
                         solver_success=bool(fit.success), iterations=int(fit.nit))


class CoordinatedVelocityNavigator(TaskSpaceNavigator):
    def __init__(self, navigator, control_dt_s, feedback=None):
        cfg = feedback or CoordinatedVelocityFeedbackConfig()
        super().__init__(navigator, control_dt_s, cfg)

    def reset(self, path=None, position=None, rotation=None):
        super().reset(path, position, rotation)
        self.coordinated_progress_state = dict(samples=[], command_distance_mm=0., previous_command_mm_s=0.)
        self.realized_feed_limit_mm_s = None

    def compute(self, position, rotation, target_index, point_threshold,
                centerline_tolerance, max_step, speed_scale=1., control_time_s=None,
                feed_reference=None, **kwargs):
        cached = control_time_s is not None and control_time_s == self.last_control_time
        before = self.motor.copy()
        prior = self.navigator.previous_command.copy()
        speed_before = self.speed
        # Only association/gate/curvature/rate metadata from the old tracker.
        action = ClosedLoopNavigator.compute(self, position, rotation, target_index,
            point_threshold, centerline_tolerance, max_step, speed_scale,
            control_time_s, feed_reference, **kwargs)
        obs = self.task_observation
        if action is None or cached or obs is None:
            return action
        self.motor = before
        p, rotation = np.asarray(position), np.asarray(rotation)
        s = action['path_progress_mm']
        remaining = self.arc[-1]-s
        tangent = self.path_tangent(s+self.feedback.tangent_preview_mm)
        axis = rotation.T@tangent
        cross = np.array([-axis[1], axis[0], 0.])
        angle = math.atan2(np.linalg.norm(cross), axis[2])
        if np.linalg.norm(cross) < 1e-9 and axis[2] < 0.:
            cross = np.array([0., 1., 0.])
        error_axis = cross/max(np.linalg.norm(cross), 1e-9)*min(angle, math.radians(60.))
        nominal = min(action['cruise_speed_mm_s'], action['curve_speed_limit_mm_s'])
        progress_evidence = None
        if control_time_s is not None and getattr(self.feedback, 'progress_supervision_enabled', False):
            window = NetProgressWindow()
            vars(window).update(self.coordinated_progress_state)
            progress_evidence = window.observe(control_time_s, s, speed_before)
            self.coordinated_progress_state = {k: v for k, v in vars(window).items() if k != 'duration_s'}
            cap = nominal
            if (progress_evidence['ready'] and progress_evidence['commanded_distance_mm'] > .4
                    and progress_evidence['efficiency'] < .35):
                floor = self.feedback.min_forward_speed_mm_s
                cap = floor+1.5*max(0., progress_evidence['net_speed_mm_s'])
            if self.realized_feed_limit_mm_s is None:
                self.realized_feed_limit_mm_s = nominal
            self.realized_feed_limit_mm_s += self.dt/(.15+self.dt)*(cap-self.realized_feed_limit_mm_s)
            nominal = min(nominal, self.realized_feed_limit_mm_s)
        if feed_reference is not None:
            nominal = float(feed_reference['speed_mm_s'])
        terminal = remaining < self.feedback.terminal_capture_mm
        target = self.path[-1] if terminal else self.point(s)
        correction = rotation.T@(target-p)
        if not terminal:
            correction -= axis*np.dot(axis, correction)
        correction *= min(1., 8./max(np.linalg.norm(correction), 1e-9))
        desired_speed = nominal*max(.05, math.cos(angle))
        if terminal:
            desired_speed = min(desired_speed, 2.*max(0., np.linalg.norm(self.path[-1]-p)-point_threshold))
        velocity = desired_speed*axis + 3.*correction
        matrices = [np.column_stack([obs['tip_position_jacobian_local'],
                                     obs['tip_feed_position_jacobian_local']])]
        targets = [velocity]
        matrices.append(8.*np.column_stack([obs['tip_angular_jacobian_local'][:2],
                                           obs['tip_feed_angular_jacobian_local'][:2]]))
        targets.append(8.*3.*error_axis[:2])
        count = len(obs['shape_offsets_mm'])
        shape_weight = math.sqrt(.4/max(1, count))
        for i, offset in enumerate(obs['shape_offsets_mm']):
            station = s-float(offset)
            local_axis = rotation.T@self.path_tangent(station)
            error = rotation.T@(self.extended_point(station)-p)-obs['shape_positions_local_mm'][i]
            error -= local_axis*np.dot(local_axis, error)
            error *= min(1., 8./max(np.linalg.norm(error), 1e-9))
            matrices.append(shape_weight*np.column_stack([
                obs['shape_position_jacobians_local'][i], obs['shape_feed_position_jacobians_local'][i]]))
            targets.append(shape_weight*(desired_speed*local_axis+2.*error))
        cfg = self.feedback
        rates = np.r_[np.repeat(cfg.max_bend_rate_deg_s/160., 2),
                      np.repeat(cfg.distal_bend_rate_deg_s/160., 2)]
        minimum = min(cfg.min_forward_speed_mm_s, nominal)
        if feed_reference is not None:
            minimum = nominal
        command, diagnostic = bounded_velocity_solve(np.vstack(matrices), np.concatenate(targets),
            rates, nominal, minimum)
        proposal = self._limit_sections(before+command[:4].reshape(2, 2)*self.dt, self.section_bend_limit)
        delta = proposal-before
        sections = np.array([delta[0], delta[1]-self.motor_map@delta[0]])
        bounds = np.minimum(cfg.max_bend_step_deg,
            np.array([cfg.max_bend_rate_deg_s, cfg.distal_bend_rate_deg_s])*self.dt)/160.
        norms = np.maximum(np.linalg.norm(delta, axis=1), np.linalg.norm(sections, axis=1))
        scale = min(1., float(np.min(bounds/np.maximum(norms, 1e-12))))
        delta *= scale; sections *= scale
        self.motor = before+delta
        desired_feed = max(minimum, command[4]*scale)
        if feed_reference is not None:
            desired_feed = nominal
        acceleration = cfg.acceleration_mm_s2 if feed_reference is None else feed_reference['acceleration_mm_s2']
        deceleration = cfg.deceleration_mm_s2 if feed_reference is None else feed_reference['deceleration_mm_s2']
        self.speed = float(np.clip(desired_feed,
            speed_before-deceleration*self.dt, speed_before+acceleration*self.dt))
        self.speed = max(0., self.speed)
        actual = np.r_[self.motor[0], self.motor[1]-self.motor_map@self.motor[0]]
        nav = self.navigator
        nav.proximal, nav.distal = actual[:2].copy(), actual[2:].copy()
        nav.feed = nav.feed_target = self.speed*self.dt
        nav.previous_command = np.r_[actual, nav.feed]
        nav.previous_command_delta = nav.previous_command-prior
        action.update(steering_proximal=self.motor[0].tolist(), steering_distal=self.motor[1].tolist(),
            insertion_step_mm=nav.feed, insertion_delta=nav.feed/577., forward_speed_mm_s=self.speed,
            bend_increment_deg=(160.*np.linalg.norm(delta, axis=1)).tolist(),
            section_bend_increment_deg=(160.*np.linalg.norm(sections, axis=1)).tolist(),
            heading_error_deg=math.degrees(angle), coordinated_velocity_controller=True,
            velocity_solver=diagnostic, predicted_input_rates=command.tolist(),
            net_progress_window=progress_evidence, realized_feed_limit_mm_s=self.realized_feed_limit_mm_s,
            tendon_response=obs.get('tendon_response'))
        self.coordinated_progress_state['previous_command_mm_s'] = self.speed
        self.last_action = dict(action)
        return action


def configure_lab(lab):
    from two_segment_tdcr_opencr.coordinated_task_jacobian import CoordinatedTaskObserver
    observer = CoordinatedTaskObserver(lab.tendon)
    original = lab.automatic_action

    def observed_action():
        lab.nav.task_observation = observer.sample()
        return original()

    lab.automatic_action = observed_action
