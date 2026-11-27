"""Original V1 joint bend/feed policy with directional contact and endpoint braking.

The V1 path, tip pose and body-shape objectives are preserved. Fusion speed
metadata limits insertion without imposing a fixed velocity. Model materials,
physical limits and integration cadence are owned by the unchanged runtime.
Deep-branch arrival remains subject to physical validation.
"""
import math
from dataclasses import dataclass
import numpy as np
from scipy.optimize import lsq_linear
from closed_loop_navigation import ClosedLoopNavigator
from task_space_navigation import TaskSpaceFeedbackConfig, TaskSpaceNavigator
from window_progress_navigation import NetProgressWindow

# Frozen original V1 policy; dynamics and model parameters are not modified here.
V1_SOURCE_SHA256 = '34fee7bfc5ef4dc232e6e959356a4a0d765a48dae13d4b48ea8af42e913e312c'
NAVIGATION_STRATEGY = 'v1_adapted'


@dataclass
class CoordinatedVelocityFeedbackConfig(TaskSpaceFeedbackConfig):
    turn_min_speed_ratio: float = .35
    lateral_acceleration_mm_s2: float = 30.
    terminal_capture_mm: float = 8.
    contact_speed_mm_s: float = 8.
    contact_bend_start_deg: float = 45.
    contact_bend_full_deg: float = 60.
    # Kept experimental: the four-route comparison made final capture slower.
    progress_supervision_enabled: bool = False


def contact_feed_limit(observation, contact, cruise, config, motor, motor_map,
                       *, heading_deg=0., curve_phase='straight'):
    """A wall touch alone does not brake tangential insertion.

    Use measured section bends and loaded wall-normal alignment. The old load
    limit gradually engages for large bends or frontal obstruction. These are
    control thresholds, not calibrated tissue force limits.
    """
    force = max(0., float(contact.get('normal_force_n', 0.)))
    loaded = force > 0. or int(contact.get('contact_count', 0)) > 0
    bends = observation.get('section_bend_deg')
    if bends is None:
        # Older/custom observation adapters can still use commanded section
        # bends; distal motor travel alone includes proximal compensation.
        bends = 160.*np.linalg.norm([motor[0], motor[1]-motor_map@motor[0]], axis=1)
    bend = float(np.max(np.abs(bends)))
    wall = (observation.get('tendon_response') or {}).get('wall_response') or {}
    alignment = float(wall.get('max_axial_normal_alignment', 0.))
    bend_weight = np.clip((bend-config.contact_bend_start_deg)/max(
        1., config.contact_bend_full_deg-config.contact_bend_start_deg), 0., 1.)
    frontal_weight = np.clip((alignment-.5)/.35, 0., 1.)
    heading_weight = np.clip((abs(heading_deg)-15.)/15., 0., 1.)
    approaching_turn = curve_phase != 'straight'
    weight = float(max(bend_weight, frontal_weight, heading_weight,
                       float(approaching_turn))) if loaded else 0.
    guarded = min(cruise*float(np.clip(1.-force/9., 0., 1.)),
                  max(0., config.contact_speed_mm_s))
    cap = cruise+weight*(guarded-cruise)
    mode = ('clear' if not loaded else 'sliding' if weight == 0. else
            'turning_contact' if approaching_turn or heading_weight >= max(bend_weight, frontal_weight)
            else 'frontal_contact' if frontal_weight >= bend_weight else 'bent_contact')
    return cap, dict(mode=mode, braking_weight=weight, section_bend_deg=list(map(float, bends)),
                     max_axial_normal_alignment=alignment)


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
        adaptive_feed = feed_reference is not None and feed_reference.get('source') == 'simulation_adaptive'
        external_feed = feed_reference is not None and not adaptive_feed
        # Only association/gate/curvature/rate metadata from the old tracker.
        action = ClosedLoopNavigator.compute(self, position, rotation, target_index,
            point_threshold, centerline_tolerance, max_step, speed_scale,
            control_time_s, None if adaptive_feed else feed_reference, **kwargs)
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
        if external_feed:
            nominal = float(feed_reference['speed_mm_s'])
        elif adaptive_feed:
            nominal = min(nominal, max(0., float(feed_reference['speed_mm_s'])))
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
        feed_cap = nominal
        minimum = min(cfg.min_forward_speed_mm_s, nominal)
        feed_limits = {}
        contact_motion = None
        if adaptive_feed:
            contact = feed_reference.get('contact') or {}
            cruise = max(0., float(feed_reference['speed_mm_s']))
            contact_cap, contact_motion = contact_feed_limit(
                obs, contact, cruise, cfg, before, self.motor_map,
                heading_deg=math.degrees(angle), curve_phase=action.get('curvature_speed_phase', 'straight'))
            distance = float(np.linalg.norm(self.path[-1]-p))
            # Leave forward authority inside the 2 mm capture circle; the
            # existing settler owns actual stopping and completion evidence.
            braking_offset = min(1., point_threshold*.5)
            feed_limits = dict(curve=nominal,
                contact=contact_cap,
                endpoint=min(cruise, 2.*max(0., distance-braking_offset)))
            feed_cap = min(feed_limits.values())
            minimum = 0. if contact_motion['braking_weight'] > 0. else min(minimum, feed_cap)
        elif external_feed:
            minimum = nominal
        command, diagnostic = bounded_velocity_solve(np.vstack(matrices), np.concatenate(targets),
            rates, feed_cap, minimum)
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
        if external_feed:
            desired_feed = nominal
        acceleration = feed_reference['acceleration_mm_s2'] if external_feed else cfg.acceleration_mm_s2
        deceleration = feed_reference['deceleration_mm_s2'] if external_feed else cfg.deceleration_mm_s2
        self.speed = float(np.clip(desired_feed,
            speed_before-deceleration*self.dt, speed_before+acceleration*self.dt))
        self.speed = max(0., self.speed)
        if adaptive_feed:
            # The measured-load and endpoint bounds apply to the dispatched
            # command too; acceleration limiting must not undo an overload stop.
            self.speed = min(self.speed, feed_cap)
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
        if adaptive_feed:
            action.update(feed_speed_source='simulation_v1',
                navigation_strategy=NAVIGATION_STRATEGY,
                navigation_strategy_source_sha256=V1_SOURCE_SHA256,
                feed_speed_limits_mm_s=feed_limits,
                contact_motion=contact_motion,
                feed_limiting_reason=min(feed_limits, key=feed_limits.get),
                terminal_position_control=terminal,
                applied_input_rates=np.r_[delta.ravel()/self.dt, self.speed].tolist(),
                curve_speed_limit_mm_s=feed_limits['curve'],
                endpoint_speed_limit_mm_s=feed_limits['endpoint'])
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
