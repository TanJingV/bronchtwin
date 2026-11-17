"""Coordinated pose feedback, small bend increments and forward velocity servo."""
from dataclasses import dataclass
import math
import numpy as np
from real_feed_speed import DEFAULT_NAVIGATION_FEED_SPEED_MM_S
from curvature_speed_plan import CurvatureSpeedPlan

CONTROL_PERIOD_S = .004
FEEDBACK_TIMESTEP_S = .0005
FEEDBACK_FEED_FORCE_LIMIT_N = 3000.


def feedback_control_steps(model):
    return max(1, round(CONTROL_PERIOD_S / float(model.opt.timestep)))


@dataclass
class FeedbackConfig:
    max_speed_mm_s: float = DEFAULT_NAVIGATION_FEED_SPEED_MM_S
    max_bend_rate_deg_s: float = 80.
    distal_bend_rate_deg_s: float = 125.
    max_bend_step_deg: float = .5
    bend_filter_s: float = .06
    distal_bend_filter_s: float = .025
    max_section_bend_norm: float = .95
    min_forward_speed_mm_s: float = 3.
    bend_limit_filter_s: float = .15
    progress_filter_s: float = .20
    progress_observation_s: float = .25
    speed_response_s: float = .12
    steering_lookahead_mm: float = 24.
    turn_slowdown_start_deg: float = 35.
    turn_slowdown_full_deg: float = 75.
    turn_min_speed_ratio: float = .75
    turn_preview_mm: float = 24.
    turn_speed_filter_s: float = .08
    later_speed_gain: float = 1.25
    acceleration_mm_s2: float = 500.
    deceleration_mm_s2: float = 2000.
    lateral_acceleration_mm_s2: float = 150.


def configure_feedback_physics(model, guard, passive, follower, tendon, regularizer=None):
    """Tuning profile; collision shapes, original targets and joint limits stay intact."""
    # Recover the original navigation cadence for the normal 0.2 ms desktop
    # model. Automatic feed retains numerical-failure rollback without the
    # geometric pause thresholds. Respect explicitly finer model timesteps.
    if float(model.opt.timestep) >= .0002:
        model.opt.timestep = FEEDBACK_TIMESTEP_S
    if regularizer is not None:
        regularizer.release_steps = max(1, math.ceil(.03/model.opt.timestep))
        # Keep active-section inertia continuous through contact/release.
        # Dropping from contact armature 1e-4 to 1e-10 under tendon load can
        # turn a small stored bend error into an explosive acceleration.
        regularizer.free_armature = np.maximum(regularizer.free_armature,
                                              regularizer.contact_armature)
        model.dof_armature[regularizer.dof_ids] = regularizer.free_armature
    model.actuator_forcerange[guard.actuator_id] = [-FEEDBACK_FEED_FORCE_LIMIT_N,FEEDBACK_FEED_FORCE_LIMIT_N]
    model.actuator_forcerange[tendon.actuator_ids,0] = -30.
    from two_segment_tdcr_opencr.navigation_contact_profile import (
        apply_navigation_contact_profile, SMOOTH_HIGH_LOAD_CANDIDATE)
    # Smooth activation, then firm normal support inside the collision shell.
    # High-load intervals are proactively subdivided by the feed controller;
    # MuJoCo's refsafe clamp remains enabled at the normal free-motion step.
    guard.contact_profile = apply_navigation_contact_profile(model, SMOOTH_HIGH_LOAD_CANDIDATE)
    guard.adaptive_contact_steps_enabled = True
    passive.set_scales(.05,.05)
    model.dof_armature[passive.dof_ids] = .0001
    follower.coupling_stiffness = .25
    follower.coupling_damping = .005
    follower.maximum_torque = .03
    guard.velocity_feedforward = True
    guard.velocity_servo_enabled = True
    guard.invalidate()


class ClosedLoopNavigator:
    def __init__(self, navigator, control_dt_s, feedback=None):
        self.navigator = navigator
        self.config = navigator.config
        self.feedback = feedback or FeedbackConfig()
        self.dt = float(control_dt_s)
        self.config.allow_feed_reversal = False
        self.config.proximal_limit = self.config.distal_limit = .65
        self.motor_map = np.array([[.94,-.026],[0.,.92]])
        self.reset()

    def reset(self, path=None, position=None, rotation=None):
        self.navigator.reset(path,position,rotation)
        self.path = self.navigator.path
        self.arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(self.path,axis=0),axis=1))] if len(self.path) else np.array([])
        self._prepare_turn_profile()
        self.curvature_plan = CurvatureSpeedPlan(self.path)
        self.motor = np.zeros((2,2))
        self.speed = 0.
        self.curve_speed = None
        self.last_control_time = None
        self.last_action = None
        self.last_position = None
        self.velocity = np.zeros(3)
        self.progress_speed = 0.
        self.progress_observed_s = 0.
        self.no_progress_s = 0.
        self.adaptive_speed = None
        self.section_bend_limit = min(.65,max(0.,self.feedback.max_section_bend_norm))
        self.control_progress_mm = None
        self.control_projection_position = None
        if position is not None and len(self.path) >= 2:
            initial_position = np.asarray(position,dtype=float)
            if initial_position.shape == (3,) and np.isfinite(initial_position).all():
                self.control_progress_mm = self.projection(initial_position)[0]
                self.control_projection_position = initial_position.copy()

    @staticmethod
    def _smooth_fraction(value, lower, upper):
        fraction = float(np.clip((value-lower)/max(upper-lower,1e-9),0.,1.))
        return fraction*fraction*(3.-2.*fraction)

    def _limit_sections(self, motor, maximum):
        sections = np.array([motor[0],motor[1]-self.motor_map@motor[0]])
        sections *= np.minimum(1.,maximum/np.maximum(np.linalg.norm(sections,axis=1),1e-9))[:,None]
        return np.array([sections[0],sections[1]+self.motor_map@sections[0]])

    def point(self, s):
        return np.array([np.interp(s,self.arc,self.path[:,i]) for i in range(3)])

    def _prepare_turn_profile(self):
        # Compare 8 mm chords on either side of each arc sample. Fixed physical
        # distances avoid treating dense waypoint noise as a sharp bend.
        self.turn_arc = np.array([0.])
        self.turn_angles = np.array([0.])
        if len(self.path) < 2 or self.arc[-1] <= 1e-9:
            return
        count = max(1,int(math.ceil(self.arc[-1]-1e-9)))
        self.turn_arc = np.linspace(0., self.arc[-1], count+1)
        points = self.point(self.turn_arc).T
        incoming = points-self.point(self.turn_arc-8.).T
        outgoing = self.point(self.turn_arc+8.).T-points
        norms = np.linalg.norm(incoming,axis=1)*np.linalg.norm(outgoing,axis=1)
        cosine = np.sum(incoming*outgoing,axis=1)/np.maximum(norms,1e-12)
        self.turn_angles = np.degrees(np.arccos(np.clip(cosine,-1.,1.)))
        self.turn_angles[norms < 1e-9] = 0.

    def turn_speed_limit(self, progress):
        cfg = self.feedback
        plan = self.curvature_plan.sample(progress,cfg.max_speed_mm_s,
            preview_mm=cfg.turn_preview_mm,min_ratio=cfg.turn_min_speed_ratio,
            lateral_accel_mm_s2=cfg.lateral_acceleration_mm_s2)
        return plan['speed_limit_mm_s'], self._near_turn_angle(progress)

    def _near_turn_angle(self, progress):
        cfg = self.feedback
        # Keep bend-amplitude/response anticipation at the historical 10 mm.
        # A longer braking horizon must not cause earlier steering or bending.
        samples = progress+np.linspace(-2., min(10.,max(0.,cfg.steering_lookahead_mm)), 9)
        angle = float(np.max(np.interp(samples,self.turn_arc,self.turn_angles)))
        return angle

    def steering_preview_distance(self, cruise_speed):
        # Historical steering reference: slow corners shorten the tracking
        # chord. The independent braking horizon never imposes a lower bound.
        ratio = np.clip(float(self.curve_speed or 0.)/max(cruise_speed,1e-9),0.,1.)
        return max(0.,self.feedback.steering_lookahead_mm)*math.sqrt(float(ratio))

    def _bend_delta(self, desired, distal_demand):
        """Fast distal response with explicit motor AND physical-section bounds."""
        cfg = self.feedback
        distal_demand = float(np.clip(distal_demand,0.,1.))
        base_rate = max(0.,cfg.max_bend_rate_deg_s)
        distal_rate = base_rate + distal_demand*(max(0.,cfg.distal_bend_rate_deg_s)-base_rate)
        distal_filter = cfg.bend_filter_s + distal_demand*(min(cfg.bend_filter_s,cfg.distal_bend_filter_s)-cfg.bend_filter_s)
        error = desired-self.motor
        section_error = np.array([error[0],error[1]-self.motor_map@error[0]])
        section_delta = section_error*self.dt/(np.maximum(0.,[cfg.bend_filter_s,distal_filter])[:,None]+self.dt)
        delta = np.array([section_delta[0],section_delta[1]+self.motor_map@section_delta[0]])
        limits = np.minimum(max(0.,cfg.max_bend_step_deg),np.array([base_rate,distal_rate])*self.dt)/160.
        lengths = np.maximum(np.linalg.norm(delta,axis=1),np.linalg.norm(section_delta,axis=1))
        scale = min(1.,float(np.min(limits/np.maximum(lengths,1e-12))))
        delta *= scale
        section_delta *= scale
        return delta,section_delta,distal_rate

    def projection(self, position):
        """Pure global nearest-path query for geometry/statistics, not control."""
        delta = np.diff(self.path,axis=0)
        length = np.linalg.norm(delta,axis=1)
        alpha = np.clip(np.sum((position-self.path[:-1])*delta,axis=1)/np.maximum(length**2,1e-12),0.,1.)
        error = np.linalg.norm(self.path[:-1]+alpha[:,None]*delta-position,axis=1)
        i = int(np.argmin(error))
        return float(self.arc[i]+alpha[i]*length[i]),float(error[i])

    def _projection_in_window(self, position, lower, upper):
        """Closest point on the clipped arc interval, including its boundaries."""
        first = max(0,int(np.searchsorted(self.arc,lower,side='right'))-1)
        last = min(len(self.path)-2,int(np.searchsorted(self.arc,upper,side='right'))-1)
        first = min(first,len(self.path)-2)
        starts = self.path[first:last+1]
        delta = self.path[first+1:last+2]-starts
        arc = self.arc[first:last+1]
        length = self.arc[first+1:last+2]-arc
        nonzero = length > 1e-12
        if not np.any(nonzero):
            return float(lower),float(np.linalg.norm(self.point(lower)-position))
        starts,delta,arc,length = starts[nonzero],delta[nonzero],arc[nonzero],length[nonzero]
        alpha_min = np.clip((lower-arc)/length,0.,1.)
        alpha_max = np.clip((upper-arc)/length,0.,1.)
        alpha = np.clip(np.sum((position-starts)*delta,axis=1)/length**2,alpha_min,alpha_max)
        errors = np.linalg.norm(starts+alpha[:,None]*delta-position,axis=1)
        best = int(np.argmin(errors))
        progress = float(np.clip(arc[best]+alpha[best]*length[best],lower,upper))
        return progress,float(np.linalg.norm(self.point(progress)-position))

    def _control_projection(self, position):
        """Prevent nearby downstream segments from capturing control progress.

        The arc search grows only with observed physical tip displacement.
        Real backward motion is allowed; a stationary tip cannot advance the
        reference on repeated control frames, even when another segment is nearer.
        """
        if self.control_progress_mm is None or self.control_projection_position is None:
            progress,cross = self.projection(position)
        else:
            movement = float(np.linalg.norm(position-self.control_projection_position))
            if movement == 0.:
                progress = self.control_progress_mm
                cross = float(np.linalg.norm(self.point(progress)-position))
            else:
                lower = max(0.,self.control_progress_mm-2.*movement)
                upper = min(float(self.arc[-1]),self.control_progress_mm+2.*movement)
                progress,cross = self._projection_in_window(position,lower,upper)
        self.control_progress_mm = progress
        self.control_projection_position = position.copy()
        return progress,cross

    def cruise_gain(self, progress):
        """Ramp after halfway, taper within 12 mm of the original endpoint."""
        if len(self.arc) < 2 or self.arc[-1] <= 0:
            return 1.
        phase = float(np.clip((progress/self.arc[-1]-.5)/.25, 0., 1.))
        phase = phase*phase*(3.-2.*phase)
        endpoint = float(np.clip((self.arc[-1]-progress-4.)/8., 0., 1.))
        endpoint = endpoint*endpoint*(3.-2.*endpoint)
        return 1.+(self.feedback.later_speed_gain-1.)*phase*endpoint

    def compute(self, position, rotation, target_index, point_threshold,
                centerline_tolerance, max_step, speed_scale=1., control_time_s=None,
                feed_reference=None, **kwargs):
        nav, cfg = self.navigator,self.feedback
        position = np.asarray(position,dtype=float)
        if control_time_s is not None and control_time_s == self.last_control_time and self.last_action is not None:
            # The UI can select the next waypoint in the same physical frame.
            # It must not integrate steering/feed twice before either is applied.
            action = dict(self.last_action)
            action.update(target_index=target_index,waypoint_reached=False,
                          distance_to_target_mm=float(np.linalg.norm(position-self.path[target_index])),
                          physical_waypoint_distance_mm=float(np.linalg.norm(position-self.path[target_index])),
                          gate_capture_reason=None)
            return action
        self.last_control_time = control_time_s
        prior = nav.previous_command.copy()
        s,cross = self._control_projection(position)
        gain = self.cruise_gain(s)
        cruise_speed = cfg.max_speed_mm_s*gain
        curve_plan = self.curvature_plan.sample(s,cruise_speed,
            preview_mm=cfg.turn_preview_mm,min_ratio=cfg.turn_min_speed_ratio,
            lateral_accel_mm_s2=cfg.lateral_acceleration_mm_s2)
        curve_limit = curve_plan['speed_limit_mm_s']
        turn_angle = self._near_turn_angle(s)
        acceleration, deceleration = cfg.acceleration_mm_s2, cfg.deceleration_mm_s2
        if feed_reference is not None:
            # The real joystick jogs at the axis SPEED setting even on a bend.
            # Match that reference, rather than slowing only the virtual guide.
            cruise_speed = curve_limit = float(feed_reference['speed_mm_s'])
            acceleration = float(feed_reference['acceleration_mm_s2'])
            deceleration = float(feed_reference['deceleration_mm_s2'])
            self.curve_speed = curve_limit
        elif self.curve_speed is None:
            self.curve_speed = curve_limit
        self.curve_speed += self.dt/(max(0.,cfg.turn_speed_filter_s)+self.dt)*(curve_limit-self.curve_speed)
        steering_distance = self.steering_preview_distance(cruise_speed)
        tangent = self.point(s+6.)-self.point(s-2.)
        tangent /= max(np.linalg.norm(tangent),1e-9)
        alignment = float(np.dot(np.asarray(rotation)[:,2],tangent))
        heading = math.degrees(math.acos(float(np.clip(alignment,-1.,1.))))
        if self.last_position is not None:
            measured_velocity = (position-self.last_position)/self.dt
            self.velocity += self.dt/(.025+self.dt)*(measured_velocity-self.velocity)
            # Use measured tip displacement, never slider displacement or a
            # nearest-segment index jump, to judge whether feeding makes progress.
            measured_progress = float(np.dot(measured_velocity,tangent))
            self.progress_speed += self.dt/(max(0.,cfg.progress_filter_s)+self.dt)*(measured_progress-self.progress_speed)
            self.progress_observed_s += self.dt
        self.last_position = position.copy()
        lateral_velocity = self.velocity-tangent*float(np.dot(tangent,self.velocity))
        maximum_bend = float(np.clip(cfg.max_section_bend_norm,0.,1.))
        base_bend = min(.65,maximum_bend)
        bend_demand = max(self._smooth_fraction(turn_angle,25.,80.),
                          self._smooth_fraction(heading,25.,75.),
                          self._smooth_fraction(cross,3.,10.))
        requested_bend = base_bend+(maximum_bend-base_bend)*bend_demand
        self.section_bend_limit += self.dt/(max(0.,cfg.bend_limit_filter_s)+self.dt)*(requested_bend-self.section_bend_limit)
        nav.config.proximal_limit = nav.config.distal_limit = self.section_bend_limit
        # Re-evaluate pose error every frame; bounded motor increments below
        # replace the former long holds followed by large steering changes.
        nav.macro_action_active = False
        action = nav.compute(position,rotation,target_index,point_threshold,
                             centerline_tolerance,max_step,speed_scale,
                             lateral_velocity_mm_s=lateral_velocity,**kwargs)
        if action is None:
            return None
        desired = np.array([action['steering_proximal'],action['steering_distal']])
        jacobian = np.asarray(kwargs.get('tip_jacobian', []), dtype=float)
        if jacobian.shape == (3, 4) and np.isfinite(jacobian).all():
            # Continuous preview is independent of the current sparse gate;
            # chasing a missed gate behind the tip cannot support constant feed.
            # Restore the previous speed-scaled preview. Planning a braking
            # interval far ahead must not pull the tip toward that future fork.
            preview = self.point(s + steering_distance)
            local_error = (np.asarray(rotation).T @ (preview-position))[:2]
            local_tangent = self.point(s+2.)-self.point(s-2.)
            local_tangent /= max(np.linalg.norm(local_tangent),1e-9)
            normal_velocity = self.velocity-local_tangent*np.dot(local_tangent,self.velocity)
            local_error -= .04*(np.asarray(rotation).T @ normal_velocity)[:2]
            jacobian = jacobian[:2]
            candidate = self.motor.ravel() + jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + 16.*np.eye(2), local_error)
            desired = candidate.reshape(2,2)
        desired = self._limit_sections(desired,self.section_bend_limit)
        # Extra distal speed is local to an upcoming large bend. Pose error on
        # an ordinary straight does not enable the fast response by itself.
        distal_demand = self._smooth_fraction(turn_angle,45.,80.)
        delta,section_delta,distal_rate = self._bend_delta(desired,distal_demand)
        self.motor += delta
        actual_sections = np.r_[self.motor[0],self.motor[1]-self.motor_map@self.motor[0]]
        nav.proximal = actual_sections[:2].copy()
        nav.distal = actual_sections[2:].copy()
        # Schedule a bounded cruise reduction ahead of large bends. The slide
        # PI servo still closes measured velocity at every physics step, including
        # during speed changes and wall contact; no contact-triggered retreat.
        target_speed = self.curve_speed
        minimum_speed = min(max(0.,cfg.min_forward_speed_mm_s),max(0.,cruise_speed))
        progress_limit = cruise_speed
        heading_limit = cruise_speed
        cross_limit = cruise_speed
        capture_limit = cruise_speed
        if feed_reference is None:
            major_stall = (self.progress_observed_s >= max(0.,cfg.progress_observation_s)
                           and self.progress_speed < .5
                           and (heading >= 75. or cross > max(10.,2.*centerline_tolerance)))
            self.no_progress_s = self.no_progress_s+self.dt if major_stall else 0.
            # Preserve the previous cruising/turning cadence. A lateral offset
            # alone is not a stalled insertion axis: taking 15% of cruise here
            # previously made ordinary navigation crawl at 3--6 mm/s.
            ordinary_floor = max(minimum_speed,cruise_speed*float(np.clip(cfg.turn_min_speed_ratio,0.,1.)))
            progress_shortfall = 0.
            if self.progress_observed_s >= max(0.,cfg.progress_observation_s):
                progress_limit = max(ordinary_floor,minimum_speed+1.5*max(0.,self.progress_speed))
                progress_shortfall = 1.-self._smooth_fraction(self.progress_speed,.2*cruise_speed,.6*cruise_speed)
            heading_limit = max(ordinary_floor,cruise_speed*(1.-.25*progress_shortfall*self._smooth_fraction(heading,45.,85.)))
            cross_limit = max(ordinary_floor,cruise_speed*(1.-.25*progress_shortfall*self._smooth_fraction(cross,
                max(3.,centerline_tolerance),max(10.,2.*centerline_tolerance))))
            if self.no_progress_s >= .6:
                # Sustained loss of physical progress with major misalignment
                # needs slower correction, while retaining forward velocity PI.
                progress_limit = max(minimum_speed,.45*cruise_speed)
            goal_distance = float(np.linalg.norm(position-self.path[-1]))
            if goal_distance < 8.:
                capture_limit = max(minimum_speed,2.5*max(0.,goal_distance-point_threshold))
            target_speed = max(minimum_speed,min(target_speed,progress_limit,heading_limit,cross_limit,capture_limit))
            if self.adaptive_speed is None:
                self.adaptive_speed = target_speed
            self.adaptive_speed += self.dt/(max(0.,cfg.speed_response_s)+self.dt)*(target_speed-self.adaptive_speed)
            target_speed = self.adaptive_speed
        else:
            # An explicit real-axis reference remains authoritative, including
            # zero. These autonomous limits never change hardware settings.
            self.adaptive_speed = None
            self.no_progress_s = 0.
        self.speed += float(np.clip(target_speed-self.speed,
                                   -deceleration*self.dt,acceleration*self.dt))
        nav.feed = nav.feed_target = self.speed*self.dt
        nav.previous_command = np.r_[actual_sections,nav.feed]
        nav.previous_command_delta = nav.previous_command-prior
        final = target_index == len(self.path)-1
        waypoint_distance = float(np.linalg.norm(position-self.path[target_index]))
        capture_reason = None
        if not final:
            # A touched gate must disappear even before the bounded control
            # projection catches up. That projection is a steering reference,
            # not a replacement for measured physical tip-to-gate distance.
            # Keep an ambiguous nearby return branch from capturing a gate far
            # downstream while the tip is still inside the local path corridor.
            ambiguous_return = (self.arc[target_index]-s > 2.*point_threshold
                                and cross <= point_threshold)
            touched = waypoint_distance <= point_threshold and not ambiguous_return
            passed = s >= self.arc[target_index] and cross <= point_threshold
            action['waypoint_reached'] = bool(touched or passed)
            capture_reason = 'physical_tip_contact' if touched else ('passed_in_corridor' if passed else None)
        if final:
            action['waypoint_reached'] = bool(waypoint_distance<=point_threshold
                                              and self.arc[-1]-s<=point_threshold)
            capture_reason = 'physical_endpoint' if action['waypoint_reached'] else None
        action.update(physical_waypoint_distance_mm=waypoint_distance,gate_capture_reason=capture_reason)
        action.update(steering_proximal=self.motor[0].tolist(),steering_distal=self.motor[1].tolist(),
            insertion_step_mm=nav.feed,insertion_delta=nav.feed/577.,
            forward_speed_mm_s=self.speed,closed_loop_forward_feed=True,constant_forward_feed=False,
            cruise_speed_mm_s=cruise_speed,curve_speed_limit_mm_s=curve_limit,
            later_speed_gain=gain if feed_reference is None else 1.,
            feed_speed_source='real_axis_6' if feed_reference is not None else 'navigation_setting',
            turn_preview_angle_deg=turn_angle,turn_slowdown=curve_limit<cruise_speed-.5,
            steering_preview_distance_mm=steering_distance,
            curvature_speed_phase=curve_plan['phase'],
            curvature_interval=curve_plan['interval'],
            path_curvature_mm_inv=curve_plan['local_curvature_mm_inv'],
            distal_bend_response=distal_demand,
            distal_bend_rate_limit_deg_s=distal_rate,
            motion_mode='closed_loop_forward',retracting=False,recovery_mode=False,
            unstick_retry_exhausted=False,path_progress_mm=s,cross_track_error_mm=cross,
            heading_error_deg=heading,
            measured_path_speed_mm_s=self.progress_speed,
            progress_speed_limit_mm_s=progress_limit,
            heading_speed_limit_mm_s=heading_limit,cross_track_speed_limit_mm_s=cross_limit,
            endpoint_speed_limit_mm_s=capture_limit,section_bend_limit=self.section_bend_limit,
            bend_increment_deg=(160.*np.linalg.norm(delta,axis=1)).tolist(),
            section_bend_increment_deg=(160.*np.linalg.norm(section_delta,axis=1)).tolist(),
            bend_rate_limit_deg_s=cfg.max_bend_rate_deg_s)
        self.last_action = dict(action)
        return action
