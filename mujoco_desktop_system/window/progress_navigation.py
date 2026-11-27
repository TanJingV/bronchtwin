"""Coordinate insertion, two-section steering, and bounded stall recovery.

This policy changes actuator references only. The original anatomical targets,
physical model, force bounds, and 2 ms simulation clock remain authoritative.
"""
from collections import deque
import math
import numpy as np
from scipy.optimize import lsq_linear
from closed_loop_navigation import ClosedLoopNavigator
from coordinated_velocity_navigation import (
    CoordinatedVelocityNavigator as LegacyVelocityNavigator,
    CoordinatedVelocityFeedbackConfig,
)
from tendon_reentry import reentry_delta
from window_progress_navigation import NetProgressWindow

NAVIGATION_STRATEGY = 'curvature_and_progress_feed'
V1_SOURCE_SHA256 = '34fee7bfc5ef4dc232e6e959356a4a0d765a48dae13d4b48ea8af42e913e312c'
BASE_POLICY_SHA256 = '7cec4f9d0d51463e0bea6d4194bcc9c53b9d749e41468066d9cdff7d2c314d6f'

def bounded_velocity_solve(matrix, target, motor_rate_limits, feed_maximum,
                           feed_minimum=.0, damping=1., motor_penalty=None):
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
    penalty = np.r_[np.ones(4) if motor_penalty is None else motor_penalty, 1.]
    a = np.vstack([matrix*scales, damping*np.diag(penalty)])
    b = np.r_[target, np.zeros(4), damping]  # weak preference for nominal feed
    low = np.r_[-np.ones(4), feed_minimum/max(feed_maximum, 1e-9)]
    high = np.ones(5)
    # scipy requires strict bounds; zero feed is a separate fixed-input solve.
    if feed_maximum <= feed_minimum+1e-10:
        reduced = matrix[:, :4]*scales[:4]
        fixed_target = target-matrix[:, 4]*feed_minimum
        fit = lsq_linear(np.vstack([reduced, damping*np.diag(penalty[:4])]),
            np.r_[fixed_target, np.zeros(4)], bounds=(-1., 1.), method='bvls', tol=1e-7)
        command = np.r_[fit.x*scales[:4], feed_minimum]
    else:
        fit = lsq_linear(a, b, bounds=(low, high), method='bvls', tol=1e-7)
        command = fit.x*scales
    return command, dict(cost=float(np.linalg.norm(matrix@command-target)),
                         solver_success=bool(fit.success), iterations=int(fit.nit))


class _VelocityNavigator(LegacyVelocityNavigator):
    def __init__(self, navigator, control_dt_s, feedback=None):
        cfg = feedback or CoordinatedVelocityFeedbackConfig()
        super().__init__(navigator, control_dt_s, cfg)

    def reset(self, path=None, position=None, rotation=None):
        super().reset(path, position, rotation)
        self.coordinated_progress_state = dict(samples=[], command_distance_mm=0., previous_command_mm_s=0.)
        self.realized_feed_limit_mm_s = None
        self.accepted_gate_arc_mm = 0.
        self.previous_gate_index = None

    def compute(self, position, rotation, target_index, point_threshold,
                centerline_tolerance, max_step, speed_scale=1., control_time_s=None,
                feed_reference=None, **kwargs):
        if self.previous_gate_index is not None and target_index > self.previous_gate_index:
            self.accepted_gate_arc_mm = max(self.accepted_gate_arc_mm, float(self.arc[self.previous_gate_index]))
        self.previous_gate_index = target_index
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
        s = max(action['path_progress_mm'], self.accepted_gate_arc_mm)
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
        cfg = self.feedback
        feed_cap = nominal
        minimum = min(cfg.min_forward_speed_mm_s, nominal)
        feed_limits = {}
        if adaptive_feed:
            contact = feed_reference.get('contact') or {}
            force = max(0., float(contact.get('normal_force_n', 0.)))
            loaded = force > 0. or int(contact.get('contact_count', 0)) > 0
            cruise = max(0., float(feed_reference['speed_mm_s']))
            distance = float(np.linalg.norm(self.path[-1]-p))
            # Leave forward authority inside the 2 mm capture circle; the
            # existing settler owns actual stopping and completion evidence.
            braking_offset = min(1., point_threshold*.5)
            feed_limits = dict(curve=nominal,
                contact=cruise,  # Tangential contact alone does not reduce insertion.
                endpoint=min(cruise, 2.*max(0., distance-braking_offset)))
            feed_cap = max(min(cfg.min_forward_speed_mm_s, cruise), min(feed_limits.values()))
            minimum = min(cfg.min_forward_speed_mm_s, feed_cap)
        elif external_feed:
            minimum = nominal
        terminal = remaining < self.feedback.terminal_capture_mm
        target = self.path[-1] if terminal else self.point(min(float(self.arc[-1]), s+getattr(self, 'preview_mm', 6.)))
        correction = rotation.T@(target-p)
        correction *= min(1., 8./max(np.linalg.norm(correction), 1e-9))
        # Match the shared forward-motion task to the feasible insertion bound.
        # Bending still corrects orientation/cross-track error, rather than
        # supplying the impossible gap between cruise and a stopped slide.
        task_cruise = feed_cap if adaptive_feed else nominal
        desired_speed = task_cruise*max(.05, math.cos(angle))
        if terminal:
            desired_speed = min(desired_speed, 2.*max(0., np.linalg.norm(self.path[-1]-p)-point_threshold))
        velocity = desired_speed*axis + 3.*correction
        terminal_blend = float(np.clip((12.-np.linalg.norm(self.path[-1]-p))/6., 0., 1.))
        velocity -= terminal_blend*np.asarray(obs['relative_tip_velocity_local_mm_s'])
        matrices = [np.column_stack([obs['tip_position_jacobian_local'],
                                     obs['tip_feed_position_jacobian_local']])]
        targets = [velocity]
        approach = float(np.clip((np.linalg.norm(self.path[-1]-p)-10.)/30., 0., 1.))
        heading_weight = .5+approach*(getattr(self, "heading_weight", 8.)-.5)
        matrices.append(heading_weight*np.column_stack([obs['tip_angular_jacobian_local'][:2],
                                           obs['tip_feed_angular_jacobian_local'][:2]]))
        targets.append(heading_weight*3.*error_axis[:2])
        count = len(obs['shape_offsets_mm'])
        shape_weight = math.sqrt((.05+approach*(getattr(self, "body_weight", .4)-.05))/max(1, count))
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
        command, diagnostic = bounded_velocity_solve(np.vstack(matrices), np.concatenate(targets),
            rates, feed_cap, minimum, motor_penalty=getattr(self,"motor_penalty",None))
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
            action.update(feed_speed_source='simulation_v1', continuous_positive_feed=True,
                navigation_strategy=NAVIGATION_STRATEGY,
                task_forward_reference_mm_s=desired_speed, accepted_gate_arc_mm=self.accepted_gate_arc_mm, guidance_arc_mm=s,
                base_policy_sha256=BASE_POLICY_SHA256,
                navigation_strategy_source_sha256=V1_SOURCE_SHA256,
                feed_speed_limits_mm_s=feed_limits,
                feed_limiting_reason=min(feed_limits, key=feed_limits.get),
                terminal_position_control=terminal,
                applied_input_rates=np.r_[delta.ravel()/self.dt, self.speed].tolist(),
                curve_speed_limit_mm_s=feed_limits['curve'],
                endpoint_speed_limit_mm_s=feed_limits['endpoint'])
        self.coordinated_progress_state['previous_command_mm_s'] = self.speed
        self.last_action = dict(action)
        return action


class _TendonNavigator(_VelocityNavigator):
    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self._saturated_for_s = np.zeros(2)
        self._recovery_pair = [None, None]

    def compute(self, *args, **kwargs):
        before = self.motor.copy()
        prior = self.navigator.previous_command.copy()
        previous_time = self.last_control_time
        action = super().compute(*args, **kwargs)
        if action is None or self.last_control_time == previous_time or not action.get('continuous_positive_feed'):
            return action
        law = (self.task_observation or {}).get('tendon_response') or {}
        if 'force_active' not in law:
            return action
        active = np.asarray(law['force_active']).reshape(2,3).sum(axis=1)
        delta = self.motor-before
        recovery = []

        def admissible(change):
            proposal = before+np.asarray(change).reshape(2,2)
            return np.allclose(proposal, self._limit_sections(proposal, self.section_bend_limit), atol=1e-9, rtol=0.)

        for section in range(2):
            self._saturated_for_s[section] = self._saturated_for_s[section]+self.dt if active[section] == 0 else 0.
            if active[section] >= 2:
                self._recovery_pair[section] = None
            if self._saturated_for_s[section] < .04 and self._recovery_pair[section] is None:
                continue
            result = reentry_delta(law, section, self._recovery_pair[section], admissible, margin_n=.8)
            if result is None:
                self._recovery_pair[section] = None
                continue
            change, pair = result
            self._recovery_pair[section] = pair
            delta[section] = change[section]
            recovery.append(dict(section=section, pair=pair, raw_force_n=np.asarray(law['raw_force_n'])[3*section:3*section+3].tolist()))
        if not recovery:
            return action
        proposal = self._limit_sections(before+delta, self.section_bend_limit)
        delta = proposal-before
        relative = np.array([delta[0], delta[1]-self.motor_map@delta[0]])
        cfg = self.feedback
        bounds = np.minimum(cfg.max_bend_step_deg,
            np.array([cfg.max_bend_rate_deg_s,cfg.distal_bend_rate_deg_s])*self.dt)/160.
        norms = np.maximum(np.linalg.norm(delta,axis=1),np.linalg.norm(relative,axis=1))
        scale = min(1.,float(np.min(bounds/np.maximum(norms,1e-12))))
        delta *= scale; relative *= scale
        self.motor = before+delta
        self.speed = min(self.speed,2.)
        actual = np.r_[self.motor[0],self.motor[1]-self.motor_map@self.motor[0]]
        nav = self.navigator
        nav.proximal,nav.distal=actual[:2].copy(),actual[2:].copy()
        nav.feed=nav.feed_target=self.speed*self.dt
        nav.previous_command=np.r_[actual,nav.feed]
        nav.previous_command_delta=nav.previous_command-prior
        action.update(steering_proximal=self.motor[0].tolist(),steering_distal=self.motor[1].tolist(),
            forward_speed_mm_s=self.speed,insertion_step_mm=nav.feed,insertion_delta=nav.feed/577.,
            bend_increment_deg=(160.*np.linalg.norm(delta,axis=1)).tolist(),
            section_bend_increment_deg=(160.*np.linalg.norm(relative,axis=1)).tolist(),
            applied_input_rates=np.r_[delta.ravel()/self.dt,self.speed].tolist(),
            tendon_recovery=recovery,navigation_strategy='continuous_feed_with_tendon_reentry')
        self.last_action=dict(action)
        return action


class ProgressNavigator(_TendonNavigator):
    progress_navigation = True
    def reset(self,*args,**kwargs):
        super().reset(*args,**kwargs)
        self.history=deque()
        self.checkpoints=[]
        self.best_progress=-np.inf
        self.best_base_progress=-np.inf
        self.last_progress_time=0.
        self.last_base_progress_time=0.
        self.recovery_started=None
        self.recovery_cooldown=0.
        self.recovery_episodes=0
        self.strategy_variant=0
        self.outlet_notice=None
        self.forced_recovery=None
        self._set_variant(0)

    def _set_variant(self,variant):
        # The motor and section rate bounds stay unchanged. These are task
        # priorities inside the same constrained solve, not model parameters.
        profiles=[(6.,8.,.4,[1.,1.,1.,1.],40.),
                  (6.,1.5,.15,[.5,.5,1.5,1.5],8.),
                  (12.,10.,.4,[1.,1.,1.,1.],8.),
                  (4.,4.,.15,[1.5,1.5,.5,.5],6.)]
        self.strategy_variant=variant%len(profiles)
        self.preview_mm,self.heading_weight,self.body_weight,self.motor_penalty,self.retry_speed=profiles[self.strategy_variant]

    def request_recovery(self,reason):
        self.forced_recovery=reason

    def _begin_recovery(self,now,slide,motor):
        self.recovery_started=now
        self.recovery_anchor=slide
        self.recovery_episodes+=1
        self.recovery_reason=self.forced_recovery or ('outlet_approach' if self.outlet_notice else 'ineffective_insertion')
        self.forced_recovery=None
        earlier=[c for c in self.checkpoints if c[1]<slide-.5]
        chosen=min(earlier,key=lambda c:abs(c[1]-(slide-2.6))) if earlier else None
        self.recovery_motor=motor.copy() if chosen is None else chosen[2].copy()
        self._set_variant(self.strategy_variant+1)
        self.history.clear()

    def _physical_command(self,action,before,desired,speed):
        desired=self._limit_sections(desired,self.section_bend_limit)
        delta=desired-before
        relative=np.array([delta[0],delta[1]-self.motor_map@delta[0]])
        norm=np.maximum(np.linalg.norm(delta,axis=1),np.linalg.norm(relative,axis=1))
        limit=np.minimum(self.feedback.max_bend_step_deg,
            self.dt*np.array([self.feedback.max_bend_rate_deg_s,self.feedback.distal_bend_rate_deg_s]))/160.
        delta*=min(1.,float(np.min(limit/np.maximum(norm,1e-12))))
        self.motor=before+delta
        self.speed=speed
        nav=self.navigator
        nav.proximal=self.motor[0].copy()
        nav.distal=self.motor[1]-self.motor_map@self.motor[0]
        nav.feed=nav.feed_target=speed*self.dt
        previous=nav.previous_command.copy()
        nav.previous_command=np.r_[nav.proximal,nav.distal,nav.feed]
        nav.previous_command_delta=nav.previous_command-previous
        action.update(steering_proximal=self.motor[0].tolist(),steering_distal=self.motor[1].tolist(),
            forward_speed_mm_s=speed,insertion_step_mm=nav.feed,insertion_delta=nav.feed/577.)

    def compute(self,position,rotation,target_index,point_threshold,centerline_tolerance,
                max_step,speed_scale=1.,control_time_s=None,feed_reference=None,**kwargs):
        now=float(control_time_s)
        if now==self.last_control_time:
            return super().compute(position,rotation,target_index,point_threshold,centerline_tolerance,
                max_step,speed_scale,control_time_s=now,feed_reference=feed_reference,**kwargs)
        before=self.motor.copy()
        slide=float(kwargs['insertion_position_mm'])
        rewind=None
        if self.recovery_started is not None and now-self.recovery_started>=2.65:
            self.recovery_started=None
            self.recovery_cooldown=now+2.
            self.last_progress_time=now
            self.history.clear()
            prior_progress=float(self.last_action.get('path_progress_mm',0.))
            progress,_=self._projection_in_window(np.asarray(position),max(0.,prior_progress-12.),
                                                   min(self.arc[-1],prior_progress+4.))
            self.control_progress_mm=progress
            self.control_projection_position=np.asarray(position).copy()
            self.accepted_gate_arc_mm=min(self.accepted_gate_arc_mm,progress)
            self.previous_gate_index=None
            rewind=int(np.clip(np.searchsorted(self.arc,progress+3.),1,len(self.path)-1))
            target_index=rewind
        reference=dict(feed_reference)
        reference['speed_mm_s']=min(reference['speed_mm_s'],self.retry_speed)
        if self.recovery_started is not None:
            reference['speed_mm_s']=0.
        action=super().compute(position,rotation,target_index,point_threshold,centerline_tolerance,
            max_step,speed_scale,control_time_s=now,feed_reference=reference,**kwargs)
        if action is None:
            return action
        progress=float(action['path_progress_mm'])
        observation=self.task_observation or {}
        keys=list(observation.get('shape_site_keys',[]))
        base_progress=progress
        if 'active_base' in keys:
            base=np.asarray(position)+np.asarray(rotation)@np.asarray(observation['shape_positions_local_mm'][keys.index('active_base')])
            lower=max(0.,progress-90.)
            upper=max(lower+1e-6,min(self.arc[-1],progress-20.))
            base_progress,_=self._projection_in_window(base,lower,upper)
        if base_progress>self.best_base_progress+.25:
            self.best_base_progress=base_progress
            self.last_base_progress_time=now
        if progress>self.best_progress+.5:
            self.best_progress=progress
            self.last_progress_time=now
            if self.recovery_started is None:
                self.checkpoints.append((progress,slide,before.copy()))
        if self.recovery_started is None:
            self.history.append((now,slide,progress,base_progress))
            while self.history and now-self.history[0][0]>4.:
                self.history.popleft()
            previous=self.history[0]
            backward=(now-previous[0]>=3.8 and slide-previous[1]>1.
                      and progress<previous[2]-1.5 and base_progress<previous[3]+.1)
            stagnant=now-max(self.last_progress_time,self.last_base_progress_time)>15.
            if now>=self.recovery_cooldown and (self.forced_recovery or self.outlet_notice or backward or stagnant):
                self._begin_recovery(now,slide,before)
        phase='track'
        if self.recovery_started is not None:
            elapsed=now-self.recovery_started
            if elapsed<.15:
                phase,speed,desired='hold',0.,before
            elif elapsed<1.05 and slide>self.recovery_anchor-2.6:
                phase,speed,desired='retract',-4.,self.recovery_motor
            else:
                phase,speed,desired='align',0.,self.motor.copy()
            self._physical_command(action,before,desired,speed)
            action.update(waypoint_reached=False,curvature_speed_phase='recovery')
        elif target_index<len(self.path)-1:
            if progress>=self.arc[target_index] and action['cross_track_error_mm']<=centerline_tolerance:
                action.update(waypoint_reached=True,gate_capture_reason='passed_selected_corridor')
            elif target_index>0 and self.arc[-1]-self.arc[target_index]<=8.:
                direction=self.path[target_index]-self.path[target_index-1]
                direction/=max(np.linalg.norm(direction),1e-12)
                offset=np.asarray(position)-self.path[target_index]
                axial=float(offset@direction)
                if axial>=0. and np.linalg.norm(offset-axial*direction)<=point_threshold and np.linalg.norm(offset)<=2.*point_threshold:
                    action.update(waypoint_reached=True,gate_capture_reason='physical_terminal_gate_plane')
        if rewind is not None:
            action['rewind_waypoint_index']=rewind
            action['waypoint_reached']=False
        action.update(endpoint_model_mm=self.path[-1].tolist(),recovery_phase=phase,
            recovery_episode=self.recovery_episodes,strategy_variant=self.strategy_variant,
            active_base_progress_mm=base_progress,
            continuous_positive_feed=False,progress_navigation=True,navigation_strategy='tip_and_base_progress_recovery_180s')
        self.last_action=dict(action)
        return action
