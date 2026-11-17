"""Experimental pose-and-shape navigation; not the desktop default until validated.

The existing tracker supplies physical arc association, waypoint semantics and
actuator rate limits. Steering is replaced by a coupled tip-pose task, with a
lower-priority body-shape task. Feed is scheduled from pose alignment and actual
tip progress instead of a fixed lateral-error multiplier alone.
"""
from dataclasses import dataclass
import math
import numpy as np

from closed_loop_navigation import ClosedLoopNavigator, FeedbackConfig
from task_space_steering import solve_task_space_steering, TaskSpaceSteeringConfig


@dataclass
class TaskSpaceFeedbackConfig(FeedbackConfig):
    max_speed_mm_s: float = 18.
    later_speed_gain: float = 1.
    min_forward_speed_mm_s: float = .6
    tracking_preview_mm: float = 6.
    tangent_preview_mm: float = 3.
    terminal_capture_mm: float = 12.


class TaskSpaceNavigator(ClosedLoopNavigator):
    def __init__(self, navigator, control_dt_s, feedback=None):
        super().__init__(navigator,control_dt_s,feedback or TaskSpaceFeedbackConfig())

    def reset(self, path=None, position=None, rotation=None):
        super().reset(path,position,rotation)
        self.task_observation = None
        self.task_speed = 0.
        self.task_speed_filtered = None
        self.task_stall_s = 0.
        self.task_solver_config = TaskSpaceSteeringConfig()

    def extended_point(self, s):
        """Extend the entry tangent for shaft sites behind the tip's start."""
        if len(self.path) < 2:
            return self.path[0].copy() if len(self.path) else np.zeros(3)
        if s < 0.:
            nonzero = np.flatnonzero(np.linalg.norm(np.diff(self.path,axis=0),axis=1)>1e-9)
            if len(nonzero):
                i = nonzero[0]
                tangent = self.path[i+1]-self.path[i]
                return self.path[0]+s*tangent/np.linalg.norm(tangent)
        return self.point(s)

    def path_tangent(self, s, span=4.):
        # A lookahead may extend beyond the terminal point. Clamp its centre,
        # otherwise both interpolated samples collapse to the endpoint and
        # the orientation task receives a zero direction during final capture.
        if len(self.arc):
            s = min(float(s), float(self.arc[-1]))
        direction = self.extended_point(s+span)-self.extended_point(s-span)
        return direction/max(np.linalg.norm(direction),1e-12)

    def solve_steering(self, *args, **kwargs):
        return solve_task_space_steering(*args, **kwargs)

    def tracking_preview_distance(self, action):
        return self.feedback.tracking_preview_mm

    def position_task_projector(self, desired_axis, terminal):
        return np.eye(3) if terminal else np.eye(3)-np.outer(desired_axis,desired_axis)

    def compute(self, position, rotation, target_index, point_threshold,
                centerline_tolerance, max_step, speed_scale=1., control_time_s=None,
                feed_reference=None, **kwargs):
        cached = control_time_s is not None and control_time_s == self.last_control_time
        motor_before = self.motor.copy()
        previous_command = self.navigator.previous_command.copy()
        action = super().compute(position,rotation,target_index,point_threshold,
            centerline_tolerance,max_step,speed_scale,control_time_s,feed_reference,**kwargs)
        if action is None or cached or self.task_observation is None:
            return action
        cfg,nav = self.feedback,self.navigator
        observation = self.task_observation
        position,rotation = np.asarray(position),np.asarray(rotation)
        s = float(action['path_progress_mm'])
        remaining = float(self.arc[-1]-s)
        goal_distance = float(np.linalg.norm(self.path[-1]-position))
        terminal = remaining < cfg.terminal_capture_mm
        preview = min(float(self.arc[-1]),s+self.tracking_preview_distance(action))
        target = self.path[-1] if terminal else self.point(preview)
        tangent = self.path_tangent(s+cfg.tangent_preview_mm)
        desired_axis = rotation.T@tangent
        position_error = rotation.T@(target-position)
        projector = self.position_task_projector(desired_axis,terminal)

        shape_errors,shape_projectors = [],[]
        for offset,observed in zip(observation['shape_offsets_mm'],observation['shape_positions_local_mm']):
            station = s-float(offset)
            reference = rotation.T@(self.extended_point(station)-position)
            local_tangent = rotation.T@self.path_tangent(station)
            shape_errors.append(reference-observed)
            shape_projectors.append(np.eye(3)-np.outer(local_tangent,local_tangent))
        solved = self.solve_steering(motor_before,observation,position_error,desired_axis,
            np.asarray(shape_errors).reshape(-1,3),position_projector=projector,
            shape_projectors_local=np.asarray(shape_projectors).reshape(-1,3,3),
            config=self.task_solver_config)
        self.motor = motor_before
        desired = self._limit_sections(solved['proposal_motor'],self.section_bend_limit)
        heading = solved['diagnostics']['heading_error_deg']
        demand = max(action['distal_bend_response'],self._smooth_fraction(heading,25.,65.))
        delta,section_delta,distal_rate = self._bend_delta(desired,demand)
        self.motor += delta
        actual_sections = np.r_[self.motor[0],self.motor[1]-self.motor_map@self.motor[0]]
        nav.proximal,nav.distal = actual_sections[:2].copy(),actual_sections[2:].copy()

        if feed_reference is None:
            nominal = min(action['cruise_speed_mm_s'],action['curve_speed_limit_mm_s'])
            alignment = float(np.clip((math.cos(math.radians(heading))-.10)/.90,0.,1.))
            cross = float(action['cross_track_error_mm'])
            capture = 1./(1.+(cross/6.)**2)
            minimum = min(max(0.,cfg.min_forward_speed_mm_s),max(0.,nominal))
            desired_speed = max(minimum,nominal*alignment*capture)
            no_progress = self.progress_observed_s>.4 and self.progress_speed<.5
            self.task_stall_s = self.task_stall_s+self.dt if no_progress else 0.
            if self.task_stall_s>.5:
                desired_speed = min(desired_speed,max(minimum,.15*nominal))
            if terminal:
                desired_speed = min(desired_speed,max(minimum,1.5*max(0.,goal_distance-point_threshold)))
            if self.task_speed_filtered is None:
                self.task_speed_filtered = desired_speed
            self.task_speed_filtered += self.dt/(.10+self.dt)*(desired_speed-self.task_speed_filtered)
            self.task_speed += float(np.clip(self.task_speed_filtered-self.task_speed,
                -cfg.deceleration_mm_s2*self.dt,cfg.acceleration_mm_s2*self.dt))
            self.speed = self.task_speed
        else:
            self.task_speed = self.speed
            self.task_speed_filtered = None
        nav.feed = nav.feed_target = self.speed*self.dt
        nav.previous_command = np.r_[actual_sections,nav.feed]
        nav.previous_command_delta = nav.previous_command-previous_command
        action.update(steering_proximal=self.motor[0].tolist(),steering_distal=self.motor[1].tolist(),
            insertion_step_mm=nav.feed,insertion_delta=nav.feed/577.,forward_speed_mm_s=self.speed,
            bend_increment_deg=(160.*np.linalg.norm(delta,axis=1)).tolist(),
            section_bend_increment_deg=(160.*np.linalg.norm(section_delta,axis=1)).tolist(),
            distal_bend_rate_limit_deg_s=distal_rate,distal_bend_response=demand,
            steering_preview_distance_mm=preview-s,heading_error_deg=heading,
            task_space_controller=True,task_terminal_capture=terminal,
            task_position_error_local_mm=position_error.tolist(),
            tracking_target_mm=np.asarray(target).tolist(),
            tracking_target_angle_deg=math.degrees(math.atan2(float(np.linalg.norm(position_error[:2])),float(position_error[2]))),
            tendon_response=observation.get('tendon_response'),
            task_solver=solved['diagnostics'],task_stall_s=self.task_stall_s)
        self.last_action = dict(action)
        return action


def configure_lab(lab):
    """Read-only observation adapter for the isolated evaluation harness."""
    from two_segment_tdcr_opencr.tendon_task_jacobian import TendonTaskObserver
    observer = TendonTaskObserver(lab.tendon)
    automatic_action = lab.automatic_action

    def observed_action():
        lab.nav.task_observation = observer.sample()
        return automatic_action()

    lab.automatic_action = observed_action
