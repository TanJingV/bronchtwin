"""Independent branch/stall experiment. Never edits the desktop or robot model.

Original endpoint is retained. Checkpoint restores are separate counterfactual
experiments, not robot movements or a claimed continuous navigation video.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
from pathlib import Path
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from autonomous_navigation_v2 import AdaptiveRecedingHorizonNavigator, NavigationConfig
from curvature_speed_plan import CurvatureSpeedPlan
from export_terminal_branch_trajectories import read_centerline_curves, build_endpoint_tree, DEFAULT_INPUT
from pathplan import pathplan
from navigation_waypoints import next_waypoint_index
from safe_branch_navigation import SafeBranchPlanner
from lung_breathing import LungBreathing
from two_segment_tdcr_opencr.passive_joint_control import PassiveJointParameterController, PassiveActiveFollowerController
from two_segment_tdcr_opencr.contact_stabilization import ActiveTipContactRegularizer
from two_segment_tdcr_opencr.responsive_contact_control import ResponsiveContactController
from two_segment_tdcr_opencr.tendon_compass_control import TendonCompassController

XML = ROOT / 'meshes/cable_robot_bronch_final_seg2.xml'
STATE = mujoco.mjtState.mjSTATE_INTEGRATION
STEPS = 20


def encode(value):
    if isinstance(value, mujoco.mjtState):
        return dict(mujoco_state_enum=int(value))
    if isinstance(value, np.ndarray):
        return dict(array=value.tolist(), dtype=str(value.dtype))
    if isinstance(value, np.generic):
        return value.item()
    if dataclasses.is_dataclass(value):
        return dict(dataclass=type(value).__name__, fields=encode(dataclasses.asdict(value)))
    if isinstance(value, AdaptiveRecedingHorizonNavigator):
        return dict(controller=type(value).__name__, fields=encode(vars(value)))
    if isinstance(value, CurvatureSpeedPlan):
        return dict(path_speed_plan=type(value).__name__, fields=encode(vars(value)))
    if isinstance(value, dict):
        return {str(k): encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [encode(v) for v in value]
    if isinstance(value, (str, float, int, bool)) or value is None:
        return value
    raise TypeError(f'Uncaptured controller state: {type(value)}')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def frozen_sources():
    paths = list((ROOT/'window').glob('*.py')) + list((ROOT/'two_segment_tdcr_opencr').glob('*.py'))
    paths += list((ROOT/'meshes').glob('*.xml')) + [DEFAULT_INPUT]
    return {str(Path(p).relative_to(ROOT)): hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in paths}


class StallLab:
    def __init__(self, terminal, endpoint=None, safe_target=False, entry_threshold_mm=None,
                 constant_forward_speed_mm_s=None, tendon_limit_n=None, closed_loop=False,
                 breathing=False, breathing_rate_bpm=15., breathing_amplitude_mm=4.,
                 breathing_sway_deg=1., point_threshold=None, outlet_protection=True,
                 model_path=None, engine_profile=None, navigator_factory=None,
                 contact_controller_factory=None, control_frame_forward=True):
        self.terminal = int(terminal)
        self.closed_loop = bool(closed_loop)
        # The desktop's current default is 3 mm; retain 4 mm for historical
        # non-feedback experiments unless their caller explicitly overrides it.
        self.point_threshold = float((3. if closed_loop else 4.) if point_threshold is None else point_threshold)
        if not np.isfinite(self.point_threshold) or self.point_threshold <= 0.:
            raise ValueError('point_threshold must be a positive finite distance')
        if entry_threshold_mm is None:
            entry_threshold_mm = self.point_threshold
        self.model_path = Path(XML if model_path is None else model_path).resolve()
        self.engine_profile = dict(engine_profile or {})
        self.control_frame_forward = bool(control_frame_forward)
        self.m = mujoco.MjModel.from_xml_path(str(self.model_path))
        self._apply_engine_profile()
        self.d = mujoco.MjData(self.m)
        m, d = self.m, self.d
        mujoco.mj_resetDataKeyframe(m, d, m.key('home').id)
        mujoco.mj_forward(m, d)
        self.regularizer = ActiveTipContactRegularizer(m, d)
        self.passive = PassiveJointParameterController(m)
        self.guard = (contact_controller_factory or ResponsiveContactController)(
            m, d, project_state=self.passive.enforce_base_guide)
        # Historical branch experiments remain static unless explicitly enabled.
        # Dynamic experiments always share the robot's physical simulation clock.
        self.lung_breathing = LungBreathing(m, d)
        self.lung_breathing.set_time_mode('simulation')
        self.lung_breathing.configure(enabled=breathing, rate_bpm=breathing_rate_bpm,
                                      amplitude_mm=breathing_amplitude_mm, sway_deg=breathing_sway_deg)
        self.lung_breathing.reset()
        self.guard.kinematic_update = self.lung_breathing.apply
        mujoco.mj_forward(m, d)
        self.follower = PassiveActiveFollowerController(m, d)
        self.tendon = TendonCompassController(m, d)
        if tendon_limit_n is not None:
            m.actuator_forcerange[self.tendon.actuator_ids, 0] = -float(tendon_limit_n)
        if constant_forward_speed_mm_s is not None:
            self.guard.set_constant_forward_speed(constant_forward_speed_mm_s)
        # Same runtime options as the desktop constructor.
        if not self.engine_profile:
            m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
            m.opt.timestep = min(float(m.opt.timestep), .0002)
        else:
            self._apply_engine_profile()
        m.opt.impratio = max(float(m.opt.impratio), 100.)
        self.dt = STEPS * m.opt.timestep
        self.control_steps = STEPS
        mesh = m.mesh('visual_mesh').id
        self.lung_geom_id = int(np.flatnonzero((m.geom_dataid == mesh) & (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH))[0])
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, m.mesh_quat[mesh])
        self._mesh_rotation = r.reshape(3, 3).copy()
        self._mesh_position = m.mesh_pos[mesh].copy()
        self._refresh_lung_frame()
        self.camera = m.camera('tip_camera').id
        self.tip_site = m.site('tip_center').id
        self.slider = int(m.jnt_qposadr[m.joint('slid_M').id])
        self.actuator = m.actuator('act_slid_M').id
        self.middle = m.body('seg2_body').id
        self.base = m.body('base_link').id
        self.base_pose = np.r_[d.xpos[self.base], d.xquat[self.base]].copy()
        curves = read_centerline_curves(DEFAULT_INPUT)
        _, inlet, terminals, _ = build_endpoint_tree(curves)
        _, route, _ = pathplan(curves, inlet, terminals[terminal-1] if endpoint is None else endpoint)
        self.original_route = np.asarray(route)
        candidate, self.target_metadata = SafeBranchPlanner().plan(self.original_route)
        route = candidate if safe_target else self.original_route.copy()
        self.guide_metadata = None
        if closed_loop:
            from path_clearance_guide import optimize_guide
            route,self.guide_metadata = optimize_guide(self.original_route)
        position, rotation = self.pose()
        entry = int(np.argmin(np.linalg.norm(route-position, axis=1)))
        route = route[entry:]
        distance = float(np.linalg.norm(route[0]-position))
        if distance > entry_threshold_mm:
            approach = np.linspace(position, route[0], max(2, int(np.ceil(distance/2))+1))
            route = np.vstack([approach[:-1], route])
        elif distance > .1:
            route = np.vstack([position, route])
        self.route = route
        self._refresh_lung_frame()
        self.delta = np.diff(self.original_route, axis=0)
        self.lengths = np.linalg.norm(self.delta, axis=1)
        self.arc = np.r_[0., np.cumsum(self.lengths)]
        self.nav = AdaptiveRecedingHorizonNavigator(NavigationConfig(compensate_distal_path=True))
        self.nav.config.allow_feed_reversal = constant_forward_speed_mm_s is None
        if closed_loop:
            from closed_loop_navigation import ClosedLoopNavigator, configure_feedback_physics, feedback_control_steps
            configure_feedback_physics(m,self.guard,self.passive,self.follower,self.tendon,self.regularizer)
            self._apply_engine_profile()
            self.control_steps = feedback_control_steps(m)
            self.dt = self.control_steps*m.opt.timestep
            self.guard.set_constant_forward_speed(0.)
            self.nav = (navigator_factory or ClosedLoopNavigator)(self.nav,self.dt)
        self.nav.reset(route, position, rotation)
        self.index = next_waypoint_index(self.route,0)
        self.last_action = None
        self.desktop_reached = False
        self.completion_evidence = None
        self.navigation_failure = None
        self.outlet_monitor = None
        if closed_loop and outlet_protection:
            from navigation_outlet_guard import MujocoOutletMonitor
            self.outlet_monitor = MujocoOutletMonitor(m, d, curves=curves)
            self.outlet_monitor.reset(self.original_route[-1], route_model_mm=self.original_route)
        self.controllers = ('nav', 'regularizer', 'passive', 'guard', 'follower', 'tendon', 'lung_breathing')
        self.records = []
        self.states = []

    def _apply_engine_profile(self):
        """Opt-in engine configuration; historical callers keep identical defaults."""
        profile = self.engine_profile
        enums = dict(integrator=(mujoco.mjtIntegrator, 'mjINT_'),
                     solver=(mujoco.mjtSolver, 'mjSOL_'),
                     jacobian=(mujoco.mjtJacobian, 'mjJAC_'))
        for name, value in profile.items():
            if name in enums:
                enum, prefix = enums[name]
                setattr(self.m.opt, name, getattr(enum, prefix+str(value).upper()))
            elif name == 'timestep':
                if not np.isfinite(value) or value <= 0:
                    raise ValueError('Engine timestep must be finite and positive')
                self.m.opt.timestep = float(value)
            else:
                raise ValueError(f'Unsupported engine profile field: {name}')

    def _refresh_lung_frame(self):
        """Map the unchanged anatomical paths through the current lung pose."""
        self.model_rotation = self.d.geom_xmat[self.lung_geom_id].reshape(3, 3) @ self._mesh_rotation.T
        self.model_origin = self.d.geom_xpos[self.lung_geom_id] - self.model_rotation @ self._mesh_position
        if hasattr(self, 'original_route'):
            self.original_route_world_m = self.model_points_to_world_m(self.original_route)
            self.target_world_m = self.original_route_world_m[-1].copy()
        if hasattr(self, 'route'):
            self.route_world_m = self.model_points_to_world_m(self.route)

    def model_points_to_world_m(self, points):
        return np.asarray(points, dtype=float) @ self.model_rotation.T / 1000. + self.model_origin

    def pose(self):
        """Physical tip_center and probe axes in the current lung frame."""
        self._refresh_lung_frame()
        return (self.model_rotation.T @ (self.d.site_xpos[self.tip_site]-self.model_origin)*1000,
                self.model_rotation.T @ self.d.cam_xmat[self.camera].reshape(3, 3) @ np.diag([-1., 1., -1.]))

    def projection(self, p):
        alpha = np.clip(np.sum((p-self.original_route[:-1])*self.delta, axis=1)/np.maximum(self.lengths**2, 1e-12), 0, 1)
        distance = np.linalg.norm(self.original_route[:-1]+alpha[:, None]*self.delta-p, axis=1)
        i = int(np.argmin(distance))
        return float(self.arc[i]+alpha[i]*self.lengths[i]), float(distance[i])

    def snapshot(self):
        saved = mujoco.MjData(self.m)
        mujoco.mj_copyData(saved, self.m, self.d)
        python = {name: {k: copy.deepcopy(v) for k, v in vars(getattr(self, name)).items()
                         if k not in ('model', 'data', 'project_state', 'kinematic_update')}
                  for name in self.controllers}
        return dict(data=saved, python=python, armature=self.m.dof_armature.copy(),
                    index=self.index, last_action=copy.deepcopy(self.last_action),
                    desktop_reached=self.desktop_reached,
                    completion_evidence=copy.deepcopy(self.completion_evidence),
                    navigation_failure=copy.deepcopy(self.navigation_failure),
                    outlet_state=self.outlet_monitor.snapshot() if self.outlet_monitor is not None else None)

    def restore(self, snap):
        self.m.dof_armature[:] = snap['armature']
        mujoco.mj_copyData(self.d, self.m, snap['data'])
        for name, attrs in snap['python'].items():
            vars(getattr(self, name)).update(copy.deepcopy(attrs))
        self.index, self.last_action = snap['index'], copy.deepcopy(snap['last_action'])
        self.desktop_reached = bool(snap.get('desktop_reached', False))
        self.completion_evidence = copy.deepcopy(snap.get('completion_evidence'))
        self.navigation_failure = copy.deepcopy(snap.get('navigation_failure'))
        if self.outlet_monitor is not None:
            if snap.get('outlet_state') is not None:
                self.outlet_monitor.restore(snap['outlet_state'])
            else:
                self.outlet_monitor.reset(self.original_route[-1], route_model_mm=self.original_route)
        self.records, self.states = [], []
        self._refresh_lung_frame()

    def save_checkpoint(self, directory, snap):
        directory.mkdir(parents=True, exist_ok=True)
        state = np.empty(mujoco.mj_stateSize(self.m, STATE))
        mujoco.mj_getState(self.m, snap['data'], state, STATE)
        mujoco.mj_saveModel(self.m, str(directory/'runtime_model.mjb'))
        np.savez_compressed(directory/'integration_state.npz', state=state, state_spec=int(STATE),
                            armature=snap['armature'], original_route=self.original_route,
                            tracking_route=self.route, model_rotation=self.model_rotation,
                            model_origin=self.model_origin,
                            original_route_world_m=self.original_route_world_m,
                            tracking_route_world_m=self.route_world_m)
        write_json(directory/'controllers.json', encode(dict(python=snap['python'],
                   index=snap['index'], last_action=snap['last_action'],
                   desktop_reached=snap.get('desktop_reached', False),
                   completion_evidence=snap.get('completion_evidence'),
                   navigation_failure=snap.get('navigation_failure'),
                   outlet_state=snap.get('outlet_state'))))

    def outlet_failure_hold_action(self):
        """Hold applied tendon commands; zero speed clears accumulated feed force."""
        self.guard.set_constant_forward_speed(0.)
        return dict(steering_proximal=self.tendon.segment_vectors[0].copy(),
            steering_distal=self.tendon.segment_vectors[1].copy(),
            closed_loop_forward_feed=True, forward_speed_mm_s=0.,
            insertion_step_mm=0., insertion_delta=0., waypoint_reached=False,
            navigation_failed=True, failure=copy.deepcopy(self.navigation_failure))

    def automatic_action(self):
        """Compute a desktop-equivalent action, including sparse gate handling.

        Callers MUST stop without another step() when desktop_reached becomes
        true. Reaching a gate recomputes its label at the same physical time,
        as the desktop does, without integrating steering or feed twice.
        """
        if self.desktop_reached and self.completion_evidence['sim_s'] == float(self.d.time):
            return copy.deepcopy(self.last_action)
        if self.outlet_monitor is not None and self.navigation_failure is None:
            try:
                self.navigation_failure = self.outlet_monitor.check()
            except Exception as exc:
                self.navigation_failure = dict(reason='outlet_monitor_error', error=str(exc))
        if self.navigation_failure is not None:
            self.desktop_reached = False
            self.completion_evidence = None
            self.last_action = self.outlet_failure_hold_action()
            return copy.deepcopy(self.last_action)
        position, rotation = self.pose()
        kwargs = dict(position=position, rotation=rotation,
            point_threshold=self.point_threshold, centerline_tolerance=5., max_step=3., speed_scale=.65,
            tip_jacobian=self.tendon.tip_position_jacobian(),
            insertion_position_mm=float(self.d.qpos[self.slider])*1000)
        if self.closed_loop:
            kwargs['control_time_s'] = float(self.d.time)
        action = self.nav.compute(target_index=self.index, **kwargs)
        self.desktop_reached = False
        if action['waypoint_reached']:
            if self.index < len(self.route)-1:
                self.index = next_waypoint_index(self.route,self.index)
                if self.closed_loop:
                    action = self.nav.compute(target_index=self.index, **kwargs)
            else:
                status = self.guard.status()
                numeric_ok = (not status.get('stability_fault') and status['blocked_steps'] < 3
                    and np.isfinite(self.d.qpos).all() and np.isfinite(self.d.qvel).all()
                    and int(np.sum(self.d.warning.number)) == 0)
                original_distance = float(np.linalg.norm(position-self.original_route[-1]))
                self.desktop_reached = bool(numeric_ok and original_distance <= self.point_threshold)
                if self.desktop_reached:
                    self.completion_evidence = dict(sim_s=float(self.d.time), target_index=self.index,
                        position_reference='tip_center',
                        final_gate_index=len(self.route)-1, original_endpoint_distance_mm=original_distance,
                        point_threshold_mm=self.point_threshold,
                        tracking_remaining_mm=float(self.nav.arc[-1]-action['path_progress_mm'])
                            if self.closed_loop else None,
                        contact_qualified=bool(status['completion_safe']),
                        contact_required=False if self.closed_loop else True)
        self.last_action = copy.deepcopy(action)
        return action

    def step(self, action):
        m, d = self.m, self.d
        if self.navigation_failure is not None:
            action = self.outlet_failure_hold_action()
        self.desktop_reached = False
        self.completion_evidence = None
        self.last_action = copy.deepcopy(action)
        self.tendon.set_segment_vector(0, action['steering_proximal'])
        self.tendon.set_segment_vector(1, action['steering_distal'])
        if action.get('closed_loop_forward_feed'):
            self.guard.set_constant_forward_speed(action['forward_speed_mm_s'])
        d.ctrl[self.actuator] = self.guard.target(float(action['insertion_step_mm'])/1000, self.dt)
        peak_force, peak_depth = 0., 0.
        for _ in range(self.control_steps):
            d.qfrc_applied[:] = 0
            self.regularizer.before_step()
            self.follower.apply()
            self.passive.enforce_base_guide(d)
            valid = self.guard.step()
            peak_force = max(peak_force, self.guard.normal_force_n)
            peak_depth = max(peak_depth, self.guard.penetration_m*1000)
            if not valid:
                break
        # The responsive guard refreshes step1 AFTER every accepted step2.
        # Its cache has current post-integration poses, velocities and contacts,
        # but step1 can reallocate constraint rows WITHOUT solving their forces.
        # The task observer must receive forces paired with this current layout.
        self._refresh_control_frame_dynamics()
        p, r = self.pose()
        progress, cross = self.projection(p)
        row = dict(sim_s=float(d.time), breathing=self.lung_breathing.metadata(),
            navigation_failure=copy.deepcopy(self.navigation_failure),
            position_reference='tip_center', tip_world_m=d.site_xpos[self.tip_site].tolist(),
            camera_world_m=d.cam_xpos[self.camera].tolist(), target_world_m=self.target_world_m.tolist(),
            model_rotation=self.model_rotation.tolist(), model_origin_m=self.model_origin.tolist(),
            progress_mm=progress, cross_track_mm=cross,
            endpoint_distance_mm=float(np.linalg.norm(p-self.original_route[-1])),
            candidate_distance_mm=float(np.linalg.norm(p-np.asarray(self.target_metadata['candidate_endpoint_mm']))),
            tip_mm=p.tolist(), tip_forward=r[:, 2].tolist(),
            middle_mm=(self.model_rotation.T@(d.xpos[self.middle]-self.model_origin)*1000).tolist(),
            slider_mm=float(d.qpos[self.slider])*1000, slider_target_mm=float(d.ctrl[self.actuator])*1000,
            feed_force_n=float(d.actuator_force[self.actuator]), frame_peak_normal_force_n=peak_force,
            frame_peak_penetration_mm=peak_depth, guard=self.guard.status(), waypoint=self.index,
            action=copy.deepcopy(action), warnings=int(np.sum(d.warning.number)),
            base_delta=float(np.max(np.abs(np.r_[d.xpos[self.base], d.xquat[self.base]]-self.base_pose))))
        row['contact_limit_exceeded'] = self.guard.peak_penetration_m > .0004
        row['valid'] = bool(valid and row['warnings'] == 0 and (
                            self.guard.constant_forward_speed_m_s is not None or not row['contact_limit_exceeded'])
                            and np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
        self.records.append(row)
        if len(self.records) % 10 == 1:
            self.states.append((float(d.time), d.qpos.copy(), d.qvel.copy(), d.ctrl.copy()))
        return row

    def _refresh_control_frame_dynamics(self):
        """Finish forces for observers while optionally reusing geometry stages."""
        m, d = self.m, self.d
        if self.control_frame_forward or not self.guard._prepared_is_current():
            mujoco.mj_forward(m, d)
        else:
            # This skips only repeated flex/BVH and mass-matrix preparation.
            # Never reuse efc_force after step1 rebuilds contact/constraint rows.
            # MuJoCo 4 discrete also needs effective actuator metrics and
            # constraint regularization/reference updates. The official skip
            # entry point includes these; three isolated fwd* calls do not.
            mujoco.mj_forwardSkip(m, d, mujoco.mjtStage.mjSTAGE_VEL, 0)

    def export(self, directory, reason, *, tolerance_mm=None):
        directory.mkdir(parents=True, exist_ok=True)
        last = self.records[-1] if self.records else {}
        tolerance_mm = self.point_threshold if tolerance_mm is None else float(tolerance_mm)
        # Closed-loop success is an observed final-gate controller event, not
        # a post-hoc distance check on a short local rollout or a contact test.
        reached = self.desktop_reached if self.closed_loop else bool(
            last and last['valid'] and last['endpoint_distance_mm']<=tolerance_mm
            and self.arc[-1]-last['progress_mm']<=tolerance_mm and last['cross_track_mm']<=tolerance_mm
            and last['guard']['completion_safe'])
        summary = dict(reason=reason, frames=len(self.records), last=last,
            position_reference='tip_center',
            breathing=self.lung_breathing.metadata(),
            maximum_penetration_mm=max((r['frame_peak_penetration_mm'] for r in self.records), default=0.),
            target_metadata=self.target_metadata, original_endpoint_retained=True,
            endpoint_tolerance_mm=float(tolerance_mm),
            navigation_failure=copy.deepcopy(self.navigation_failure),
            reached_original_endpoint=bool(reached), completion_evidence=self.completion_evidence,
            exact_live_snapshot=False, terminal=self.terminal,
            source='home-state headless navigation with current model and original terminal route')
        write_json(directory/'result.json', summary)
        write_json(directory/'trace.json', self.records)
        states = self.states + [(float(self.d.time), self.d.qpos.copy(), self.d.qvel.copy(), self.d.ctrl.copy())]
        np.savez_compressed(directory/'trajectory.npz', time_s=[s[0] for s in states],
                            qpos=[s[1] for s in states], qvel=[s[2] for s in states], ctrl=[s[3] for s in states])
        return summary


def local_candidates():
    yield 'hold_feed', np.zeros(4), False
    for scale in (.04, .08):
        for axis in range(4):
            for sign in (-1, 1):
                offset = np.zeros(4)
                offset[axis] = scale*sign
                yield f'axis{axis}_{scale*sign:+.2f}', offset, False
    yield 'retreat_hold_feed', np.zeros(4), True


def rollout(lab, snap, offset, retreat, duration):
    lab.restore(snap)
    initial_slider = float(lab.d.qpos[lab.slider])*1000
    baseline = np.r_[snap['last_action']['steering_proximal'], snap['last_action']['steering_distal']]
    # Distal motor demand includes proximal tendon travel compensation.
    motor_offset = offset.copy()
    motor_offset[2:] += np.array([[.94, -.026], [0., .92]]) @ offset[:2]
    start_progress = lab.projection(lab.pose()[0])[0]
    start_time = float(lab.d.time)
    for frame in range(max(1, int(duration/lab.dt))):
        elapsed = float(lab.d.time)-start_time
        vectors = baseline + motor_offset*min(1., elapsed/.08)
        feed = .4
        if retreat and elapsed < .08:
            # This bounds the EXPLICIT test command, not the safety supervisor.
            feed = -min(.15, max(0., float(lab.d.qpos[lab.slider])*1000-(initial_slider-.8)))
        elif elapsed < .08:
            feed = 0.
        row = lab.step(dict(steering_proximal=vectors[:2].tolist(), steering_distal=vectors[2:].tolist(),
                            insertion_step_mm=feed, motion_mode='independent_local_probe'))
        if not row['valid']:
            break
    end = lab.records[-1]
    good = bool(all(r['valid'] for r in lab.records) and end['cross_track_mm']<=5.)
    tip = np.asarray([r['tip_mm'] for r in lab.records])
    oscillation = float(np.sum(np.linalg.norm(np.diff(tip, axis=0), axis=1))-np.linalg.norm(tip[-1]-tip[0]))
    return dict(progress_gain_mm=end['progress_mm']-start_progress, valid=good,
        cross_track_mm=end['cross_track_mm'], endpoint_distance_mm=end['endpoint_distance_mm'],
        peak_penetration_mm=max(r['frame_peak_penetration_mm'] for r in lab.records),
        backoff_fraction=float(np.mean([r['guard']['phase']=='wall_backoff' for r in lab.records])),
        excess_tip_travel_mm=oscillation, actual_slider_change_mm=end['slider_mm']-initial_slider,
        end_tip_mm=end['tip_mm'], simulation_duration_s=float(lab.d.time)-start_time,
        # A short probe is NOT proof of passing the bend or the complete route.
        bend_passed=False, full_path_passed=False)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    sources = frozen_sources()
    write_json(args.output/'frozen_sources.json', sources)
    lab = StallLab(args.terminal, closed_loop=args.closed_loop, breathing=args.breathing,
                   breathing_rate_bpm=args.breathing_rate_bpm,
                   breathing_amplitude_mm=args.breathing_amplitude_mm,
                   breathing_sway_deg=args.breathing_sway_deg)
    # Fail fast if a future controller adds an unsupported state type.
    encode(lab.snapshot()['python'])
    started = time.perf_counter()
    high, last_progress = lab.projection(lab.pose()[0])[0], float(lab.d.time)
    reason = 'sim_time_limit'
    print(json.dumps(dict(stage='baseline', terminal=args.terminal, target=lab.target_metadata)), flush=True)
    while lab.d.time < args.max_sim:
        if time.perf_counter()-started > args.max_wall:
            reason = 'wall_time_limit'
            break
        action = lab.automatic_action()
        if lab.navigation_failure is not None:
            reason = lab.navigation_failure['reason']
            break
        if lab.closed_loop and lab.desktop_reached:
            reason = 'original_endpoint'
            break
        row = lab.step(action)
        if not row['valid']:
            reason = 'unsafe_or_numerical_warning'
            break
        if not lab.closed_loop and row['endpoint_distance_mm']<=lab.point_threshold and lab.arc[-1]-row['progress_mm']<=lab.point_threshold and row['guard']['completion_safe']:
            reason = 'original_endpoint'
            break
        if row['progress_mm'] > high+1:
            high, last_progress = row['progress_mm'], float(lab.d.time)
        if lab.d.time-last_progress >= args.stall_sim:
            reason = 'no_1mm_progress_sim_window'
            break
        if len(lab.records)%100 == 0:
            print(json.dumps(dict(stage='baseline', sim_s=lab.d.time, wall_s=time.perf_counter()-started,
                progress=row['progress_mm'], endpoint_distance=row['endpoint_distance_mm'], phase=row['guard']['phase'])), flush=True)
    baseline = lab.export(args.output/'baseline', reason)
    baseline['wall_seconds'] = time.perf_counter()-started
    write_json(args.output/'baseline/result.json', baseline)
    snap = lab.snapshot()
    lab.save_checkpoint(args.output/'checkpoint', snap)
    results = []
    if reason == 'no_1mm_progress_sim_window' and args.search:
        for name, offset, retreat in local_candidates():
            result = rollout(lab, snap, offset, retreat, args.probe_sim)
            result.update(name=name, offset=offset.tolist(), retreat=retreat)
            results.append(result)
            lab.export(args.output/'probes'/name, 'local_probe_only')
            write_json(args.output/'probe_results.json', results)
            print(json.dumps(dict(stage='probe', **result)), flush=True)
        eligible = [r for r in results if r['valid'] and r['progress_gain_mm']>1.]
        if eligible:
            best = max(eligible, key=lambda r:r['progress_gain_mm']-.2*r['cross_track_mm']-.2*r['excess_tip_travel_mm'])
            repeat = []
            for i in range(3):
                result = rollout(lab, snap, np.asarray(best['offset']), best['retreat'], args.probe_sim)
                lab.export(args.output/f'repeat_{i+1}', 'local_probe_repeat_only')
                repeat.append(result)
            write_json(args.output/'repeat_results.json', dict(selected=best, repeats=repeat,
                identical_endpoints=bool(np.array_equal(repeat[0]['end_tip_mm'], repeat[1]['end_tip_mm'])
                    and np.array_equal(repeat[1]['end_tip_mm'], repeat[2]['end_tip_mm'])),
                full_path_verified=False))
    unchanged = frozen_sources()==sources
    write_json(args.output/'experiment_status.json', dict(baseline_reason=reason,
        original_endpoint_reached=baseline['reached_original_endpoint'], source_files_unchanged=unchanged,
        probes=len(results), full_path_verified=False, production_merged=False,
        total_wall_seconds=time.perf_counter()-started))
    print(json.dumps(dict(stage='finished', output=str(args.output), source_files_unchanged=unchanged)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--terminal', type=int, default=9)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-sim', type=float, default=9.)
    parser.add_argument('--max-wall', type=float, default=240.)
    parser.add_argument('--stall-sim', type=float, default=.8)
    parser.add_argument('--probe-sim', type=float, default=.4)
    parser.add_argument('--search', action='store_true')
    parser.add_argument('--closed-loop', action='store_true', help='Use the current desktop feedback controller.')
    parser.add_argument('--breathing', action='store_true', help='Enable respiratory motion on the physical simulation clock; default is static.')
    parser.add_argument('--breathing-rate-bpm', type=float, default=15.)
    parser.add_argument('--breathing-amplitude-mm', type=float, default=4.)
    parser.add_argument('--breathing-sway-deg', type=float, default=1.)
    args = parser.parse_args()
    threading.stack_size(16*1024*1024)
    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(run, args).result()
