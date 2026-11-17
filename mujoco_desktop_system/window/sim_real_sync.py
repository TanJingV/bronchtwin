"""Calibrated seven-axis simulation-to-Trio bridge (no hardware import at load).

Input is six commanded tendon pulls in mm, then insertion in mm. Output is
seven controller-native positions. Never assume native units are millimetres.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def finite(value, shape, name):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f'{name}: expected finite {shape}')
    return result


def analogue_servo_ready(state):
    """Validated hardware is ATYPE 44; DRIVE_ENABLE describes a remote bus.

    Other axis types need a separately verified readiness policy before motion.
    """
    return (bool(state.get('drive_enabled'))
            and len(state.get('axis_type', [])) == 7
            and all(v == 44 for v in state['axis_type'])
            and len(state.get('servo', [])) == 7 and all(state['servo'])
            and len(state.get('axis_status', [])) == 7
            and not any(state['axis_status']))


def tendon_basis():
    """Five independently excited coordinates: two bends per triad + feed."""
    basis = np.zeros((7, 5))
    for group, angles in enumerate(((0, 120, 240), (60, 180, 300))):
        angles = np.radians(angles)
        basis[group*3:group*3+3, group*2:group*2+2] = np.column_stack((np.cos(angles), np.sin(angles)))
    basis[6, 4] = 1
    return basis


def fit_motor_map(sim_mm, native):
    """Fit axis permutation/sign/gain and cross-coupling from matched poses.

    The two zero-sum tendon triads only span four dimensions, so blindly fitting
    an invertible 7x7 matrix would be unidentifiable. Pretension is the offset.
    """
    x, y = np.asarray(sim_mm, float), np.asarray(native, float)
    if x.ndim != 2 or x.shape[1] != 7 or y.shape != x.shape or len(x) < 12:
        raise ValueError('至少需要 12 组配对的七轴数据（含双段二维弯曲和进给）')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('配对数据包含缺失或无效值')
    inverse = np.linalg.pinv(tendon_basis())
    z = x @ inverse.T
    if not np.allclose(z @ tendon_basis().T, x, atol=1e-4):
        raise ValueError('配对仿真输入包含未建模共模拉量，不能据此拟合差动映射')
    # A chronological holdout makes extrapolation/drift visible.
    split = max(6, int(len(x)*0.75))
    train = np.column_stack([z[:split], np.ones(split)])
    scale = np.std(z[:split], axis=0)
    if np.any(scale < 1e-5):
        raise ValueError('校准动作未覆盖双段二维方位及进给，不能辨识全部轴')
    normalized = (z[:split]-z[:split].mean(0))/scale
    if np.linalg.matrix_rank(normalized) < 5 or np.linalg.cond(normalized) > 1000:
        raise ValueError('校准动作相关性过高，不能辨识轴映射')
    coefficients = np.linalg.lstsq(train, y[:split], rcond=None)[0]
    prediction = np.column_stack([z, np.ones(len(z))]) @ coefficients
    heldout = np.sqrt(np.mean((prediction[split:]-y[split:])**2, axis=0))
    matrix = coefficients[:5].T @ inverse
    report = {'samples': len(x), 'holdout_samples': len(x)-split,
              'holdout_rms_native': heldout.tolist(),
              'train_rms_native': np.sqrt(np.mean((prediction[:split]-y[:split])**2, axis=0)).tolist(),
              'feature_min': z[:split].min(0).tolist(), 'feature_max': z[:split].max(0).tolist(),
              'fit_scope': 'paired poses; five independent inputs; no unobserved common-mode tension'}
    return matrix, coefficients[5], report


def register_points(sim_points_mm, real_points_mm):
    """Proper rigid R,t: real = R @ sim + t. No scale/reflection fitting."""
    a, b = np.asarray(sim_points_mm, float), np.asarray(real_points_mm, float)
    if a.ndim != 2 or a.shape[1] != 3 or b.shape != a.shape or len(a) < 3:
        raise ValueError('至少需要三组对应的三维点，单位 mm')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('配准点存在无效值')
    ac, bc = a-a.mean(0), b-b.mean(0)
    if min(np.linalg.matrix_rank(ac), np.linalg.matrix_rank(bc)) < 2:
        raise ValueError('配准点共线，无法确定方位')
    u, _, vt = np.linalg.svd(ac.T @ bc)
    correction = np.diag([1., 1., np.linalg.det(vt.T @ u.T)])
    rotation = vt.T @ correction @ u.T
    translation = b.mean(0)-rotation @ a.mean(0)
    errors = np.linalg.norm(a @ rotation.T + translation-b, axis=1)
    return {'rotation_real_from_sim': rotation.tolist(), 'translation_mm': translation.tolist(),
            'rms_mm': float(np.sqrt(np.mean(errors**2))), 'max_mm': float(errors.max()),
            'samples': len(a)}


@dataclass
class SyncProfile:
    payload: dict

    def __post_init__(self):
        p = self.payload
        if p.get('schema_version') not in (1, 2):
            raise ValueError('未知同步配置版本')
        if p.get('accepted_for_hardware') is False:
            raise ValueError('此文件是未通过实机验证的诊断结果，不能作为执行配置')
        self.matrix = finite(p['matrix_native_per_mm'], (7, 7), 'matrix')
        self.offset = finite(p['offset_native'], (7,), 'offset')
        self.low = finite(p['lower_native'], (7,), 'lower')
        self.high = finite(p['upper_native'], (7,), 'upper')
        self.rate = finite(p['max_rate_native_s'], (7,), 'rate')
        self.error = finite(p['max_tracking_error_native'], (7,), 'tracking error')
        if np.any(self.low >= self.high) or np.any(self.rate <= 0) or np.any(self.error <= 0):
            raise ValueError('行程、速度或跟随误差阈值无效')
        fit = p['fit']
        self.feature_min = finite(fit['feature_min'], (5,), 'feature_min')
        self.feature_max = finite(fit['feature_max'], (5,), 'feature_max')
        if np.any(self.feature_min >= self.feature_max):
            raise ValueError('配准输入覆盖范围无效')
        if p['schema_version'] == 1:
            rms = finite(fit['holdout_rms_native'], (7,), 'validation RMS')
            if np.any(rms < 0) or np.any(rms > self.error / 2):
                raise ValueError('留出验证误差超过跟随阈值的一半')
        else:
            validation = p['pose_validation']
            errors = finite([validation['position_rms_mm'], validation['orientation_rms_deg'],
                             validation['image_rms_px']], (3,), 'physical pose validation')
            if (p.get('accepted_for_hardware') is not True or validation.get('feature_rank') != 5
                    or validation.get('samples', 0) < 18 or not validation.get('source_runs')
                    or np.any(errors < 0) or np.any(errors > [.5, 2., 5.])):
                raise ValueError('局部位姿标定未通过独立五维运动验证（0.5 mm、2°、5 px）')
            finite(p['controller_speed_native_s'], (7,), 'verified controller speeds')
            radius = finite(p['feature_l1_radius_mm'], (5,), 'verified local feature radii')
            if np.any(radius <= 0):
                raise ValueError('局部标定范围必须为正')
        # A registration is stored separately from motor mapping: camera/world
        # extrinsics must never be applied directly to three tendon positions.
        if p.get('registration'):
            r = finite(p['registration']['rotation_real_from_sim'], (3, 3), 'rotation')
            finite(p['registration']['translation_mm'], (3,), 'translation')
            if not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or np.linalg.det(r) < .999:
                raise ValueError('方位配准旋转矩阵无效')

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding='utf-8-sig')))

    def target(self, sim_mm):
        sim = finite(sim_mm, (7,), 'simulation command')
        inverse = np.linalg.pinv(tendon_basis())
        features = inverse @ sim
        if not np.allclose(tendon_basis() @ features, sim, atol=1e-4):
            raise ValueError('仿真腱绳含未校准共模分量（可能触及仿真限位）')
        if np.any(features < self.feature_min-1e-6) or np.any(features > self.feature_max+1e-6):
            raise ValueError('仿真动作超出标定覆盖范围')
        if self.payload.get('feature_l1_radius_mm') is not None:
            if np.sum(abs(features)/np.asarray(self.payload['feature_l1_radius_mm'])) > 1.+1e-6:
                raise ValueError('组合动作超出已验证的局部运动包络')
        target = self.matrix @ sim + self.offset
        if np.any(target < self.low) or np.any(target > self.high):
            raise ValueError('目标超出实机标定行程')
        return target

    def validation_summary(self):
        if self.payload['schema_version'] == 2:
            v = self.payload['pose_validation']
            return (f"局部实测 RMS：{v['position_rms_mm']:.3f} mm / {v['orientation_rms_deg']:.3f}° / "
                    f"{v['image_rms_px']:.3f} px；仅限已验证的小范围自由空间动作")
        return f"配对电机留出 RMS={np.round(self.payload['fit']['holdout_rms_native'], 4)}；末端形态精度需独立验证"

    def following_target(self, sim_mm):
        """Allow model extrapolation, with coordinated clipping to motor travel.

        Coverage is an accuracy label, not a disarm condition. Native bounds,
        common-mode validity and the worker's feedback guards remain enforced.
        The affine offset is the anchor, so no unverified per-axis reshaping is
        introduced when the extrapolated target reaches a travel boundary.
        """
        sim = finite(sim_mm, (7,), 'simulation command')
        features = np.linalg.pinv(tendon_basis()) @ sim
        if not np.allclose(tendon_basis() @ features, sim, atol=1e-4):
            raise ValueError('仿真腱绳含未校准共模分量（可能触及仿真限位）')
        outside = bool(np.any(features < self.feature_min-1e-6) or
                       np.any(features > self.feature_max+1e-6))
        if self.payload.get('feature_l1_radius_mm') is not None:
            outside |= bool(np.sum(abs(features)/np.asarray(self.payload['feature_l1_radius_mm'])) > 1.+1e-6)
        if np.any(self.offset < self.low) or np.any(self.offset > self.high):
            raise ValueError('标定基准超出实机行程，无法执行外推')
        delta = self.matrix @ sim
        if not np.isfinite(delta).all():
            raise ValueError('外推电机目标溢出')
        fraction = 1.
        for axis, value in enumerate(delta):
            if value > 0:
                fraction = min(fraction, (self.high[axis]-self.offset[axis])/value)
            elif value < 0:
                fraction = min(fraction, (self.low[axis]-self.offset[axis])/value)
        target = np.clip(self.offset+fraction*delta, self.low, self.high)
        return target, {'extrapolated': outside, 'travel_limited': fraction < 1.-1e-9,
                        'applied_fraction': float(fraction), 'raw_target_native': (self.offset+delta).tolist()}

    def pose_in_real_frame(self, position_mm, rotation):
        registration = self.payload.get('registration')
        if not registration:
            raise ValueError('未加载方位配准')
        r = np.asarray(registration['rotation_real_from_sim'])
        t = np.asarray(registration['translation_mm'])
        return r @ finite(position_mm, (3,), 'position') + t, r @ finite(rotation, (3, 3), 'orientation')


class TrioSyncWorker(threading.Thread):
    """Own the connection on one thread; latest command only, no motion queue.

    UI stalls expire the source after 250 ms. A firmware/controller watchdog is
    still needed for process death/network loss; host cancellation is best effort.
    """
    def __init__(self, connection_factory, endpoint, clock=time.monotonic, pose_guard=None):
        super().__init__(daemon=True, name='Trio simulation sync')
        self.factory, self.endpoint, self.clock = connection_factory, endpoint, clock
        self.pose_guard = pose_guard
        self.lock = threading.RLock()
        self.shutdown = threading.Event()
        self.connection = None
        self.profile = None
        self.armed = False
        self.owned_motion = False
        self.source = None
        self.snapshot = {'connected': False, 'status': '未连接', 'time': 0.}
        self.last_target = None
        self.expected_demand = None
        self.last_send = 0.
        self.last_source_time = None

    def publish(self, sim_mm):
        source = finite(sim_mm, (7,), 'source').copy()
        with self.lock:
            self.source = (source, self.clock())

    def state(self):
        with self.lock:
            return dict(self.snapshot, armed=self.armed)

    def arm(self, profile, confirmed=True, initial_sim=None):
        with self.lock:
            if not confirmed:
                raise ValueError('请先现场确认轴序、方向、速度及行程')
            now = self.clock()
            if not self.snapshot['connected']:
                raise ValueError('机器人尚未连接')
            # Initial state is a direct snapshot, not a newly generated command.
            # Discard commands from before enabling, including stale nonzero ones.
            initial = finite(initial_sim if initial_sim is not None else
                             (self.source[0] if self.source is not None else np.zeros(7)), (7,), 'initial simulation state')
            if not np.allclose(initial, 0., rtol=0, atol=1e-4):
                raise ValueError('请将仿真恢复到初始状态后开启同步')
            target, coverage = profile.following_target(np.zeros(7))
            if self.pose_guard is not None:
                self.pose_guard()
            measured = finite(self.snapshot['measured'], (7,), 'MPOS')
            demand = finite(self.snapshot['demand'], (7,), 'DPOS')
            if not all(self.snapshot['idle']):
                raise ValueError('控制器轴仍在运动，不能接管')
            if not analogue_servo_ready(self.snapshot):
                raise ValueError('需要正常的 ATYPE 44 模拟伺服、SERVO 和 WDOG')
            if any(self.snapshot.get('axis_status', [])):
                raise ValueError('控制器轴状态异常')
            if np.any(abs(target-measured) > profile.error) or np.any(abs(demand-measured) > profile.error):
                raise ValueError('起始位姿不一致，请先完成零点/配对姿态校准')
            # Verify the controller configuration for which the profile was made.
            expected = finite(profile.payload['controller_units'], (7,), 'controller units')
            if np.any(expected <= 0):
                raise ValueError('控制器 UNITS 必须为正')
            if profile.payload.get('endpoint') != self.endpoint or not np.allclose(expected, self.snapshot['units']):
                raise ValueError('控制器地址或 UNITS 与标定配置不一致')
            if np.any(profile.low < self.snapshot['lower']) or np.any(profile.high > self.snapshot['upper']):
                raise ValueError('标定行程超过控制器软限位')
            # The host still limits target increments with profile.rate. An
            # exact match to the speed recorded during calibration is not an
            # additional manual prerequisite for enabling parallel output.
            speeds = finite(self.snapshot['speed'], (7,), 'controller speed')
            if np.any(speeds <= 0):
                raise ValueError('控制器速度无效')
            self.profile = profile
            self.last_target = demand.copy()
            self.expected_demand = demand.copy()
            self.source = None
            self.last_send = now
            self.armed = True
            self.snapshot['status'] = '同步已开启，等待仿真操作'
            self.snapshot['waiting_for_command'] = True
            self.snapshot['target'] = demand.tolist()
            self.snapshot['corrected_target'] = target.tolist()
            self.snapshot['coverage'] = coverage

    def disarm(self, reason='已停止同步'):
        with self.lock:
            self.armed = False
            self.snapshot['status'] = reason

    def close(self):
        self.disarm('断开连接')
        self.shutdown.set()

    def _cancel_owned(self):
        if self.owned_motion:
            errors = []
            for axis in range(7):
                try:
                    self.connection.Cancel(2, axis)
                except Exception as exc:
                    errors.append(str(exc))
            self.owned_motion = False
            if errors:
                raise RuntimeError('停止指令失败：' + '; '.join(errors))

    def _read(self):
        result = {}
        start = self.clock()
        for key, name in (('measured', 'MPOS'), ('demand', 'DPOS'), ('idle', 'IDLE'),
                          ('axis_enabled', 'DRIVE_ENABLE'), ('axis_status', 'AXISSTATUS'),
                          ('axis_type', 'ATYPE'), ('servo', 'SERVO')):
            result[key] = [getattr(self.connection, 'GetAxisParameter_' + name)(i) for i in range(7)]
        result['axis_status'] = [int(v) for v in result['axis_status']]
        result['drive_enabled'] = bool(self.connection.GetSystemParameter_WDOG())
        finite(result['measured'], (7,), 'MPOS')
        finite(result['demand'], (7,), 'DPOS')
        if self.clock()-start > .25:
            raise RuntimeError('轴反馈读取超时（>250 ms）')
        return result

    def _tick(self):
        feedback = self._read()
        with self.lock:
            self.snapshot.update(feedback, time=self.clock(), connected=True)
            if not self.armed:
                self._cancel_owned()
                return
            now = self.clock()
            p = self.profile
            if self.pose_guard is not None:
                self.pose_guard()
            if not analogue_servo_ready(feedback):
                raise RuntimeError('模拟伺服配置、使能或轴状态异常')
            measured = np.asarray(feedback['measured'])
            if np.any(measured < p.low) or np.any(measured > p.high):
                raise RuntimeError('实机反馈超出标定行程')
            if np.any(abs(np.asarray(feedback['demand'])-measured) > p.error):
                raise RuntimeError('实机跟随误差超限')
            if all(feedback['idle']) and self.expected_demand is not None and not np.allclose(
                    feedback['demand'], self.expected_demand, rtol=0,
                    atol=1.5/np.asarray(self.snapshot['units'])):
                raise RuntimeError('目标值被外部改写，停止同步；请暂停其他控制来源')
            if self.source is None:
                self.snapshot['status'] = '同步已开启，等待仿真操作'
                return
            target, coverage = p.following_target(self.source[0])
            self.snapshot['waiting_for_command'] = False
            self.snapshot['corrected_target'] = target.tolist()
            self.snapshot['coverage'] = coverage
            self.snapshot['status'] = ('实机同步中 · 行程限幅' if coverage['travel_limited'] else
                                       '实机同步中 · 外推跟随（未标定）' if coverage['extrapolated'] else '实机同步中')
            if not all(feedback['idle']):
                return
            # No backlog and no accumulated allowance after a long pause.
            dt = min(max(now-self.last_send, 0.), .1)
            # One progress fraction preserves the calibrated multi-axis path.
            # Clipping each axis independently distorts intermediate shapes.
            delta = target-self.last_target
            moving = abs(delta) > 1e-9
            fraction = min(1., float(np.min(p.rate[moving]*dt/abs(delta[moving])))) if moving.any() else 1.
            command = self.last_target + fraction*delta
            if np.allclose(command, self.last_target, rtol=0, atol=1e-6):
                return
            self.owned_motion = True
            for axis, value in enumerate(command):
                self.connection.MoveAbs(float(value), axis)
            self.last_target = command
            self.expected_demand = command.copy()
            self.last_send = now
            self.snapshot['target'] = command.tolist()

    def run(self):
        try:
            self.connection = self.factory(self.endpoint)
            self.connection.OpenConnection()
            # Preserve the real-mode handshake timeout. Tighten the command
            # timeout only AFTER controller discovery/token-table loading.
            setter = getattr(self.connection, 'SetTcpCommandTimeout', None)
            if setter is not None:
                setter(200)
            metadata = {}
            for key, name in (('units', 'UNITS'), ('lower', 'RS_LIMIT'), ('upper', 'FS_LIMIT'), ('speed', 'SPEED')):
                metadata[key] = finite([getattr(self.connection, 'GetAxisParameter_'+name)(i) for i in range(7)], (7,), key).tolist()
            with self.lock:
                self.snapshot.update(metadata, status='已连接，只读监测')
            while not self.shutdown.is_set():
                try:
                    self._tick()
                except Exception as exc:
                    self.disarm(str(exc))
                    self._cancel_owned()
                    raise
                self.shutdown.wait(.05)
        except Exception as exc:
            self.disarm('连接/同步故障：' + str(exc))
        finally:
            try:
                self._cancel_owned()
            except Exception as exc:
                self.disarm(str(exc))
            if self.connection is not None:
                try:
                    self.connection.CloseConnection()
                except Exception:
                    pass
            with self.lock:
                self.snapshot['connected'] = False
                self.armed = False
