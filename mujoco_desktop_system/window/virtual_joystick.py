"""Virtual input for Copley_servo_1 OPERATE_CONTROL / BIGMOTOR_CONTROL.

Inputs are the normalized VR(10:13) coordinates, before motor conversion.
See controller_reference for the unmodified source, including strict sector
boundaries. No simulator feedback or fitted shape matrix belongs in this path.
"""
import math
import numpy as np

from sim_real_sync import TrioSyncWorker, analogue_servo_ready, finite
from real_feed_speed import convert_feed_settings


def joystick_frame(value):
    frame = finite(value, (5,), 'virtual joystick').copy()
    for start in (0, 2):
        length = np.linalg.norm(frame[start:start+2])
        if length > 1:
            frame[start:start+2] /= length
    frame[4] = np.sign(frame[4])
    return frame


def angular_gain_table(gains):
    """Equally spaced compass knots, starting at +X and counterclockwise."""
    gains = np.asarray(gains, float)
    if gains.shape not in ((2,4),(2,8),(2,16)) or not np.isfinite(gains).all():
        raise ValueError('angular bend gains must be finite 2 x 4/8/16 values')
    if np.any(gains < .25) or np.any(gains > 2.):
        raise ValueError('方位幅度补偿无效')
    return gains


def angular_bend_factors(value, gains):
    """Periodic interpolation over the selected azimuth grid for each compass."""
    value = finite(value,(4,),'compass vectors')
    gains = angular_gain_table(gains)
    factors = np.ones(4)
    for section in range(2):
        vector = value[2*section:2*section+2]
        if np.linalg.norm(vector)>1e-12:
            angle = math.atan2(vector[1],vector[0]) % (2*math.pi)
            factor = np.interp(angle,np.linspace(0,2*math.pi,gains.shape[1]+1),np.r_[gains[section],gains[section,0]])
            factors[2*section:2*section+2] = factor
    return factors


def motor_targets(value, model_mode=True):
    """Port of calc_motorpos followed by m*9.2*1.5 and physical axis order.

    model_mode is VR(250) != 0, which adds the original 1.1 multiplier.
    Coordinates already correspond to the real program's normalized x/y;
    physical ADC centering/quantization is not reapplied to digital inputs.
    """
    x1, y1, x2, y2, _ = joystick_frame(value)
    a = math.atan2(y1, x1) % (2*math.pi)
    b = math.atan2(y2, x2) % (2*math.pi)
    t = 1.54 * math.hypot(x1, y1) * 200 / 180 * math.pi
    u = 1.54 * math.hypot(x2, y2) * 200 / 180 * math.pi
    pi, sin, cos, k = math.pi, math.sin, math.cos, 1.1547
    if 0 < a < 2*pi/3:
        p = [t*k*sin(2*pi/3-a), t*k*sin(a), t*cos(a-4*pi/3)]
    elif 2*pi/3 < a < 4*pi/3:
        p = [t*cos(a), t*k*sin(4*pi/3-a), t*k*sin(a-2*pi/3)]
    elif a > 4*pi/3:
        p = [t*k*sin(a-4*pi/3), t*cos(a-2*pi/3), t*k*sin(2*pi-a)]
    else:
        p = [t*k*cos(a), t*k*cos(a-2*pi/3), t*k*cos(a-4*pi/3)]
    proximal_distal = np.array([t*cos(a-pi/3), t*cos(a-pi), t*cos(a-5*pi/3)])
    if pi/3 < b < pi:
        q = [u*k*sin(pi-b), u*k*sin(b-pi/3), u*cos(b-5*pi/3)]
    elif pi < b < 5*pi/3:
        q = [u*cos(b-pi/3), u*k*sin(5*pi/3-b), u*k*sin(b-pi)]
    elif b < pi/3 or b > 5*pi/3:
        q = [u*k*sin(b-5*pi/3), u*cos(b-pi), u*k*sin(pi/3-b)]
    else:
        q = [u*cos(b-pi/3), u*cos(b-pi), u*cos(b-5*pi/3)]
    m = np.r_[p, proximal_distal + 1.6*np.asarray(q)] * 9.2 * 1.5
    return m[[1, 2, 0, 4, 5, 3]] * (1.1 if model_mode else 1.)


class VirtualJoystickWorker(TrioSyncWorker):
    """Send native joystick targets and feed jog edges, owning only our motion.

    Bend targets can be held indefinitely; continuous feed is cancelled if its
    UI heartbeat disappears. No freshness requirement is imposed on enabling.
    Controller speed/acceleration/limits and VR(250) are read, never rewritten.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.feed_direction = 0
        self.force_latched = np.zeros(6, dtype=bool)
        self.force_position = np.zeros(6)
        self.initial_target = np.zeros(7)
        self.zeroing_stage = None
        self.zeroing_deadline = None
        self.feed_reference = None
        self.feed_settings_read_at = -math.inf
        self.visual_observation_time = None
        self.visual_motion_allowed = False
        self.visual_status = ''
        self.visual_native_targets = None
        self.input_status = '虚拟遥杆同步中'
        self.navigation_feed_target = None
        self.last_navigation_feed_target = None
        self.bend_gain = 1.
        self.bend_direction_gains = np.ones((4,2))
        self.bend_angular_gains = np.ones((2,8))
        self.bend_calibrated_input_max = None

    def set_bend_direction_gains(self, gains, calibrated_input_max=None):
        gains = finite(gains, (4,2), 'bend direction gains').copy()
        if np.any(gains <= 0) or np.any(gains > 4):
            raise ValueError('分方向弯曲倍率无效')
        if calibrated_input_max is not None:
            calibrated_input_max = float(finite([calibrated_input_max],(1,),'calibration bound')[0])
            if not 0 < calibrated_input_max <= 1:
                raise ValueError('弯曲标定幅度无效')
        with self.lock:
            if self.armed:
                raise ValueError('请停止同步后更换弯曲标定')
            self.bend_direction_gains = gains
            self.bend_calibrated_input_max = calibrated_input_max
            self.snapshot['bend_direction_gains'] = gains.tolist()

    def compensated_joystick(self, value):
        frame = joystick_frame(value)
        with self.lock:
            factors = angular_bend_factors(frame[:4],self.bend_angular_gains)
            frame[:4] *= self.bend_direction_gains[np.arange(4), (frame[:4] < 0).astype(int)]
            frame[:4] *= factors
        return joystick_frame(frame)

    def set_bend_angular_gains(self, gains):
        gains = angular_gain_table(gains).copy()
        if np.any(gains < .25) or np.any(gains > 2.):
            raise ValueError('方位幅度补偿无效')
        with self.lock:
            if self.armed:
                raise ValueError('请停止同步后更换弯曲标定')
            self.bend_angular_gains = gains
            self.snapshot['bend_angular_gains'] = gains.tolist()

    def set_bend_gain(self, gain):
        gain = float(finite([gain], (1,), 'bend gain')[0])
        if not .5 <= gain <= 1.8:
            raise ValueError('弯曲倍率应在 50%–180% 之间')
        with self.lock:
            if self.armed:
                raise ValueError('请停止同步后调整弯曲倍率')
            self.bend_gain = gain
            self.snapshot['bend_gain'] = gain

    def _read(self):
        feedback = super()._read()
        now = self.clock()
        if now-self.feed_settings_read_at >= .5:
            settings = [getattr(self.connection, 'GetAxisParameter_'+name)(6)
                        for name in ('SPEED', 'UNITS', 'ACCEL', 'DECEL')]
            self.feed_reference = dict(convert_feed_settings(*settings),
                                       speed_native_s=float(settings[0]), read_at=now)
            self.feed_settings_read_at = now
        feedback['feed_reference'] = self.feed_reference
        return feedback

    def publish_joystick(self, value):
        frame = joystick_frame(value)
        with self.lock:
            if self.zeroing_stage is not None:
                return
            self.visual_observation_time = None
            self.visual_native_targets = None
            self.input_status = '虚拟遥杆同步中'
            self.navigation_feed_target = None
            self.source = (frame, self.clock())

    def publish_navigation_joystick(self,value,status,feed_target_native=None):
        with self.lock:
            self.publish_joystick(value)
            self.input_status=str(status)
            self.navigation_feed_target=(None if feed_target_native is None else
                float(finite([feed_target_native],(1,),'navigation guide target')[0]))

    def publish_visual_joystick(self,value,observed_at,motion_allowed,status):
        frame = joystick_frame(value)
        with self.lock:
            if self.zeroing_stage is not None:
                return
            self.source = (frame,self.clock())
            self.visual_observation_time = float(observed_at)
            self.visual_motion_allowed = bool(motion_allowed)
            self.visual_status = str(status)
            self.visual_native_targets = None
            self.navigation_feed_target = None

    def publish_visual_motor_targets(self,targets,feed,observed_at,motion_allowed,status):
        """Absolute bend targets from measured image/axis calibration; one owner."""
        targets=finite(targets,(6,),'visual motor targets').copy()
        frame=joystick_frame([0.,0.,0.,0.,feed])
        with self.lock:
            if self.zeroing_stage is not None:
                return
            self.source=(frame,self.clock())
            self.visual_native_targets=targets
            self.navigation_feed_target=None
            self.visual_observation_time=float(observed_at)
            self.visual_motion_allowed=bool(motion_allowed)
            self.visual_status=str(status)

    def arm_joystick(self, initial=None, feed_position_mm=0.):
        """Request zero on the I/O thread; no initial-pose/input prerequisites.

        Kept arguments are ignored for compatibility with older callers. This
        requests physical MOVEABS(0) on bend axes 0–5 only. The linear guide
        keeps its current position; encoder coordinates are never redefined.
        """
        with self.lock:
            s = self.snapshot
            if not s.get('connected'):
                raise ValueError('机器人尚未连接')
            self.source = None
            self.visual_native_targets = None
            self.initial_target = np.r_[np.zeros(6), s['demand'][6]]
            self.last_target = self.expected_demand = None
            self.feed_direction = 0
            self.force_latched[:] = False
            self.zeroing_stage = 'cancel'
            self.zeroing_deadline = None
            self.armed = True
            s.update(status='同步启动：弯曲电机回零，导轨保持当前位置', waiting_for_command=False,
                     zeroing=True, zeroing_stage='cancel', target=self.initial_target.tolist(), corrected_target=self.initial_target.tolist(),
                     initial_target_native=self.initial_target.tolist(),
                     coverage={'extrapolated': False, 'travel_limited': False, 'applied_fraction': 1.},
                     control_mode='virtual_joystick')

    def disarm(self, reason='已停止同步'):
        with self.lock:
            super().disarm(reason)
            self.zeroing_stage = None
            self.zeroing_deadline = None
            self.source = None
            self.snapshot.update(zeroing=False, zeroing_stage=None)

    def _return_to_zero(self, feedback):
        """Stop existing motion, zero axes 0–5, preserve linear guide position."""
        now = self.clock()
        if self.zeroing_deadline is not None and now > self.zeroing_deadline:
            raise RuntimeError('弯曲电机回零超时，已停止同步')
        if self.zeroing_stage == 'cancel':
            units = finite(self.snapshot['units'], (7,), 'UNITS')
            speed = finite(self.snapshot['speed'], (7,), 'SPEED')
            if not np.allclose(units, [4000]*7) or np.any(speed <= 0):
                raise RuntimeError('控制器单位或速度异常，无法执行回零')
            if np.any(np.asarray(self.snapshot['lower'])[:6] > 0) or np.any(np.asarray(self.snapshot['upper'])[:6] < 0):
                raise RuntimeError('控制器软限位不包含零位')
            distance = np.maximum(abs(np.asarray(feedback['measured'])), abs(np.asarray(feedback['demand'])))
            self.zeroing_deadline = now + max(10., 5.+3.*float(np.max(distance[:6]/speed[:6])))
            self.owned_motion = True
            for axis in range(7):
                self.connection.Cancel(2, axis)
            self.zeroing_stage = 'wait_idle'
        elif self.zeroing_stage == 'wait_idle' and all(feedback['idle']):
            for axis in range(6):
                self.connection.MoveAbs(0., axis)
            self.initial_target = np.r_[np.zeros(6), feedback['demand'][6]]
            self.last_target = self.expected_demand = self.initial_target.copy()
            self.snapshot.update(target=self.initial_target.tolist(), corrected_target=self.initial_target.tolist(),
                                 initial_target_native=self.initial_target.tolist())
            self.zeroing_stage = 'wait_zero'
        elif self.zeroing_stage == 'wait_zero' and all(feedback['idle']):
            if self._unexpected_idle_target(feedback, np.zeros(6)):
                raise RuntimeError('回零目标被其他控制来源改写，已停止同步')
            # This is completion feedback, never an enable prerequisite. Small
            # analogue-servo following error must not keep zeroing alive forever.
            if np.all(abs(np.asarray(feedback['measured'])[:6]) <= .2):
                self.zeroing_stage = None
                self.zeroing_deadline = None
                self.source = None
                self.snapshot.update(zeroing=False, waiting_for_command=True,
                                     status='弯曲电机回零完成，同步已开启；导轨位置保留')
        self.snapshot['zeroing_stage'] = self.zeroing_stage

    def _unexpected_idle_target(self, feedback, expected):
        # MPOS/DPOS/IDLE are separate SDK reads. An axis may finish between
        # reading its DPOS and IDLE. Confirm mismatches before declaring another
        # control source has overwritten the endpoint.
        suspicious = np.asarray(feedback['idle'][:6], dtype=bool) & (
            abs(np.asarray(feedback['demand'])[:6]-np.asarray(expected)[:6]) > 1.5/4000)
        for axis in np.flatnonzero(suspicious):
            actual = finite([self.connection.GetAxisParameter_DPOS(int(axis))], (1,), 'DPOS')[0]
            if (self.connection.GetAxisParameter_IDLE(int(axis)) and
                    abs(actual-expected[axis]) > 1.5/4000):
                return True
        return False

    def _cancel_owned(self):
        super()._cancel_owned()
        self.feed_direction = 0
        self.last_navigation_feed_target = None

    def _tick(self):
        feedback = self._read()
        with self.lock:
            self.snapshot.update(feedback, connected=True, time=self.clock())
            if not self.armed:
                self._cancel_owned()
                return
            if not analogue_servo_ready(feedback):
                raise RuntimeError('模拟伺服配置、使能或轴状态异常')
            if self.pose_guard is not None:
                self.pose_guard()
            if self.zeroing_stage is not None:
                self._return_to_zero(feedback)
                return
            if self.source is None:
                return
            measured = np.asarray(feedback['measured'])
            if np.any(measured < self.snapshot['lower']) or np.any(measured > self.snapshot['upper']):
                raise RuntimeError('实机位置超过控制器行程')
            frame, source_time = self.source
            now = self.clock()
            if self.visual_observation_time is not None:
                age = now-self.visual_observation_time
                if not self.visual_motion_allowed or not 0. <= age <= .3:
                    self._cancel_owned()
                    self.last_target = self.expected_demand = None
                    self.snapshot.update(status=self.visual_status if not self.visual_motion_allowed else '视觉反馈过期，运动已停止',
                                         control_mode='visual_imitation',feed_direction=0)
                    return
            # Digital IN(0)/IN(1): equal states stop; opposite states jog.
            direction = int(frame[4]) if now-source_time <= .5 else 0
            navigation_target=self.navigation_feed_target
            if navigation_target is not None:
                if not self.snapshot['lower'][6]<=navigation_target<=self.snapshot['upper'][6]:
                    raise RuntimeError('自动导航进给目标超过控制器行程')
                if direction:
                    if self.feed_direction and self.last_navigation_feed_target is None:
                        self.connection.Cancel(2,6)
                    if (self.last_navigation_feed_target is None or
                            abs(navigation_target-self.last_navigation_feed_target)>1e-6):
                        self.owned_motion=True
                        self.connection.MoveModify(navigation_target,6)
                        self.last_navigation_feed_target=navigation_target
                    self.feed_direction=direction
                elif self.feed_direction:
                    self.connection.Cancel(2,6)
                    self.feed_direction=0; self.last_navigation_feed_target=None
            elif self.last_navigation_feed_target is not None:
                self.connection.Cancel(2,6)
                self.feed_direction=0; self.last_navigation_feed_target=None
            if navigation_target is None and direction != self.feed_direction:
                if self.feed_direction:
                    self.connection.Cancel(2, 6)
                    self.feed_direction = 0
                # Wait for the deceleration to finish before a reversal.
                if direction and feedback['idle'][6]:
                    self.owned_motion = True
                    # UI +feed means insertion. The installed feed motor's
                    # mechanical direction is opposite the Trio native sign.
                    (self.connection.Reverse if direction > 0 else self.connection.Forward)(6)
                    self.feed_direction = direction
            mode = finite([self.connection.GetVrValue(250)], (1,), 'VR(250)')[0]
            model_mode = mode != 0
            compensated = self.compensated_joystick(frame)
            target = (self.visual_native_targets.copy() if self.visual_native_targets is not None
                      else self.initial_target[:6] + self.bend_gain * motor_targets(compensated, model_mode))
            demand = np.asarray(feedback['demand'])
            if not model_mode:
                forces = finite([self.connection.GetVrValue(i) for i in (451, 459, 461, 455, 457, 453)], (6,), 'force VR')
                for axis in range(6):
                    if forces[axis] <= -15000 and not self.force_latched[axis]:
                        self.force_position[axis] = self.connection.GetAxisParameter_ENDMOVE(axis)
                        self.force_latched[axis] = True
                    if self.force_latched[axis]:
                        target[axis] = min(target[axis], self.force_position[axis])
            clipped = np.clip(target, self.snapshot['lower'][:6], self.snapshot['upper'][:6])
            limited = not np.allclose(clipped, target)
            self.snapshot.update(waiting_for_command=False, joystick=frame.tolist(),
                compensated_joystick=compensated.tolist(),
                control_mode='visual_imitation' if self.visual_observation_time is not None else 'virtual_joystick',
                model_mode=bool(model_mode), feed_direction=self.feed_direction,
                corrected_target=np.r_[clipped, demand[6]].tolist(),
                coverage={'extrapolated': bool(self.bend_calibrated_input_max is not None and
                          max(np.linalg.norm(frame[:2]), np.linalg.norm(frame[2:4])) > self.bend_calibrated_input_max+1e-12),
                          'travel_limited': limited, 'applied_fraction': 1.},
                status=(self.visual_status if self.visual_observation_time is not None else self.input_status) + (' · 控制器行程限幅' if limited else '') +
                       (' · 进给输入暂停，已停止进给' if frame[4] and not direction else ''))
            # DPOS is the current trajectory demand, not the final target while
            # an axis is moving. Check ownership only on axes already idle.
            if self.expected_demand is not None and self._unexpected_idle_target(feedback, self.expected_demand):
                raise RuntimeError('目标值被其他控制来源改写，停止同步')
            if self.last_target is None or not np.allclose(clipped, self.last_target[:6], rtol=0, atol=1e-6):
                self.owned_motion = True
                for axis, value in enumerate(clipped):
                    if self.visual_native_targets is not None:
                        previous = demand if self.last_target is None else self.last_target
                        if abs(value-previous[axis])<=1e-6:
                            continue
                    # SDK MOVEMODIFY replaces the endpoint of a single-axis
                    # linear move, including while it runs. MOVEABS would queue
                    # behind the old endpoint; waiting for IDLE blocks steering.
                    self.connection.MoveModify(float(value), axis)
                self.last_target = np.r_[clipped, demand[6]]
                self.expected_demand = self.last_target.copy()
                self.snapshot['target'] = self.last_target.tolist()
                self.snapshot['last_command_time'] = now
                self.snapshot['command_count'] = self.snapshot.get('command_count', 0) + 1
