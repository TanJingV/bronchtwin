"""Prescribed rigid respiratory motion; not a tissue deformation model.

Two lung-only joints carry analytic position AND velocity into collision
solving. Robot coordinates/velocities are never overwritten. Navigation uses
the same simulation clock as robot dynamics. Wall-clock playback is an
explicit presentation-only mode; retries retain a deterministic mapping.
"""
import math
import time
import mujoco
import numpy as np


class LungBreathing:
    JOINTS = ('lung_breath_translation', 'lung_breath_rotation')

    def __init__(self, model, data):
        self.model, self.data = model, data
        joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.JOINTS]
        self.available = all(j >= 0 for j in joints)
        self.qpos = np.array([model.jnt_qposadr[j] for j in joints], dtype=int) if self.available else []
        self.dofs = np.array([model.jnt_dofadr[j] for j in joints], dtype=int) if self.available else []
        self.enabled, self.rate_bpm = True, 15.
        self.amplitude_mm, self.sway_deg = 4., 1.
        self.time_mode = 'simulation'
        self.reset()

    def reset(self):
        self._wall_previous = None
        self._clock_sim = float(self.data.time)
        self._clock_breath = float(self.data.time)
        self._clock_rate = 1.
        self._wall_target = float(self.data.time)
        self.epoch = float(self.data.time)
        self.phase0 = 0.
        self.transition_start = self.epoch - 1.
        self.target = self._target()
        self.previous = self.target.copy()
        self.apply()

    def breathing_time(self):
        return self._clock_breath + (float(self.data.time)-self._clock_sim)*self._clock_rate

    def set_time_mode(self, mode):
        if mode not in ('simulation', 'wall'):
            raise ValueError('Unknown respiratory time mode')
        if mode == self.time_mode:
            return
        current = self.breathing_time()
        self._clock_sim = float(self.data.time)
        self._clock_breath = current
        self._clock_rate = 1.
        self._wall_previous = None
        self._wall_target = current
        self.time_mode = mode

    def metadata(self):
        return dict(time_mode=self.time_mode, enabled=self.enabled, rate_bpm=self.rate_bpm,
                    amplitude_mm=self.amplitude_mm, sway_deg=self.sway_deg,
                    breathing_time_s=self.breathing_time(), simulation_time_s=float(self.data.time),
                    clock_rate=self._clock_rate,
                    physically_synchronized=self.time_mode == 'simulation')

    def begin_wall_frame(self, simulated_duration, *, wall_time=None, paused=False):
        """Freeze a clock mapping for an entire transaction, including retries.

        Only called at the outer desktop frame boundary, never while solving
        or restoring a trial. Long interruptions resume without catching up
        missing cycles in a single physical step.
        """
        if self.time_mode != 'wall':
            return
        now = time.perf_counter() if wall_time is None else float(wall_time)
        current = self.breathing_time()
        if self._wall_previous is None or paused or now-self._wall_previous > .5:
            self._wall_target = current
        else:
            self._wall_target += max(0., now-self._wall_previous)
        self._wall_previous = now
        self._clock_sim = float(self.data.time)
        self._clock_breath = current
        self._clock_rate = max(0., self._wall_target-current)/max(float(simulated_duration), 1e-9)

    def _target(self):
        return np.array([self.amplitude_mm / 1000., math.radians(self.sway_deg)]) * self.enabled

    def _envelope(self, time):
        u = float(np.clip(time-self.transition_start, 0., 1.))
        blend = u*u*(3.-2.*u)
        derivative = 6.*u*(1.-u)
        return (self.previous+(self.target-self.previous)*blend,
                (self.target-self.previous)*derivative)

    def configure(self, *, enabled, rate_bpm, amplitude_mm, sway_deg):
        values = np.array([rate_bpm, amplitude_mm, sway_deg], dtype=float)
        if not np.isfinite(values).all() or not (2 <= rate_bpm <= 40 and 0 <= amplitude_mm <= 15 and 0 <= sway_deg <= 5):
            raise ValueError('呼吸频率范围 2–40 次/分，位移 0–15 mm，摆动 0–5°。')
        time = self.breathing_time()
        self.previous = self._envelope(time)[0]
        self.phase0 += 2.*math.pi*self.rate_bpm/60.*(time-self.epoch)
        self.epoch, self.transition_start = time, time
        self.enabled, self.rate_bpm = bool(enabled), float(rate_bpm)
        self.amplitude_mm, self.sway_deg = float(amplitude_mm), float(sway_deg)
        self.target = self._target()

    def apply(self):
        if not self.available:
            return
        time = self.breathing_time()
        omega = 2.*math.pi*self.rate_bpm/60.
        phase = self.phase0 + omega*(time-self.epoch)
        amplitude, amplitude_rate = self._envelope(time)
        wave, wave_rate = .5*(1.-math.cos(phase)), .5*omega*math.sin(phase)
        self.data.qpos[self.qpos] = amplitude*wave
        # MuJoCo velocities are derivatives w.r.t. physical simulation time.
        self.data.qvel[self.dofs] = (amplitude*wave_rate + amplitude_rate*wave)*self._clock_rate
        self.data.qacc_warmstart[self.dofs] = 0.
