"""Bounded wall-clock pacing without changing physical/control timesteps."""
import time


class SimulationPacer:
    def __init__(self, max_backlog_s=.1):
        self.max_backlog_s = float(max_backlog_s)
        self.reset()

    def reset(self):
        self.anchor_wall = self.anchor_sim = self.last_sim = None

    def frame_due(self, simulated_time, now=None):
        now = time.perf_counter() if now is None else float(now)
        simulated_time = float(simulated_time)
        if (self.anchor_wall is None or simulated_time < self.last_sim-1e-12
                or now < self.anchor_wall):
            self.anchor_wall, self.anchor_sim = now, simulated_time
        lead = simulated_time-self.anchor_sim-(now-self.anchor_wall)
        if lead < -self.max_backlog_s:
            # A stall/pause is not permission to replay seconds of old inputs.
            self.anchor_wall, self.anchor_sim = now, simulated_time
            lead = 0.
        self.last_sim = simulated_time
        # A complete control frame may lead wall time by at most one frame.
        return lead <= 1e-12
