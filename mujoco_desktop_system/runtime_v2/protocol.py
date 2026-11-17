"""Pickle-safe messages shared by UI, evaluation and simulation workers."""
from dataclasses import dataclass, field
import math
from typing import Any


@dataclass(frozen=True)
class Command:
    kind: str
    source: str
    sequence: int
    generation: int
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RuntimeConfig:
    backend_factory: str = "mujoco_desktop_system.runtime_v2.backends:MujocoBackend"
    backend_options: dict[str, Any] = field(default_factory=dict)
    control_period_s: float = .004
    snapshot_hz: float = 30.
    realtime: bool = True
    realtime_factor: float = 1.
    record_path: str | None = None

    def validate(self):
        for name in ("control_period_s", "snapshot_hz", "realtime_factor"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not 1 <= self.snapshot_hz <= 240:
            raise ValueError("snapshot_hz must be between 1 and 240")
        if ":" not in self.backend_factory:
            raise ValueError("backend_factory must be module:callable")


class RejectedCommand(ValueError):
    """A command was rejected without changing the physical state."""
