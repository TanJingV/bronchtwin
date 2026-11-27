"""The only process allowed to own mutable model, data and controller state."""
import importlib
import os
import queue
import time
import traceback

from .protocol import RejectedCommand
from .recording import AsyncRecorder


def load_factory(spec):
    module, name = spec.split(":", 1)
    value = importlib.import_module(module)
    for part in name.split("."):
        value = getattr(value, part)
    return value


class Session:
    """Command state machine; only called at control-period boundaries."""
    def __init__(self, backend):
        self.backend = backend
        self.mode = "stopped"
        self.resume_mode = "manual"
        self.generation = 0
        self.revision = 0
        self.last_sequences = {}
        self.closed = False

    def apply(self, command):
        if not command.source or command.sequence < 1:
            raise RejectedCommand("invalid_source_or_sequence")
        if command.sequence <= self.last_sequences.get(command.source, 0):
            raise RejectedCommand("out_of_order_sequence")
        self.last_sequences[command.source] = command.sequence
        if command.generation != self.generation:
            raise RejectedCommand("stale_generation")
        kind, payload = command.kind, command.payload
        result = {}
        if kind == "manual":
            # Validation completes before mode/generation changes.
            self.backend.set_manual(payload)
            if self.mode != "manual":
                self.generation += 1
            self.mode = "manual"
        elif kind == "start_auto":
            self.backend.start_auto(payload)
            self.generation += 1
            self.mode = "auto"
        elif kind == "stop":
            self.backend.hold()
            self.mode = "stopped"
            self.generation += 1
        elif kind == "pause":
            if self.mode not in ("manual", "auto"):
                raise RejectedCommand("not_running")
            self.resume_mode = self.mode
            self.mode = "paused"
        elif kind == "resume":
            if self.mode != "paused":
                raise RejectedCommand("not_paused")
            self.mode = self.resume_mode
        elif kind == "reset":
            if payload:
                reset_options = getattr(self.backend, 'reset_with_options', None)
                if reset_options is None:
                    raise RejectedCommand('reset_options_not_supported')
                reset_options(payload)
            else:
                self.backend.reset()
            self.mode = "stopped"
            self.generation += 1
        elif kind == "parameters":
            requested = payload.get("revision")
            if not isinstance(requested, int) or requested <= self.revision:
                raise RejectedCommand("stale_parameter_revision")
            # Backend must validate all values before applying any mutation.
            self.backend.set_parameters(payload.get("values", {}))
            self.revision = requested
        elif kind == "checkpoint":
            result["checkpoint"] = self.backend.checkpoint()
        elif kind == "restore":
            if self.mode not in ("paused", "stopped", "failed"):
                raise RejectedCommand("restore_requires_stopped_session")
            self.backend.restore(payload["checkpoint"])
            self.mode = "stopped"
            self.generation += 1
        elif kind == "shutdown":
            self.backend.hold()
            self.mode = "stopped"
            self.closed = True
        else:
            raise RejectedCommand("unknown_command")
        return result


def worker_main(config, command_queue, events, snapshots):
    backend = recorder = None
    started = time.monotonic()
    last_snapshot = 0.
    try:
        config.validate()
        backend = load_factory(config.backend_factory)(config.backend_options, config.control_period_s)
        session = Session(backend)
        recorder = AsyncRecorder(config.record_path) if config.record_path else None

        def publish_event(item):
            item.update(worker_pid=os.getpid(), wall_elapsed_s=time.monotonic()-started)
            events.put_nowait(item)
            if recorder:
                recorder.submit(item)

        def snapshot():
            item = dict(kind="snapshot", worker_pid=os.getpid(), generation=session.generation,
                        mode=session.mode, parameter_revision=session.revision,
                        wall_elapsed_s=time.monotonic()-started, state=backend.observe())
            if recorder:
                item["recording"] = dict(dropped=recorder.dropped, error=recorder.error)
                recorder.submit(item)
            # Rendering is lossy by design. A slow or closed GUI cannot block stepping.
            try:
                snapshots.put_nowait(item)
            except queue.Full:
                try:
                    snapshots.get_nowait()
                except queue.Empty:
                    pass
                try:
                    snapshots.put_nowait(item)
                except queue.Full:
                    pass

        publish_event(dict(kind="ready", generation=0, mode=session.mode, metadata=backend.metadata()))
        snapshot()
        deadline = time.monotonic()
        while not session.closed:
            processed = False
            # Bound queue draining so a flood of UI commands cannot starve physics.
            for _ in range(64):
                try:
                    command = command_queue.get_nowait()
                except queue.Empty:
                    break
                processed = True
                try:
                    result = session.apply(command)
                    publish_event(dict(kind="ack", source=command.source, sequence=command.sequence,
                                       generation=session.generation, mode=session.mode,
                                       parameter_revision=session.revision, accepted=True, **result))
                except (RejectedCommand, ValueError, KeyError) as exc:
                    publish_event(dict(kind="ack", source=command.source, sequence=command.sequence,
                                       generation=session.generation, mode=session.mode,
                                       parameter_revision=session.revision, accepted=False, reason=str(exc)))
                if session.closed:
                    break
            if session.closed:
                break
            if session.mode in ("manual", "auto"):
                try:
                    outcome = backend.advance(session.mode)
                    if outcome:
                        backend.hold()
                        session.mode = "completed" if outcome.get("reached") else "failed"
                        session.generation += 1
                        publish_event(dict(kind="navigation_finished", generation=session.generation,
                                           mode=session.mode, outcome=outcome))
                except Exception as exc:
                    backend.hold()
                    session.mode = "failed"
                    session.generation += 1
                    publish_event(dict(kind="fault", generation=session.generation, mode="failed",
                                       error=repr(exc), traceback=traceback.format_exc()))
                if config.realtime:
                    # The original workbench refines/expands numerical steps
                    # while preserving its control-frame duration. Pace the
                    # time actually accepted by physics, not a fixed old dt.
                    advanced = getattr(backend, 'last_advance_sim_s', config.control_period_s)
                    if advanced > 0:
                        deadline += advanced/config.realtime_factor
                    else:
                        deadline = time.monotonic()
                    delay = deadline-time.monotonic()
                    if delay > 0:
                        time.sleep(min(delay, .02))
                    else:
                        # Keep all physics steps; do not build a wall-clock catch-up burst.
                        deadline = time.monotonic()
                        if advanced <= 0:
                            time.sleep(.001)
            else:
                deadline = time.monotonic()
                time.sleep(.002)
            now = time.monotonic()
            if (processed or now-last_snapshot >= 1/config.snapshot_hz
                    or (session.mode == 'manual' and getattr(backend, 'navigation_feedback_due', False))):
                snapshot()
                last_snapshot = now
        snapshot()
        publish_event(dict(kind="closed", generation=session.generation, mode="stopped"))
    except Exception as exc:
        events.put_nowait(dict(kind="fatal", worker_pid=os.getpid(), error=repr(exc), traceback=traceback.format_exc()))
    finally:
        if backend:
            backend.close()
        if recorder:
            recorder.close()
        events.close()
        # Snapshot frames are disposable; flushing them must not stall process exit.
        snapshots.cancel_join_thread()
