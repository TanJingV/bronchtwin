"""Blender-side input and image transport; never performs robot control math."""
from collections import deque
import json
import os
from pathlib import Path
import socket
import sys
import time

MOTION_KEYS = frozenset(('W', 'A', 'S', 'D', 'I', 'J', 'K', 'L',
                         'UP_ARROW', 'DOWN_ARROW'))


class KeyboardBridge:
    """Send input transitions reliably; the original compass owns the mapping."""
    def __init__(self):
        self.session = os.environ.get('BRONCHTWIN_SESSION_ID') or os.environ['BRONCHTWIN_SESSION']
        self.address = ('127.0.0.1', int(os.environ['BRONCHTWIN_INPUT_PORT']))
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.keys = set()
        self.sequence = 0
        self.pending = deque()
        self.current = {'session': self.session, 'seq': 0, 'keys': []}
        self.last_send = 0.0
        self.closed = False

    def changed(self, event=None):
        self.sequence += 1
        packet = dict(session=self.session, seq=self.sequence, keys=sorted(self.keys))
        if event:
            packet['event'] = event
        # Keep events reliable, coalesce unsent redundant key transitions.
        if len(self.pending) > 32 and 'event' not in self.pending[-1]:
            self.pending.pop()
        self.pending.append(packet)
        self.last_send = 0.0

    def key(self, name, pressed):
        before = set(self.keys)
        if pressed:
            self.keys.add(name)
        else:
            self.keys.discard(name)
        if self.keys != before:
            self.changed()

    def action(self, name):
        self.keys.clear()
        self.pending = deque(p for p in self.pending if 'event' in p)
        self.changed(name)

    def send_control(self, action, **values):
        """The native panel sends targets to the same platform controller."""
        control = dict(action=action, **values)
        # A drag sends absolute vectors. Keep its newest sample, and never let
        # queued pressed samples replay after its release or a stop/reset.
        if action in ('stop', 'center', 'reset', 'release'):
            self.keys.clear()
            self.pending.clear()
        elif action in ('compass', 'feed'):
            self.pending = deque(p for p in self.pending if not (
                (p.get('control') or {}).get('action') == action and
                (p.get('control') or {}).get('index') == values.get('index')))
        self.sequence += 1
        self.pending.append(dict(session=self.session, seq=self.sequence,
                                 keys=sorted(self.keys), control=control))
        self.last_send = 0.

    def release(self):
        self.send_control('release')

    def pulse(self, echo=None):
        if self.closed:
            return
        ack = int((echo or {}).get('keyboard_ack_seq', -1))
        while self.pending and self.pending[0]['seq'] <= ack:
            self.current = self.pending.popleft()
            self.current = {k: v for k, v in self.current.items() if k not in ('event', 'control')}
        now = time.perf_counter()
        if now - self.last_send < .05:
            return
        packet = self.pending[0] if self.pending else self.current
        self.socket.sendto(json.dumps(packet).encode('utf-8'), self.address)
        self.last_send = now

    def close(self):
        if self.closed:
            return
        # The receiver also expires held keys if this final datagram is lost.
        self.sequence += 1
        packet = dict(session=self.session, seq=self.sequence, keys=[])
        try:
            self.socket.sendto(json.dumps(packet).encode('utf-8'), self.address)
        finally:
            self.socket.close()
            self.closed = True


class FrameExporter:
    """Publish the tip view; render an overview copy only for its consumers."""
    def __init__(self):
        import bpy
        import gpu
        project = str(Path(__file__).resolve().parents[1])
        if project not in sys.path:
            sys.path.insert(0, project)
        from integration.frame_channel import FRAME_SIZES, FrameWriter
        self.period = 1.0 / max(1.0, min(60.0, float(os.environ.get('BRONCHTWIN_FRAME_HZ', '60'))))
        self.overview_period = 1.0 / max(1.0, min(60.0, float(
            os.environ.get('BRONCHTWIN_OVERVIEW_HZ', '15'))))
        self.channels = {}
        for side, variable in (('tip', 'BRONCHTWIN_TIP_SHM'), ('overview', 'BRONCHTWIN_OVERVIEW_SHM')):
            if os.environ.get(variable):
                default_w, default_h = FRAME_SIZES[side]
                width = int(os.environ.get(f'BRONCHTWIN_{side.upper()}_WIDTH', default_w))
                height = int(os.environ.get(f'BRONCHTWIN_{side.upper()}_HEIGHT', default_h))
                self.channels[side] = (FrameWriter(os.environ[variable], width, height),
                                       gpu.types.GPUOffScreen(width, height, format='RGBA8'))
        # The native Blender camera frame and the exported tip share one sensor
        # aspect. The square view matches the workbench's virtual camera.
        if 'tip' in self.channels:
            writer, _ = self.channels['tip']
            render = bpy.context.scene.render
            render.resolution_x, render.resolution_y = writer.width, writer.height
            render.resolution_percentage = 100
            render.pixel_aspect_x = render.pixel_aspect_y = 1.0
        self.last_time = {side: 0. for side in self.channels}
        self.last_frame = {side: None for side in self.channels}
        self.last_generation = {side: None for side in self.channels}
        self.error_time = 0.0
        self.metrics = {side: dict(count=0, draw_s=0., read_s=0., copy_s=0.)
                        for side in self.channels}
        self.gpu_info = dict(renderer=gpu.platform.renderer_get(),
                             vendor=gpu.platform.vendor_get(),
                             version=gpu.platform.version_get())

    def capture(self, context, state, tip_camera, tip_area, overview_area):
        import bpy
        import gpu
        import numpy as np
        now = time.perf_counter()
        stamp = (float(state['sim_time']), int(state['frame']))
        if not state.get('_received_ns'):
            return
        echo = state.get('echo') or {}
        generation = echo.get('generation', 0)
        requested_overview = bool(echo.get('capture_overview'))
        due = [side for side in self.channels
               if stamp != self.last_frame[side]
               and now-self.last_time[side] >= (self.period if side == 'tip' else self.overview_period)
               and (side == 'tip' or requested_overview
                    or self.last_generation[side] != generation)]
        if not due:
            return
        context.view_layer.update()
        for side in due:
            writer, buffer = self.channels[side]
            width, height = writer.width, writer.height
            area = tip_area if side == 'tip' else overview_area
            if area is None or area.type != 'VIEW_3D':
                continue
            region = next((r for r in area.regions if r.type == 'WINDOW'), None)
            if region is None:
                continue
            space = area.spaces.active
            if side == 'tip':
                view = tip_camera.matrix_world.inverted()
                projection = tip_camera.calc_matrix_camera(context.evaluated_depsgraph_get(),
                    x=width, y=height)
            else:
                space.region_3d.update()
                view = space.region_3d.view_matrix.copy()
                projection = space.region_3d.window_matrix.copy()
            with context.temp_override(area=area, region=region):
                began = time.perf_counter()
                state['_offscreen_capture'] = True
                try:
                    buffer.draw_view3d(context.scene, context.view_layer, space, region,
                        view, projection, do_color_management=True, draw_background=True)
                finally:
                    state['_offscreen_capture'] = False
                drawn = time.perf_counter()
                with buffer.bind():
                    raw = gpu.state.active_framebuffer_get().read_color(
                        0, 0, width, height, 4, 0, 'UBYTE')
                    read = time.perf_counter()
                    rgba = np.asarray(raw, dtype=np.uint8).reshape(height, width, 4)
                    rgb = np.ascontiguousarray(rgba[::-1, :, :3])
            world = view.inverted()
            writer.write(rgb, stamp[0], stamp[1], tuple(world.translation), tuple(world.to_quaternion()))
            metrics = self.metrics[side]
            metrics['count'] += 1
            metrics['draw_s'] += drawn-began
            metrics['read_s'] += read-drawn
            metrics['copy_s'] += time.perf_counter()-read
            self.last_frame[side] = stamp
            self.last_generation[side] = generation
            self.last_time[side] = now

    def report(self):
        directory = Path(os.environ['BRONCHTWIN_SCENE_DIR'])
        try:
            (directory/'render_metrics.json').write_text(
                json.dumps(dict(self.metrics, gpu=self.gpu_info,
                    frame_sizes={side:[writer.width, writer.height]
                                 for side,(writer,_) in self.channels.items()})), encoding='utf-8')
        except OSError:
            pass  # Diagnostics must not stop a running viewer.

    def close(self):
        self.report()
        for writer, buffer in self.channels.values():
            try:
                buffer.free()
            finally:
                writer.close()
        self.channels.clear()
