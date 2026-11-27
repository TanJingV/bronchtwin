"""One managed Blender viewer for the existing V1 physics worker."""
import atexit
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import time
import uuid
import weakref
import cv2
import numpy as np
from .frame_channel import FRAME_SIZES, FrameReader

ROOT = Path(__file__).resolve().parents[1]


def load_helper(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BlenderSession:
    def __init__(self, simulator):
        self.sim = simulator
        self.native_controls = os.environ.get('BRONCHTWIN_NATIVE_CONTROLS', '1') != '0'
        self.session_id = uuid.uuid4().hex
        self.directory = ROOT/'data/blender_sessions'/self.session_id
        self.directory.mkdir(parents=True)
        self.inputs = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.inputs.bind(('127.0.0.1',0)); self.inputs.setblocking(False)
        self.sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as reserve:
            reserve.bind(('127.0.0.1',0))
            self.state_port = reserve.getsockname()[1]
        sizes = dict(FRAME_SIZES)
        self.frames = {key:FrameReader('bronchtwin_'+self.session_id+'_'+key,
                                      width=width, height=height, create=True)
                       for key, (width, height) in sizes.items()}
        self.process = None
        self.log = None
        self.closed = False
        self.last_publish = 0.
        self.frame = 0
        self_ref = weakref.ref(self)
        atexit.register(lambda: (s := self_ref()) is not None and s.close())
        from . import processes
        self.launcher = processes
        try:
            self.packet_helper = load_helper('twin_packet_'+self.session_id,ROOT/'blender_live/scene_export.py')
            self.packet_helper.CACHE_DIR = self.directory/'cache'
            self.packet_helper.MANIFEST_PATH = self.directory/'scene_manifest.json'
            self.manifest = self.packet_helper.build_manifest(simulator.model,simulator.data)
            self._ensure_packet_cache()
        except Exception:
            self.close()
            raise

    def _ensure_packet_cache(self):
        sim = self.sim
        m = sim.model
        self._slider_qpos_adr = (
            int(m.jnt_qposadr[sim.slider_joint_id])
            if hasattr(sim, 'slider_joint_id')
            else int(m.joint('slid_M').qposadr[0])
        )
        self._tip_site_id = int(self.manifest['tip_site_id'])
        self._tube_gids = np.asarray([g['geom_id'] for g in self.manifest['tube_geoms']], dtype=np.intp)
        self._actuator_ids = np.asarray(
            [m.actuator(n).id for n in ('act_slid_M', 'act_t1', 'act_t2', 'act_t3', 'act_t4', 'act_t5', 'act_t6')],
            dtype=np.intp,
        )
        self._tendon_force_ids = self._actuator_ids[1:]

    @property
    def is_running(self):
        return self.process is not None and self.process.poll() is None

    def start(self):
        if self.process is not None: return
        blender = self.launcher.find_blender()
        env = self.launcher.child_environment()
        env.update(BRONCHTWIN_EXTERNAL='1', BRONCHTWIN_SESSION_ID=self.session_id,
                   BRONCHTWIN_NATIVE_CONTROLS='1' if self.native_controls else '0',
                   BRONCHTWIN_SCENE_DIR=str(self.directory),
                   BRONCHTWIN_STATE_PORT=str(self.state_port),
                   BRONCHTWIN_INPUT_PORT=str(self.inputs.getsockname()[1]),
                   BRONCHTWIN_TIP_SHM=self.frames['tip'].memory.name,
                   BRONCHTWIN_OVERVIEW_SHM=self.frames['overview'].memory.name,
                   BRONCHTWIN_FRAME_HZ=env.get('BRONCHTWIN_FRAME_HZ','60'))
        for side, reader in self.frames.items():
            env[f'BRONCHTWIN_{side.upper()}_WIDTH'] = str(reader.width)
            env[f'BRONCHTWIN_{side.upper()}_HEIGHT'] = str(reader.height)
        self.log = (self.directory/'blender.log').open('w',encoding='utf-8')
        self.process = subprocess.Popen([str(blender),'--factory-startup','--python-exit-code','10',
            '--python',str(ROOT/'blender_live/blender_app.py')], cwd=ROOT/'blender_live',env=env,
            stdout=self.log,stderr=subprocess.STDOUT,creationflags=self.launcher.CREATE_NO_WINDOW)

    def poll_inputs(self):
        result=[]
        while not self.closed:
            try: raw,_ = self.inputs.recvfrom(4096)
            except BlockingIOError: break
            try:
                item=json.loads(raw)
                if isinstance(item,dict) and item.get('session')==self.session_id:
                    result.append(item)
            except (ValueError,UnicodeDecodeError): pass
        return result

    def publish(self,keyboard_ack_seq=0):
        if self.closed: return
        if not hasattr(self, '_slider_qpos_adr'):
            self._ensure_packet_cache()
        sim=self.sim; m,d=sim.model,sim.data; p=sim.physics_panel
        snapshot=getattr(sim,'worker_snapshot',None) or {}
        state=snapshot.get('state',{})
        segments=p.segments
        echo=dict(compass_vectors=[np.asarray(s['ctrl_vec']).tolist() for s in segments],
                  prox_bend_deg=float(segments[0].get('bend_cmd_deg',0)),
                  prox_dir_deg=float(segments[0].get('direction_deg',0)),
                  dist_bend_deg=float(segments[1].get('bend_cmd_deg',0)),
                  dist_dir_deg=float(segments[1].get('direction_deg',0)),
                  keyboard_ack_seq=int(keyboard_ack_seq),mode='compass',
                  capture_overview=bool(getattr(sim, 'viewer_recording_enabled', False)),
                  generation=snapshot.get('generation',0))
        if getattr(self, 'native_controls', False):
            echo.update(motor_command_values=[float(x) for x in sim.get_motor_command_values()],
                        bend_actual_deg=[float(s.get('real_angle', 0.)) for s in segments],
                        bend_target_deg=[float(s.get('bend_cmd_deg', 0.)) for s in segments],
                        hold=bool(p.virtual_hold), input_mode=p.input_mode,
                        passive_debug_locked=bool(p.passive_debug_locked),
                        lung_model_enabled=bool(p.lung_model_enabled),
                        lung_collision_enabled=bool(sim.lung_collision_enabled()),
                        controls_available=bool(not sim._runtime_failed and p.input_mode == 'ui'
                                                and p.auto_action is None and not p.sync_zeroing))
        self.frame+=1
        distance = state.get('min_contact_dist')
        dist = float(distance) if distance is not None else 9.999
        if not math.isfinite(dist): dist=9.999
        header=struct.pack('<8d',float(d.time),float(getattr(sim,'realtime_factor',0) or 0),
            state.get('ncon',0),self.frame,1. if state.get('failure') else 0.,
            float(d.qpos[self._slider_qpos_adr]),float(p.slider_val)*.577,dist)
        gids=self._tube_gids
        parts=(d.xpos,d.xquat,d.site_xpos[self._tip_site_id],d.ctrl[self._actuator_ids],d.ten_length[:6],
               d.actuator_force[self._tendon_force_ids],d.geom_xpos[gids],d.geom_xmat[gids].reshape(-1,3,3)[:,:,2])
        packet=header+b''.join(np.asarray(x,np.float32).tobytes() for x in parts)+json.dumps(echo).encode()
        self.sender.sendto(packet,('127.0.0.1',self.state_port))

    def poll_images(self):
        images={}
        capture_overview = bool(getattr(self.sim, 'viewer_recording_enabled', False))
        for name,reader in self.frames.items():
            if name == 'overview' and not capture_overview:
                continue
            item=reader.read()
            if item is not None:
                rgb=item.pop('rgb')
                item['session_id']=self.session_id
                images[name]=(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),item)
        return images

    def close(self):
        if self.closed: return
        self.closed=True
        self.launcher.stop_owned_process(self.process)
        if self.log:
            try: self.log.close()
            except Exception: pass
            self.log = None
        for sock in (self.inputs, self.sender):
            try: sock.close()
            except Exception: pass
        for reader in self.frames.values():
            try: reader.close()
            except Exception: pass
        if os.environ.get('BRONCHTWIN_KEEP_SESSION') != '1' and self.directory.exists():
            shutil.rmtree(self.directory, ignore_errors=True)
            parent = self.directory.parent
            try:
                if parent.exists() and not any(parent.iterdir()):
                    parent.rmdir()
            except OSError:
                pass
