"""One managed Blender viewer for the existing V1 physics worker."""
import importlib.util
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import time
import uuid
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
        self.session_id = uuid.uuid4().hex
        self.directory = ROOT/'data/blender_sessions'/self.session_id
        self.directory.mkdir(parents=True)
        self.inputs = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.inputs.bind(('127.0.0.1',0)); self.inputs.setblocking(False)
        self.sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as reserve:
            reserve.bind(('127.0.0.1',0))
            self.state_port = reserve.getsockname()[1]
        self.frames = {key:FrameReader('bronchtwin_'+self.session_id+'_'+key,
                                      width=width, height=height, create=True)
                       for key, (width, height) in FRAME_SIZES.items()}
        self.process = None
        self.log = None
        self.closed = False
        self.last_publish = 0.
        self.frame = 0
        from . import processes
        self.launcher = processes
        try:
            self.packet_helper = load_helper('twin_packet_'+self.session_id,ROOT/'blender_live/scene_export.py')
            self.packet_helper.CACHE_DIR = self.directory/'cache'
            self.packet_helper.MANIFEST_PATH = self.directory/'scene_manifest.json'
            self.manifest = self.packet_helper.build_manifest(simulator.model,simulator.data)
        except Exception:
            self.close()
            raise

    @property
    def is_running(self):
        return self.process is not None and self.process.poll() is None

    def start(self):
        if self.process is not None: return
        blender = self.launcher.find_blender()
        env = self.launcher.child_environment()
        env.update(BRONCHTWIN_EXTERNAL='1', BRONCHTWIN_SESSION_ID=self.session_id,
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
            stdout=self.log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)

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
        self.frame+=1
        distance = state.get('min_contact_dist')
        dist = float(distance) if distance is not None else 9.999
        if not math.isfinite(dist): dist=9.999
        header=struct.pack('<8d',float(d.time),float(getattr(sim,'realtime_factor',0) or 0),
            state.get('ncon',0),self.frame,1. if state.get('failure') else 0.,
            float(d.qpos[m.jnt_qposadr[sim.slider_joint_id]]) if hasattr(sim,'slider_joint_id') else
            float(d.qpos[m.joint('slid_M').qposadr[0]]),float(p.slider_val)*.577,dist)
        gids=np.asarray([g['geom_id'] for g in self.manifest['tube_geoms']])
        ids=[m.actuator(n).id for n in ['act_slid_M','act_t1','act_t2','act_t3','act_t4','act_t5','act_t6']]
        parts=[d.xpos,d.xquat,d.site_xpos[self.manifest['tip_site_id']],d.ctrl[ids],d.ten_length[:6],
               d.actuator_force[ids[1:]],d.geom_xpos[gids],d.geom_xmat[gids].reshape(-1,3,3)[:,:,2]]
        packet=header+b''.join(np.asarray(x,np.float32).tobytes() for x in parts)+json.dumps(echo).encode()
        self.sender.sendto(packet,('127.0.0.1',self.state_port))

    def poll_images(self):
        images={}
        for name,reader in self.frames.items():
            item=reader.read()
            if item is not None:
                rgb=item.pop('rgb')
                item['session_id']=self.session_id
                images[name]=(rgb[:,:,::-1].copy(),item)
        return images

    def close(self):
        if self.closed: return
        self.closed=True
        self.launcher.stop_owned_process(self.process)
        if self.log: self.log.close()
        self.inputs.close(); self.sender.close()
        for reader in self.frames.values(): reader.close()
