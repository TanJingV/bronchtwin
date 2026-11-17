"""Blender RGB renderer for the existing Gym environment (physics stays in Gym)."""
from types import SimpleNamespace
import time
import numpy as np
from .session import BlenderSession


class GymView:
    def __init__(self, model, data):
        panel = SimpleNamespace(segments=[dict(ctrl_vec=np.zeros(2)) for _ in range(2)], slider_val=0.)
        self.sim=SimpleNamespace(model=model,data=data,physics_panel=panel,realtime_factor=0.,worker_snapshot={})
        self.session=BlenderSession(self.sim)
        try:
            self.session.start()
        except BaseException:
            self.session.close()
            raise
        self.warmed=False
        self.last_metadata=None

    def render(self):
        m,d=self.sim.model,self.sim.data
        feed=float(d.qpos[m.joint('slid_M').qposadr[0]])
        self.sim.physics_panel.slider_val=feed/.577
        self.sim.worker_snapshot={'state':{'ncon':d.ncon},'generation':0}
        deadline=time.monotonic()+(45. if not self.warmed else 5.)
        self.session.publish()
        target=self.session.frame
        last_send=time.monotonic()
        while time.monotonic()<deadline:
            if not self.session.is_running:
                raise RuntimeError('Blender renderer stopped; see data/blender_sessions')
            for name,(bgr,metadata) in self.session.poll_images().items():
                if name=='tip' and metadata['frame']>=target and abs(metadata['sim_time']-d.time)<1e-8:
                    self.last_metadata=metadata
                    self.warmed=True
                    return bgr[:,:,::-1].copy()
            if time.monotonic()-last_send>.1:
                self.session.publish();last_send=time.monotonic()
            time.sleep(.005)
        raise TimeoutError('Blender did not return the requested simulation frame')

    def close(self): self.session.close()
