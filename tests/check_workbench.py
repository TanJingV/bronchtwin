import os,time,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from mujoco_desktop_system.desktop_launcher.bootstrap import configure_runtime

class FakeViewer:
 def __init__(self,sim):
  self.sim=sim; self.session_id="test"; self.frame=0; self.is_running=True; self.events=[]; self.images={}
 def poll_inputs(self):
  result,self.events=self.events,[]; return result
 def publish(self,keyboard_ack_seq=0):
  self.frame+=1
  self.images={"tip":(np.zeros((2,2,3),dtype=np.uint8),dict(session_id=self.session_id,frame=self.frame,sim_time=float(self.sim.data.time)))}
 def poll_images(self):
  result,self.images=self.images,{}; return result
 def close(self):self.is_running=False

def main():
 configure_runtime()
 from mujoco_desktop_system.UI.run_dualscope_sim_ui import load_ui_module
 from integration.workbench import install
 module=load_ui_module(os.environ["BRONCHOSCOPE_MUJOCO_MODEL_XML"])
 cls=install(module)
 sim=cls(os.environ["BRONCHOSCOPE_MUJOCO_MODEL_XML"],headless=True)
 try:
  assert sim.renderer is None and sim.blender_session is None
  view=sim.blender_session=FakeViewer(sim)
  p=sim.physics_panel; p.virtual_hold=True
  view.events=[dict(seq=1,keys=["W","L"])]
  start=time.monotonic()
  while time.monotonic()-start < 1.8:
   view.events=[dict(seq=1,keys=["W","L"])]
   sim.step(); time.sleep(.003)
  assert not sim._runtime_failed, sim.runtime_status_text
  assert sim.data.time > .1, sim.data.time
  assert sim.latest_tip_frame_state is not None
  assert sim.latest_tip_frame_metadata["frame"]==sim.latest_tip_frame_state["frame"]
  assert p.segments[0]["ctrl_vec"][1] > .3
  assert p.segments[1]["ctrl_vec"][0] > .3
  old_image=sim.latest_tip_frame_bgr
  view.images={"tip":(np.ones((2,2,3),dtype=np.uint8),dict(session_id="test",frame=-10,sim_time=0.))}
  sim._poll_blender_images()
  assert sim.latest_tip_frame_bgr is old_image
  generation=sim.runtime.generation
  view.events=[dict(seq=2,keys=[],event="reset")]
  start=time.monotonic()
  while time.monotonic()-start < 1.5:
   sim.step(); time.sleep(.003)
  assert sim.runtime.generation > generation
  assert not sim._runtime_failed, sim.runtime_status_text
  assert sim.latest_tip_frame_state["generation"]==sim.runtime.generation
  assert all(np.allclose(s["ctrl_vec"],0.) for s in p.segments)
  print(json.dumps(dict(passed=True,sim_time=sim.data.time,worker_pid=sim.runtime.process.pid,renderer_none=sim.renderer is None,matched_image_frame=sim.latest_tip_frame_metadata["frame"],reset_generation=sim.runtime.generation)))
 finally:sim.close()

if __name__=="__main__":main()
