"""Read-only adapter from navigation motor vectors to the real joystick port."""
import numpy as np
from virtual_joystick import joystick_frame


def navigation_to_joystick(proximal, distal, feed=0., manual_map=None, coupling=None):
    """Undo the manual simulator map and proximal compensation exactly once.

    Navigation writes tendon vectors directly. Manual input applies M to each
    compass and adds F @ proximal to distal. The physical BASIC program already
    has its own proximal-to-distal compensation; passing raw tendon vectors to
    it would compensate twice. The simulation-only integral trim is excluded.
    """
    p=np.asarray(proximal,float); d=np.asarray(distal,float)
    m=np.asarray([[-1.,0.],[0.,1.]] if manual_map is None else manual_map,float)
    f=np.asarray([[.94,-.026],[0.,.92]] if coupling is None else coupling,float)
    if p.shape!=(2,) or d.shape!=(2,) or m.shape!=(2,2) or f.shape!=(2,2):
        raise ValueError('自动导航罗盘转换维度无效')
    return joystick_frame(np.r_[np.linalg.solve(m,p),np.linalg.solve(m,d-f@p),feed])


def simulator_joystick(simulator):
    panel=getattr(simulator,'physics_panel',None)
    action=getattr(panel,'auto_action',None)
    held=getattr(panel,'auto_hold_vectors',None)
    if action is None and held is None:
        return joystick_frame(simulator.get_virtual_joystick())
    if action is not None:
        vectors=[s.get('motor_vec',s['ctrl_vec']) for s in panel.segments]
        feed=simulator.get_virtual_joystick()[4]
    else:
        vectors=held; feed=0.
    return navigation_to_joystick(*vectors,feed,
        manual_map=panel.manual_compass_motor_map,coupling=panel.distal_proximal_feedforward_map)


class NavigationJoystickStream:
    """Pace recorded navigation commands by actual guide travel, not UI time."""
    def __init__(self,sim_feed_mm,real_feed_native,mm_per_native,run_id):
        self.sim_baseline=float(sim_feed_mm); self.real_baseline=float(real_feed_native)
        self.scale=float(mm_per_native); self.run_id=run_id
        self.positions=[]; self.frames=[]; self.complete=False; self.done=False
        self.progress=0.; self.last=np.zeros(5); self.status='等待自动导航信号'

    def append(self,sim_feed_mm,frame):
        position=float(sim_feed_mm)-self.sim_baseline; frame=joystick_frame(frame)
        if not np.isfinite(position) or position<-.5:
            raise ValueError('自动导航进给发生回退，请停止后重新同步')
        if self.positions and position<self.positions[-1]-.5:
            raise ValueError('自动导航进给发生回退，请停止后重新同步')
        if not self.positions or position>self.positions[-1]+.02:
            self.positions.append(max(0.,position)); self.frames.append(frame)
        else:
            self.frames[-1]=frame

    def command(self,real_feed_native,paused=False):
        self.progress=-(float(real_feed_native)-self.real_baseline)*self.scale
        if not np.isfinite(self.progress) or self.progress<-.5:
            raise ValueError('实机导轨反馈与自动导航进给方向不一致')
        if not self.frames:
            return np.zeros(5)
        values=np.asarray(self.frames)
        frame=np.array([np.interp(self.progress,self.positions,values[:,i]) for i in range(5)])
        remaining=self.positions[-1]-self.progress
        self.done=bool(self.complete and remaining<=.3)
        frame[4]=float(not paused and not self.done and remaining>.3)
        self.last=joystick_frame(frame)
        self.status=(f'自动导航罗盘同步 · 实机进给 {self.progress:.1f} / {self.positions[-1]:.1f} mm'
                     +(' · 已完成指令跟随' if self.done else ' · 暂停' if paused else ''))
        return self.last.copy()
