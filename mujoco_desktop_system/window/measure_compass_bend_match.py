"""Matched stationary compass experiments; real acquisition never feeds the guide."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def check_stop(args):
    """Cooperative cancellation, also stops hardware if the owning GUI disappears."""
    stop = getattr(args, 'stop_file', None)
    heartbeat = getattr(args, 'heartbeat', None)
    if stop and Path(stop).exists():
        raise RuntimeError('用户已停止标定；弯曲保持停止位置，可单独执行回零')
    if heartbeat and (not Path(heartbeat).exists() or time.time()-Path(heartbeat).stat().st_mtime>3.):
        raise RuntimeError('标定界面心跳中断，停止运动')


def commands(amplitude, diagonals=False, direction_count=None):
    # Preserve historical order and labels so old eight-direction data stays readable.
    count = direction_count if direction_count is not None else (8 if diagonals else 4)
    if count not in (4,8,16):raise ValueError('方向模式必须为 4、8 或 16')
    result = [('zero', np.zeros(4))]
    for axis in range(4):
        for sign in (1, -1):
            value = np.zeros(4); value[axis] = sign*amplitude
            result.extend([(f'axis{axis}_{sign:+d}', value), (f'return{axis}_{sign:+d}', np.zeros(4))])
    for i, vector in enumerate(([1,1,0,0], [0,0,1,-1], [1,0,0,1], [-1,0,0,-1])):
        result.extend([(f'mixed{i}', np.asarray(vector)*amplitude/np.sqrt(2)), (f'return_mixed{i}', np.zeros(4))])
    if count>4:
        for section in range(2):
            for angle in (angle for angle in np.arange(0,360,360/count) if angle%90):
                value=np.zeros(4)
                value[section*2:section*2+2]=amplitude*np.array([np.cos(np.radians(angle)),np.sin(np.radians(angle))])
                result.extend([(f'diag{section}_{angle:g}',value),(f'return_diag{section}_{angle:g}',np.zeros(4))])
    return result


def simulation(args):
    from navigation_stall_lab import StallLab
    lab = StallLab(32, closed_loop=True)
    if args.free_space:
        # Only this independent calibration model loses the phantom contact.
        # No XML or production navigation model is edited.
        lab.m.flex_contype[lab.guard.flex_id] = 0
        lab.m.flex_conaffinity[lab.guard.flex_id] = 0
    mapping = np.diag([-1.,1.]); coupling = np.array([[.94,-.026],[0.,.92]])
    output = dict(kind='stationary_simulation_compass', free_space=args.free_space, samples=[])
    for label, value in commands(args.amplitude,args.diagonals,getattr(args,'direction_count',None)):
        check_stop(args)
        proximal = mapping@value[:2]
        distal = mapping@value[2:]+coupling@proximal
        for _ in range(round(.8/lab.dt)):
            check_stop(args)
            row = lab.step(dict(steering_proximal=proximal.tolist(),steering_distal=distal.tolist(),insertion_step_mm=0.))
            if not row['valid']:
                raise RuntimeError('Simulation contact or numerical bound exceeded')
        pose = np.eye(4)
        pose[:3,3] = lab.d.cam_xpos[lab.camera]*1000
        pose[:3,:3] = lab.d.cam_xmat[lab.camera].reshape(3,3)@np.diag([-1.,1.,-1.])
        output['samples'].append(dict(label=label, command=value.tolist(), pose=pose.tolist(),
                                      guide_mm=float(lab.d.qpos[lab.slider])*1000))
        args.output.write_text(json.dumps(output,indent=2),encoding='utf-8')
        print(json.dumps(dict(label=label,tip=pose[:3,3].tolist())), flush=True)


def physical(args):
    import cv2
    from shared_ndi_feedback import SharedNdiSource
    from endoscope_camera import EndoscopeCamera
    from trio_connection import create_mc_connection
    from virtual_joystick import VirtualJoystickWorker, motor_targets, angular_bend_factors
    from real_pose_feedback import check_world_envelope
    source = SharedNdiSource(dict(serial_port=args.port,baud_rate=9600,
                                 rom_files=[str(Path(__file__).with_name('8700339.rom'))]))
    class CalibrationWorker(VirtualJoystickWorker):
        def _read(self):
            state=super()._read()
            mode=float(self.connection.GetVrValue(250))
            if not np.isfinite(mode):raise RuntimeError('无法读取控制器模式')
            state['model_mode']=mode!=0
            return state
    worker = CalibrationWorker(create_mc_connection,getattr(args,'endpoint','192.168.0.250'))
    worker.set_bend_gain(args.gain)
    camera = EndoscopeCamera(getattr(args,'camera',1))
    direction_gains = np.ones((4,2))
    angular_gains = np.ones((2,8))
    if args.mapping:
        config = json.loads(args.mapping.read_text(encoding='utf-8'))
        direction_gains = np.asarray(config['direction_gains'], float)
        angular_gains = np.asarray(config.get('angular_gains',angular_gains), float)
        if direction_gains.shape != (4,2) or not np.isfinite(direction_gains).all() or np.any(direction_gains<=0) or np.any(direction_gains>4):
            raise ValueError('Invalid bounded direction gains')
        if angular_gains.shape not in ((2,4),(2,8),(2,16)) or not np.isfinite(angular_gains).all() or np.any(angular_gains<.25) or np.any(angular_gains>2):
            raise ValueError('Invalid angular gains')
    def mapped_input(raw):
        return raw*direction_gains[np.arange(4),(raw<0).astype(int)]*angular_bend_factors(raw,angular_gains)
    output = dict(kind='stationary_real_compass', gain=args.gain, samples=[], commands=[],
                  completed=False, feed_commands=False, operator_confirmed_free_space=args.free_space,
                  started=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    output['direction_gains'] = direction_gains.tolist()
    output['angular_gains'] = angular_gains.tolist()
    output['compensation_in_production_worker'] = args.use_worker_compensation
    if args.use_worker_compensation:
        worker.set_bend_direction_gains(direction_gains)
        worker.set_bend_angular_gains(angular_gains)
    output['bounds'] = dict(translation_mm=15.,rotation_deg=args.angle_limit,motor_native=40.)
    for _,raw in commands(args.amplitude,args.diagonals,getattr(args,'direction_count',None)):
        mapped=mapped_input(raw)
        if np.max(abs(args.gain*motor_targets(np.r_[mapped,0.])))>40:
            raise ValueError('标定指令超过 40 原生单位，请降低罗盘幅度后新建实验')
    images = args.output.with_suffix(''); images.mkdir(exist_ok=True)
    reference = None
    guide = None

    def feedback():
        check_stop(args)
        frame = source.latest()
        if frame is None or not 0 <= (time.perf_counter_ns()-frame.host_ns)/1e9 < .3:
            raise RuntimeError('NDI feedback stale')
        poses = {str(t.port_handle):np.asarray(t.transform) for t in frame.tools if t.valid}
        if not all(k in poses and np.isfinite(poses[k]).all() for k in ('10','11')):
            raise RuntimeError('Both NDI probes must be valid')
        if reference is not None:
            check_world_envelope(poses, reference, translation_mm=15, angle_deg=args.angle_limit)
        image = camera.latest
        if camera.error or image is None or time.monotonic()-image[1]>.3:
            raise RuntimeError('Endoscope feedback stale')
        return poses, frame, image

    def send(value):
        feedback()
        state = worker.state()
        if not state.get('armed') or time.monotonic()-state['time']>.3:
            raise RuntimeError(state.get('status','Motor feedback lost'))
        if guide is not None and abs(state['measured'][6]-guide)>.03:
            raise RuntimeError('Guide moved during bend-only acquisition')
        raw = value.copy()
        if args.use_worker_compensation:
            raw /= direction_gains[np.arange(4), (raw < 0).astype(int)]
            raw /= angular_bend_factors(raw,angular_gains)
        worker.publish_joystick(np.r_[raw,0.])
        output['commands'].append(dict(time=time.monotonic(),input=value.tolist()))
        time.sleep(.05)

    try:
        check_stop(args)
        source.connect()
        if not source.wait_until_ready(30): raise RuntimeError(source.error)
        camera.start(); worker.start()
        deadline = time.monotonic()+20
        while time.monotonic()<deadline:
            state = worker.state()
            if state.get('connected') and camera.latest is not None: break
            time.sleep(.05)
        if not state.get('connected'): raise RuntimeError('Controller unavailable')
        if not state.get('model_mode') or not np.allclose(state['units'],4000):
            raise RuntimeError('本标定需要原控制器模型模式和 4000 轴单位，尚未发送运动')
        if not all(state['idle']) or max(abs(x) for x in state['measured'][:6])>1:
            raise RuntimeError('Stationary near-zero bends required for this measurement')
        reference,_,_ = feedback(); guide = state['measured'][6]
        output['before'] = state
        worker.pose_guard = feedback
        worker.arm_joystick()
        deadline = time.monotonic()+10
        while worker.state().get('zeroing') and time.monotonic()<deadline: time.sleep(.05)
        if worker.state().get('zeroing'): raise RuntimeError('Zeroing timeout')
        previous = np.zeros(4)
        for label, original in commands(args.amplitude,args.diagonals,getattr(args,'direction_count',None)):
            value = mapped_input(original)
            if np.max(abs(value))>.45: raise RuntimeError('Calibration command exceeds .45 per component')
            steps = max(1,int(np.ceil(np.max(abs(value-previous))/.008)))
            for fraction in np.linspace(0,1,steps+1)[1:]: send(previous+fraction*(value-previous))
            deadline = time.monotonic()+1.2
            observations = []; seen = set()
            while time.monotonic()<deadline:
                send(value)
                poses, frame, image = feedback()
                if deadline-time.monotonic()<.4 and frame.sequence not in seen:
                    observations.append({k:v.tolist() for k,v in poses.items()}); seen.add(frame.sequence)
            state = worker.state()
            if not all(state['idle'][:6]) or max(abs(np.array(state['measured'][:6])-state['demand'][:6]))>.1:
                raise RuntimeError('Bend motors did not settle')
            if len(observations)<3: raise RuntimeError('Too few independent NDI observations')
            cv2.imwrite(str(images/f'{label}.jpg'),image[2])
            output['samples'].append(dict(label=label,command=original.tolist(),applied_command=value.tolist(),observations=observations,
                measured=state['measured'],target=state.get('corrected_target')))
            args.output.write_text(json.dumps(output,indent=2),encoding='utf-8')
            print(json.dumps(dict(label=label,tip=poses['10'][:3,3].tolist())),flush=True)
            previous=value.copy()
        output['completed']=True
    except Exception as exc:
        output['error']=str(exc)
    finally:
        worker.disarm('弯曲对比测量结束')
        if worker.ident is not None:
            time.sleep(.5); output['after']=worker.state(); worker.close(); worker.join(3)
        camera.close(); source.close()
        args.output.write_text(json.dumps(output,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in output.items() if k not in ('samples','commands','before','after')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('simulation','physical'),required=True)
    parser.add_argument('--port',default='COM6')
    parser.add_argument('--endpoint',default='192.168.0.250')
    parser.add_argument('--camera',type=int,default=1)
    parser.add_argument('--stop-file',type=Path)
    parser.add_argument('--heartbeat',type=Path)
    parser.add_argument('--amplitude',type=float,default=.08)
    parser.add_argument('--gain',type=float,default=1.15)
    parser.add_argument('--free-space',action='store_true')
    parser.add_argument('--mapping',type=Path)
    parser.add_argument('--angle-limit',type=float,default=25.)
    parser.add_argument('--use-worker-compensation',action='store_true')
    parser.add_argument('--diagonals',action='store_true')
    parser.add_argument('--directions',dest='direction_count',type=int,choices=(4,8,16))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not 0 < args.amplitude <= .15: parser.error('Amplitude must be in (0,.15]')
    if not 0 < args.angle_limit <= (35. if args.free_space else 25.): parser.error('Invalid pose envelope')
    if args.output.exists(): parser.error('Output already exists')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    (simulation if args.mode=='simulation' else physical)(args)
