"""Observed stepped return of calibration bends; guide is never commanded."""
import json
import argparse
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from shared_ndi_feedback import SharedNdiSource
from trio_connection import create_mc_connection
from real_pose_feedback import check_world_envelope
from measure_compass_bend_match import check_stop


def main(args=None):
    if args is None:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--port',default='COM6')
        parser.add_argument('--endpoint',default='192.168.0.250')
        parser.add_argument('--stop-file',type=Path)
        parser.add_argument('--heartbeat',type=Path)
        parser.add_argument('--output',type=Path,default=ROOT/'data/bend_calibration/observed_return.json')
        args=parser.parse_args()
    source=SharedNdiSource(dict(serial_port=args.port,baud_rate=9600,rom_files=[str(Path(__file__).with_name('8700339.rom'))]))
    connection=create_mc_connection(args.endpoint)
    report=dict(commands=[],completed=False,guide_commands=False)
    initial=None; owned=False
    def observe():
        check_stop(args)
        frame=source.latest()
        if frame is None or (time.perf_counter_ns()-frame.host_ns)/1e9>.3: raise RuntimeError('NDI stale')
        poses={str(t.port_handle):np.asarray(t.transform) for t in frame.tools if t.valid}
        if not all(k in poses for k in ('10','11')): raise RuntimeError('Invalid NDI probe')
        if initial is not None: check_world_envelope(poses,initial,15.,30.)
        return poses
    try:
        source.connect()
        if not source.wait_until_ready(30): raise RuntimeError(source.error)
        deadline=time.monotonic()+8
        stable=0
        while stable<3:
            try:
                candidate=observe(); stable+=1
            except RuntimeError:
                stable=0
            if time.monotonic()>deadline: raise RuntimeError('NDI did not stabilize')
            time.sleep(.05)
        initial=candidate
        connection.OpenConnection(); connection.SetTcpCommandTimeout(250)
        if not all(connection.GetAxisParameter_IDLE(i) for i in range(7)): raise RuntimeError('Axes already moving')
        start=np.array([connection.GetAxisParameter_DPOS(i) for i in range(6)])
        if max(abs(start))>40: raise RuntimeError('Unexpected initial bend target')
        report['start']=start.tolist()
        report['guide_before']=connection.GetAxisParameter_MPOS(6)
        for fraction in np.linspace(0,1,max(2,int(np.ceil(max(abs(start))))+1))[1:]:
            observe(); target=start*(1-fraction); owned=True
            for axis,value in enumerate(target): connection.MoveAbs(float(value),axis)
            deadline=time.monotonic()+3
            while not all(connection.GetAxisParameter_IDLE(i) for i in range(6)):
                observe()
                if time.monotonic()>deadline: raise RuntimeError('Return step timeout')
                time.sleep(.01)
            if any(connection.GetAxisParameter_AXISSTATUS(i)!=0 for i in range(7)): raise RuntimeError('Axis fault')
            report['commands'].append(target.tolist())
        report['completed']=True
        report['measured_after']=[connection.GetAxisParameter_MPOS(i) for i in range(7)]
        report['all_idle']=all(connection.GetAxisParameter_IDLE(i) for i in range(7))
    except Exception as exc:
        report['error']=str(exc)
    finally:
        if owned:
            for axis in range(6): connection.Cancel(2,axis)
        connection.CloseConnection(); source.close()
        path=args.output
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in report.items() if k!='commands'}),flush=True)


if __name__=='__main__': main()
