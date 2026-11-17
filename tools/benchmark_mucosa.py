"""Fixed-camera material comparison through the production live GPU image path.

These are geometric camera probes, not navigation or contact simulations.
Run before and after with the same saved views file; no physical steps occur.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_VIEWS = [
    dict(name='entrance', feed_mm=65., yaw_deg=0., right_mm=0.),
    dict(name='carina', feed_mm=130., yaw_deg=0., right_mm=0.),
    dict(name='near_wall', feed_mm=130., yaw_deg=38., right_mm=3.),
]


def main(args):
    from mujoco_desktop_system.desktop_launcher.bootstrap import configure_runtime
    configure_runtime()
    import cv2
    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation
    from mujoco_desktop_system.runtime_v2.original_backend import OriginalWorkbenchBackend
    from integration.session import BlenderSession
    from integration.frame_channel import FRAME_SIZES
    import integration.session as session_module

    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    views = json.loads(Path(args.views).read_text(encoding='utf-8')) if args.views else DEFAULT_VIEWS
    (out/'views.json').write_text(json.dumps(views, indent=2)+'\n', encoding='utf-8')
    source = Path(args.source).resolve() if args.source else ROOT/'blender_live/blender_app.py'
    inputs=[source,ROOT/'blender_live/twin_view.py']
    if 'from mucosa_material import' in source.read_text(encoding='utf-8'):
        inputs.extend((ROOT/'blender_live/mucosa_material.py',ROOT/'blender_live/assets/airway_mucosa_albedo.png'))
    if 'from frozen_mucosa_material import' in source.read_text(encoding='utf-8'):
        inputs.extend((source.parent/'frozen_mucosa_material.py',source.parent/'assets/airway_mucosa_albedo.png'))
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    report = dict(kind='live_gpu_offscreen_fixed_camera_probes',physics_advanced=False,
        navigation_validated=False, source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        width=FRAME_SIZES['tip'][0],height=FRAME_SIZES['tip'][1],views=[],model=str(ROOT/'mujoco_desktop_system/meshes/bronchtwin.xml'))
    report['input_hashes']=hashes
    report['status']='running'
    report['model_sha256']=hashlib.sha256(Path(report['model']).read_bytes()).hexdigest()
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    b = OriginalWorkbenchBackend({'model_path': report['model']}, .0002)
    try:
        m,d,s = b.model,b.data,b.sim
        s.viewer_recording_enabled = False
        s.lung_breathing.configure(enabled=False,rate_bpm=15.,amplitude_mm=4.,sway_deg=1.)
        cam = m.camera('tip_camera').id
        body = int(m.cam_bodyid[cam])
        local_rotation = Rotation.from_quat(np.roll(m.cam_quat[cam],-1)).as_matrix()
        for view in views:
            if any(hashlib.sha256(Path(p).read_bytes()).hexdigest()!=value for p,value in hashes.items()):
                raise RuntimeError('Render inputs changed during the comparison; restart with frozen files')
            b.reset()
            d.qpos[m.joint('slid_M').qposadr[0]] = float(view['feed_mm'])/1000
            mujoco.mj_forward(m,d)
            camera_rotation = d.cam_xmat[cam].reshape(3,3).copy()
            camera_position = d.cam_xpos[cam].copy()+camera_rotation[:,0]*float(view.get('right_mm',0))/1000
            camera_rotation = camera_rotation@Rotation.from_euler('y',float(view.get('yaw_deg',0)),degrees=True).as_matrix()
            body_rotation = camera_rotation@local_rotation.T
            d.xquat[body] = np.roll(Rotation.from_matrix(body_rotation).as_quat(),1)
            d.xpos[body] = camera_position-body_rotation@m.cam_pos[cam]
            session = BlenderSession(s)
            try:
                # Keep all production imports/asset paths while selecting the
                # saved baseline source in a separate Blender process.
                wrapper = session.directory/'render_entry.py'
                production = ROOT/'blender_live/blender_app.py'
                wrapper.write_text('from pathlib import Path\n'+
                    f"exec(compile(Path({str(source)!r}).read_text(encoding='utf-8'), {str(production)!r}, 'exec'), " +
                    f"{{'__name__':'__main__','__file__':{str(production)!r}}})\n",encoding='utf-8')
                real_popen = session_module.subprocess.Popen
                def launch(command, **kwargs):
                    command=list(command)
                    command[command.index('--python')+1]=str(wrapper)
                    return real_popen(command,**kwargs)
                with patch.object(session_module.subprocess,'Popen',side_effect=launch):
                    session.start()
                began=time.perf_counter(); first=None; last_publish=0.; stamps=[]; latest=None; total_frames=0
                measurement_start=None; last_frame_time=None; stable_since=None; discarded_windows=0
                while True:
                    now=time.perf_counter()
                    if now-last_publish>=1/60:
                        # A distinct transport stamp without advancing dynamics.
                        d.time=now-began
                        session.publish();last_publish=now
                    session.poll_inputs()
                    images=session.poll_images()
                    if 'tip' in images:
                        image,metadata=images['tip']
                        total_frames+=1
                        latest=(image,metadata)
                        if first is None:first=now
                        # The initial shared frame may precede shader compile.
                        # Start timing only after a continuous warmup, and throw
                        # away a window interrupted by a long compilation stall.
                        if last_frame_time is None or now-last_frame_time>1.:
                            stable_since=now
                            if stamps:discarded_windows+=1
                            stamps=[];measurement_start=None
                        last_frame_time=now
                        if now-stable_since>=args.warmup:
                            if measurement_start is None:measurement_start=now
                            stamps.append(now)
                    if not session.is_running:raise RuntimeError(f'Blender stopped: {session.directory}')
                    if (measurement_start is not None and len(stamps)>=10
                            and stamps[-1]-measurement_start>=args.seconds):break
                    if now-began>50:
                        if latest is not None:
                            cv2.imwrite(str(out/(view['name']+'_incomplete.png')),latest[0])
                        raise TimeoutError(f'Insufficient live camera frames ({total_frames} total/{len(stamps)} measured): {session.directory}')
                    time.sleep(.002)
                if latest is None or len(stamps)<5:raise RuntimeError('Too few live frames')
                image,metadata=latest
                assert image.shape==(480,640,3),image.shape
                cv2.imwrite(str(out/(view['name']+'.png')),image)
                rgb=image[:,:,::-1].astype(float)/255
                luminance=rgb@np.array([.2126,.7152,.0722])
                metrics_path=session.directory/'render_metrics.json'
                metrics=json.loads(metrics_path.read_text(encoding='utf-8')) if metrics_path.exists() else {}
                item=dict(**view,frames=len(stamps),fps=(len(stamps)-1)/(stamps[-1]-stamps[0]),
                    first_frame_s=first-began,requested_camera_position=camera_position.tolist(),
                    measurement_start_s=measurement_start-began,sample_span_s=stamps[-1]-stamps[0],
                    total_wall_s=time.perf_counter()-began,discarded_stalled_windows=discarded_windows,
                    requested_camera_quaternion=np.roll(Rotation.from_matrix(camera_rotation).as_quat(),1).tolist(),
                    camera_metadata=metadata,metrics=metrics,session_directory=str(session.directory),
                    luminance_mean=float(luminance.mean()),luminance_p5=float(np.percentile(luminance,5)),
                    luminance_p95=float(np.percentile(luminance,95)),
                    white_clip_percent=float(np.mean(np.min(rgb,axis=2)>.98)*100),
                    black_percent=float(np.mean(luminance<.03)*100))
                actual_position=np.asarray(metadata['camera_pos'])
                actual_quaternion=np.asarray(metadata['camera_quat'])
                desired_quaternion=np.asarray(item['requested_camera_quaternion'])
                cosine=abs(float(actual_quaternion@desired_quaternion))/(np.linalg.norm(actual_quaternion)*np.linalg.norm(desired_quaternion))
                item['camera_position_error_mm']=float(np.linalg.norm(actual_position-camera_position)*1000)
                item['camera_rotation_error_deg']=float(np.degrees(2*np.arccos(np.clip(cosine,0,1))))
                report['views'].append(item)
                (out/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
                print(json.dumps({k:v for k,v in item.items() if k not in ('metrics','camera_metadata')}),flush=True)
            finally:session.close()
    except BaseException as error:
        report.update(status='failed',error=str(error))
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        raise
    else:
        report['status']='complete'
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    finally:b.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    parser.add_argument('--source',help='Saved Blender source; imports still resolve against production directory')
    parser.add_argument('--views',help='JSON list of fixed geometric camera probes')
    parser.add_argument('--warmup',type=float,default=3.)
    parser.add_argument('--seconds',type=float,default=5.)
    main(parser.parse_args())
