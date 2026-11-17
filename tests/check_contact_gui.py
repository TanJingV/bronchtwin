"""Actual workbench/Blender contact run; never connect physical devices."""
import cProfile, json, os, pstats, sys, time, traceback
from pathlib import Path
from queue import Queue
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'data/validation'

def main():
    baseline='--baseline' in sys.argv
    profiling='--profile' in sys.argv
    return_check='--return-check' in sys.argv
    tag=('mucosa_gui' if '--mucosa-check' in sys.argv else
         'return_gui' if return_check else 'contact_gui')+('_baseline' if baseline else '')+('_profile' if profiling else '')
    profile=cProfile.Profile() if profiling else None
    os.environ['BRONCHTWIN']='0' if baseline else '1'
    if baseline:
        os.environ['BRONCHTWIN_FRAME_HZ']='15'
        os.environ['BRONCHTWIN_OVERVIEW_HZ']='15'
    from mujoco_desktop_system.desktop_launcher.bootstrap import configure_runtime
    configure_runtime()
    if baseline:
        os.environ['BRONCHOSCOPE_MUJOCO_MODEL_XML']=str(OUT/'contact_performance/baseline.xml')
    from mujoco_desktop_system.UI.run_dualscope_sim_ui import load_ui_module
    from integration.workbench import install
    ui=load_ui_module(os.environ['BRONCHOSCOPE_MUJOCO_MODEL_XML']);install(ui)
    app=ui.QtWidgets.QApplication(['bronchtwin-contact-check']);ui.apply_product_style(app)
    report={'passed':False,'errors':[],'hardware_connected':False,'model':os.environ['BRONCHOSCOPE_MUJOCO_MODEL_XML'], 'samples':[], 'baseline_settings':baseline, 'profiled':profiling}
    window=worker=blender=timer=None;finishing=False
    native_exit=os._exit
    def save_exit(code):
        report['worker_stopped']=worker is None or not worker.is_alive()
        report['blender_stopped']=blender is None or blender.poll() is not None
        report['passed']=bool(report.get('checks_passed') and not report['errors'] and report['worker_stopped'] and report['blender_stopped'])
        (OUT/(tag+'.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in report.items() if k!='samples'}),flush=True)
        native_exit(0 if report['passed'] else 1)
    os._exit=save_exit
    def finish():
        nonlocal finishing
        if finishing:return
        finishing=True
        if profile is not None:
            profile.disable()
            profile.dump_stats(str(OUT/(tag+'.pstats')))
            with (OUT/(tag+'.txt')).open('w',encoding='utf-8') as stream:
                pstats.Stats(profile,stream=stream).strip_dirs().sort_stats('cumtime').print_stats(70)
        if timer is not None:timer.stop()
        if window is not None:window.close()
        save_exit(1)
    def critical(parent,title,message,*a,**k):
        report['errors'].append(str(title)+': '+str(message));ui.QtCore.QTimer.singleShot(0,finish)
        return ui.QtWidgets.QMessageBox.Ok
    ui.QtWidgets.QMessageBox.critical=critical
    def forbidden(*a,**k):raise RuntimeError('No hardware allowed in this check')
    ui.create_mc_connection=forbidden
    def exception_hook(kind,error,tb):
        report['errors'].append(''.join(traceback.format_exception(kind,error,tb)));ui.QtCore.QTimer.singleShot(0,finish)
    sys.excepthook=exception_hook
    try:
        window=ui.MainWindow(Queue(),initial_environment='simulation',initial_mujoco_xml=report['model'])
        window.resize(1500,1000);window.show()
        for tabs in window.findChildren(ui.QtWidgets.QTabWidget):
            for i in range(tabs.count()):
                if tabs.tabText(i)=='控制':tabs.setCurrentIndex(i)
    except Exception:
        report['errors'].append(traceback.format_exc());finish();return
    started=time.monotonic()
    phase={'start_sim':None,'start_wall':None,'last_state':None,'last_image':None,'contact_sim':0.,'contact_wall':0.,'contact_image_wall':0.,'contact_image_pairs':0,'contact_images':0,'image_count':0,'contact_screen':False}
    def tick():
        nonlocal worker,blender
        try:
            now=time.monotonic()
            if now-started>45:raise TimeoutError('Contact GUI check exceeded45seconds')
            s=window.mujoco_simulator
            if s is None:return
            worker=s.runtime.process;blender=s.blender_session.process
            if s._runtime_failed:raise RuntimeError(s.runtime_status_text)
            if not s.blender_session.is_running:raise RuntimeError('Blender stopped early')
            if s.latest_tip_frame_state is None or s.worker_snapshot is None:return
            if phase['start_sim'] is None:
                phase['start_sim']=float(s.data.time);phase['start_wall']=now
                s.lung_breathing.configure(enabled=False, rate_bpm=15., amplitude_mm=4., sway_deg=1.)
                s.viewer_recording_enabled=baseline
                if profile is not None:profile.enable()
            t=float(s.data.time)-phase['start_sim']
            if t>=1.3 and 'return_requested_wall_s' not in report:
                report['return_requested_wall_s']=now-phase['start_wall']
            p=s.physics_panel;p.virtual_hold=True;p.virtual_feed=0;p.slider_val=.085/.577
            p.segments[0]['ctrl_vec'][:]=(.25,0.) if .8<=t<1.3 else (0.,0.)
            p.segments[1]['ctrl_vec'][:]=(0.,.4) if .8<=t<1.3 else (0.,0.)
            state=s.worker_snapshot['state'];contacts=int(state['wall_contact_count'])
            assert state['failure'] is None,state['failure']
            assert int(state['warnings'])==0,state['warnings']
            last=phase['last_state']
            if last is None or state['sim_time_s']!=last['sim']:
                if last and contacts and last['contact']:
                    phase['contact_sim']+=state['sim_time_s']-last['sim']
                    phase['contact_wall']+=now-last['wall']
                phase['last_state']={'sim':state['sim_time_s'],'wall':now,'contact':bool(contacts)}
                report['samples'].append(dict(wall_s=now-phase['start_wall'],sim_s=t,contacts=contacts,rtf=s.realtime_factor,mode=state['cadence_mode'],step_s=state['effective_timestep_s'],warnings=state['warnings'],angles_deg=[float(seg['real_angle']) for seg in state['panel_segments']]))
            meta=s.latest_tip_frame_metadata;observed=s.latest_tip_frame_state
            last_image=phase['last_image']
            if last_image is None or meta['frame']!=last_image['frame']:
                assert meta['frame']==observed['frame'] and meta['sim_time']==observed['sim_time']
                rendered_contact=observed['state']['wall_contact_count']>0
                phase['image_count']+=1
                if rendered_contact:
                    phase['contact_images']+=1
                    if last_image and last_image['contact']:
                        phase['contact_image_pairs']+=1;phase['contact_image_wall']+=now-last_image['wall']
                    if not phase['contact_screen'] and t>=.8:
                        ui.cv2.imwrite(str(OUT/(tag+'_tip.png')),s.latest_tip_frame_bgr)
                        window.grab().save(str(OUT/(tag+'_workbench.png')));phase['contact_screen']=True
                phase['last_image']={'frame':meta['frame'],'wall':now,'contact':rendered_contact}
            if t>=1.7:
                assert phase['contact_images']>=3,phase
                assert phase['contact_image_pairs']>=2,phase
                assert phase['contact_wall']>0,phase
                assert s.renderer is None and window.cap is None and not window.is_mc_connected
                assert all(abs(float(v))<1e-8 for seg in p.segments for v in seg['ctrl_vec'])
                elapsed=now-phase['start_wall']
                if return_check:
                    returned=[v for v in report['samples'] if v['wall_s']>=report['return_requested_wall_s']]
                    times=[]
                    for section in (0,1):
                        outside=[i for i,v in enumerate(returned) if v['angles_deg'][section]>1.]
                        settled=(outside[-1]+1) if outside else 0
                        assert settled<len(returned),returned[-1]
                        times.append(returned[settled]['wall_s']-report['return_requested_wall_s'])
                    report['return_to_1deg_wall_s']=times
                report.update(checks_passed=True,wall_s=elapsed,sim_s=t,realtime_factor=t/elapsed,
                    contact_realtime_factor=phase['contact_sim']/phase['contact_wall'],contact_sim_s=phase['contact_sim'],contact_wall_s=phase['contact_wall'],
                    tip_contact_fps=phase['contact_image_pairs']/phase['contact_image_wall'],tip_contact_images=phase['contact_images'],
                    tip_contact_pair_duration_s=phase['contact_image_wall'],tip_images=phase['image_count'],
                    max_contacts=max(v['contacts'] for v in report['samples']),warnings=0,returned_targets_to_center=True,
                    final_angles_deg=[float(seg['real_angle']) for seg in p.segments],session_directory=str(s.blender_session.directory),
                    snapshot_hz=s.runtime.config.snapshot_hz if hasattr(s.runtime,'config') else None)
                finish()
        except Exception:
            report['errors'].append(traceback.format_exc());finish()
    timer=ui.QtCore.QTimer();timer.timeout.connect(tick);timer.start(10)
    app.exec_();finish()
if __name__=='__main__':main()
