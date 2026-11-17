"""Reusable, session-based two-section calibration with 4/8/16 directions.

No hardware access on import. Automatic acquisition runs in an isolated process
and applies only a candidate that passed two frozen-parameter physical runs.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
import numpy as np
from analyze_compass_bend_match import compare
from fit_compass_angular_gains import fit
from measure_compass_bend_match import commands, check_stop
from virtual_joystick import angular_gain_table

ROOT=Path(__file__).resolve().parents[2]
PROFILE=ROOT/'config/calibration/compass_bend_calibration.json'
METRIC='heading_magnitude_error_deg'


def unique_stamp():
    # Windows wall-clock ticks can repeat during a quick retry.
    return datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid4().hex[:8]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(temporary,path)


def validate_profile(config):
    if not isinstance(config,dict) or 'direction_gains' not in config:
        raise ValueError('缺少分方向标定参数')
    angular_gain_table(config.get('angular_gains',np.ones((2,8))))
    for key,shape,lower,upper in [('direction_gains',(4,2),1e-9,4)]:
        values=np.asarray(config.get(key,np.ones(shape)),float)
        if values.shape!=shape or not np.isfinite(values).all() or np.any(values<lower) or np.any(values>upper):
            raise ValueError('无效标定参数：'+key)
    if not 0<float(config.get('calibrated_input_max',.08))<=1:
        raise ValueError('标定幅度无效')


def implementation_hashes():
    return {name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('virtual_joystick.py','measure_compass_bend_match.py',
                         'fit_compass_angular_gains.py','analyze_compass_bend_match.py',
                         'bend_calibration_workflow.py')}


def verify_implementation(session):
    if session.get('implementation_sha256')!=implementation_hashes():
        raise ValueError('标定程序版本已变化，请新建实验，避免混用数据')


def create_session(settings, directory=None, profile=PROFILE):
    settings=dict(settings)
    settings.setdefault('max_rounds',3)
    settings.setdefault('direction_count',8)
    if settings['direction_count'] not in (4,8,16):raise ValueError('方向模式必须为 4、8 或 16')
    if not 1<=int(settings['max_rounds'])<=5:raise ValueError('校准轮次应在 1–5 之间')
    if not .02<=float(settings['amplitude'])<=.15 or not .1<=float(settings['target_rms_deg'])<=10:
        raise ValueError('标定幅度或目标误差超出范围')
    if not settings['endpoint'].strip() or not settings['port'].strip() or int(settings['camera'])<0:
        raise ValueError('请填写控制器、NDI 串口与相机编号')
    folder=Path(directory) if directory else ROOT/'data/bend_calibration'/unique_stamp()
    folder.mkdir(parents=True,exist_ok=False)
    config=read(profile);validate_profile(config)
    config.setdefault('angular_gains',np.ones((2,8)).tolist())
    write(folder/'starting_profile.json',config)
    write(folder/'session.json',dict(schema_version=1,created=datetime.now().isoformat(),settings=settings,implementation_sha256=implementation_hashes(),
                                   state='ready',baseline=None,iterations=[]))
    return folder


def verify_measurement(data, config, amplitude, direction_count=8):
    expected=commands(amplitude,True,direction_count)
    samples=data.get('samples',[])
    if not data.get('completed') or len(samples)!=len(expected):
        raise ValueError(data.get('error','采集未完成'))
    if not data.get('compensation_in_production_worker') or data.get('feed_commands') is not False or data.get('gain')!=1.:
        raise ValueError('采集未使用标准罗盘补偿通道')
    for key in ('direction_gains','angular_gains'):
        if not np.allclose(data[key],config[key],rtol=0,atol=1e-12):
            raise ValueError('实测参数与候选参数不一致')
    after=data['after']
    if (not all(after['idle']) or after.get('armed') or max(abs(np.asarray(after['measured'][:6])))>=.1
            or max(abs(np.asarray(after['demand'][:6])))>1e-6):
        raise ValueError('弯曲尚未回零停稳，不能接受本次标定')
    if not after.get('model_mode') or not np.allclose(after['units'],4000):
        raise ValueError('控制器模式或轴单位与标定模型不一致')
    guide=data['before']['measured'][6]
    for sample,(label,command) in zip(samples,expected):
        for key in ('measured','target'):
            array=np.asarray(sample[key],float)
            if array.shape!=(7,) or not np.isfinite(array).all():
                raise ValueError('电机反馈缺失或非有限值')
        observations=sample.get('observations',[])
        if len(observations)<3:raise ValueError('NDI 有效样本不足')
        for observation in observations:
            for handle in ('10','11'):
                pose=np.asarray(observation.get(handle),float)
                if pose.shape!=(4,4) or not np.isfinite(pose).all():raise ValueError('NDI 探头反馈无效')
        if sample['label']!=label or not np.allclose(sample['command'],command,rtol=0,atol=1e-10):
            raise ValueError('实测动作顺序或幅度不匹配')
        if abs(sample['measured'][6]-guide)>.03 or max(abs(np.asarray(sample['measured'][:6])-sample['target'][:6]))>.1:
            raise ValueError('导轨漂移或电机跟随误差超限')


def comparison(simulation, measurement):
    # Heading magnitudes need no world registration. Do not use the returned
    # identity-frame vector residuals as camera or anatomical registration.
    result=compare(simulation,measurement,{'rotation_real_from_sim':np.eye(3).tolist()})
    result['note']='Only heading/displacement magnitudes are comparable; world vector registration is unavailable.'
    return result


def evaluate(baseline, validation, repeat, target):
    reasons=[]
    b=baseline['summary']['all_single_section_directions'][METRIC]
    for name,report in [('验证',validation),('复测',repeat)]:
        value=report['summary']['all_single_section_directions'][METRIC]
        if not (value<=b*.9 or (value<=target and value<=b+.3)):
            reasons.append(f'{name}未达到目标且改善不足 10%')
        for group in ('single_direction','diagonal_direction','cross_section_combination'):
            if group not in report['summary'] and group not in baseline['summary']:continue
            if group not in report['summary'] or group not in baseline['summary']:
                raise ValueError('基准与复测的方向模式不一致')
            if report['summary'][group][METRIC]>baseline['summary'][group][METRIC]+.75:
                reasons.append(f'{name}的 {group} 明显退化')
    repeat_delta=float(np.sqrt(np.mean([(a['real_heading_change_deg']-b['real_heading_change_deg'])**2
                            for a,b in zip(validation['rows'],repeat['rows'])])))
    if repeat_delta>2.: reasons.append('两次相同参数的响应差 RMS 超过 2°')
    return dict(accepted=not reasons,reasons=reasons,repeat_difference_deg=repeat_delta,
                baseline=baseline,validation=validation,repeat=repeat)


def emit(stage, **extra):
    print(json.dumps(dict(event='calibration',stage=stage,**extra),ensure_ascii=False),flush=True)


@contextmanager
def hardware_lease(endpoint):
    """OS releases the lease even if an acquisition process crashes."""
    directory=ROOT/'data/bend_calibration';directory.mkdir(parents=True,exist_ok=True)
    path=directory/('controller_'+hashlib.sha256(endpoint.encode()).hexdigest()[:16]+'.lock')
    handle=path.open('a+b')
    if path.stat().st_size==0:handle.write(b'0');handle.flush()
    handle.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise RuntimeError('另一轮弯曲标定正在占用该控制器') from exc
    try:yield
    finally:
        handle.seek(0)
        if os.name=='nt':msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
        else:fcntl.flock(handle.fileno(),fcntl.LOCK_UN)
        handle.close()


def run_stage(folder, stage, heartbeat=None):
    with hardware_lease(read(Path(folder)/'session.json')['settings']['endpoint']):
        if stage=='auto':return _run_auto(folder,heartbeat)
        return _run_stage(folder,stage,heartbeat)


def _run_auto(folder, heartbeat=None, destination=PROFILE):
    """Bounded iteration; do not publish partial, failed, or interrupted work."""
    folder=Path(folder).resolve();session=read(folder/'session.json')
    verify_implementation(session)
    if session['baseline'] or session['iterations'] or session.get('applied'):
        raise ValueError('自动校准请新建实验，避免混用之前的运动状态')
    limits=session['settings'];rounds=int(limits.get('max_rounds',3))
    if not 1<=rounds<=5:raise ValueError('校准轮次应在 1–5 之间')
    guard=lambda:check_stop(SimpleNamespace(stop_file=folder/'stop.flag',heartbeat=heartbeat))
    best=None
    try:
        guard();_run_stage(folder,'return',heartbeat)
        guard();_run_stage(folder,'baseline',heartbeat)
        for number in range(1,rounds+1):
            guard();emit('round',number=number,total=rounds)
            session=read(folder/'session.json')
            session['automatic']=dict(round=number,max_rounds=rounds);write(folder/'session.json',session)
            _run_stage(folder,'iterate',heartbeat)
            session=read(folder/'session.json');entry=session['iterations'][-1]
            result=read(folder/entry['directory']/'result.json')
            score=max(result[name]['summary']['all_single_section_directions'][METRIC] for name in ('validation','repeat'))
            if result['accepted'] and (best is None or score<best[0]):best=(score,entry['directory'])
            if best is not None and best[0]<=limits['target_rms_deg']:break
        guard()
        if best is None:raise ValueError('本次未获得可靠改善，已保留原配置')
        emit('applying')
        candidate=apply_result(folder,destination,iteration=best[1],guard=guard)
        session=read(folder/'session.json')
        session['state']='complete'
        session['automatic'].update(selected=best[1],rms_deg=best[0],target_reached=best[0]<=limits['target_rms_deg'])
        write(folder/'session.json',session)
        emit('complete',rms_deg=best[0],target_reached=session['automatic']['target_reached'])
        return candidate
    except Exception as exc:
        session=read(folder/'session.json');session.update(state='failed',error=str(exc));write(folder/'session.json',session)
        raise


def _run_stage(folder, stage, heartbeat=None):
    from measure_compass_bend_match import physical, simulation
    folder=Path(folder).resolve(); session=read(folder/'session.json'); settings=session['settings']
    verify_implementation(session)
    args=SimpleNamespace(port=settings['port'],endpoint=settings['endpoint'],camera=settings['camera'],
        amplitude=settings['amplitude'],direction_count=settings.get('direction_count',8),gain=1.,free_space=True,diagonals=True,angle_limit=35.,
        use_worker_compensation=True,stop_file=folder/'stop.flag',heartbeat=heartbeat)
    check_stop(args)
    session.update(state='running',active_stage=stage,error=None);write(folder/'session.json',session)
    try:
        if stage=='return':
            from return_compass_bends import main as return_bends
            args.output=folder/('return_'+unique_stamp()+'.json')
            emit('return');return_bends(args)
            if not read(args.output).get('completed'): raise ValueError(read(args.output).get('error','回零未完成'))
        elif stage=='baseline':
            run=folder/('baseline_'+unique_stamp());run.mkdir()
            args.output=run/'simulation.json';emit('simulation');simulation(args)
            args.mapping=folder/'starting_profile.json';args.output=run/'measurement.json'
            emit('baseline');physical(args)
            verify_measurement(read(args.output),read(args.mapping),args.amplitude,args.direction_count)
            emit('phase_result',phase='baseline',report=comparison(read(run/'simulation.json'),read(args.output)))
            session['baseline']=run.name
            # Recollecting baseline invalidates previous rounds for application.
            session['iterations']=[]
        elif stage=='iterate':
            if not session['baseline']: raise ValueError('请先完成基准采集')
            base=folder/session['baseline']; sim=read(base/'simulation.json')
            previous=next((i for i in reversed(session['iterations']) if i.get('completed')),None)
            source=folder/previous['directory'] if previous else base
            config=read(source/'candidate.json') if previous else read(folder/'starting_profile.json')
            measured=read(source/'repeat.json') if previous else read(base/'measurement.json')
            verify_measurement(measured,config,args.amplitude,args.direction_count)
            run=folder/('iteration_'+unique_stamp());run.mkdir()
            entry=dict(directory=run.name,completed=False);session['iterations'].append(entry);write(folder/'session.json',session)
            emit('fit')
            candidate=fit(config,comparison(sim,measured),amplitude=args.amplitude,max_step=1.15,direction_count=args.direction_count)
            write(run/'candidate.json',candidate);args.mapping=run/'candidate.json'
            for name in ('validation','repeat'):
                check_stop(args);emit(name);args.output=run/(name+'.json');physical(args)
                verify_measurement(read(args.output),candidate,args.amplitude,args.direction_count)
                emit('phase_result',phase=name,report=comparison(sim,read(args.output)))
            reports=[comparison(sim,read(p)) for p in (base/'measurement.json',run/'validation.json',run/'repeat.json')]
            result=evaluate(*reports,settings['target_rms_deg'])
            evidence=[base/'simulation.json',base/'measurement.json',run/'candidate.json',run/'validation.json',run/'repeat.json']
            result['evidence_sha256']={str(p.relative_to(folder)):hashlib.sha256(p.read_bytes()).hexdigest() for p in evidence}
            write(run/'result.json',result)
            entry.update(completed=True,accepted=result['accepted'])
            emit('evaluated',accepted=result['accepted'],reasons=result['reasons'])
        else: raise ValueError('未知标定步骤')
        session['state']='ready';write(folder/'session.json',session)
    except Exception as exc:
        session.update(state='failed',error=str(exc));write(folder/'session.json',session)
        raise


def apply_result(folder, destination=PROFILE, iteration=None, guard=None):
    folder=Path(folder);session=read(folder/'session.json')
    verify_implementation(session)
    if session['state']=='running': raise ValueError('标定仍在进行')
    entry=next((i for i in reversed(session['iterations']) if i.get('completed') and
                (iteration is None or i['directory']==iteration)),None)
    if not entry: raise ValueError('没有完整的复测结果')
    run=folder/entry['directory'];result=read(run/'result.json')
    if not result['accepted']: raise ValueError('本轮未通过复测，请继续迭代')
    for relative,digest in result['evidence_sha256'].items():
        path=(folder/relative).resolve()
        if not path.is_relative_to(folder.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('标定证据已变化，请重新验证')
    candidate=read(run/'candidate.json');validate_profile(candidate)
    base=folder/session['baseline'];sim=read(base/'simulation.json')
    start=read(folder/'starting_profile.json')
    data=[read(base/'measurement.json'),read(run/'validation.json'),read(run/'repeat.json')]
    count=session['settings'].get('direction_count',8)
    if len(candidate['angular_gains'][0])!=count:raise ValueError('候选参数的方向数与实验模式不一致')
    for d,c in zip(data,(start,candidate,candidate)):verify_measurement(d,c,session['settings']['amplitude'],count)
    checked=evaluate(*(comparison(sim,d) for d in data),session['settings']['target_rms_deg'])
    if not checked['accepted']: raise ValueError('重新核验未通过')
    candidate.update(accepted_for_execution=True,date=datetime.now().isoformat(),
        angular_order_deg=np.linspace(0,360,count,endpoint=False).tolist(),direction_count=count,controller_units=4000,controller_model_mode=True,
        probe_roles={'10':'tip','11':'moving active-section probe; not fixed reference'},
        scope=f'Stationary free-space tip heading amplitude; two sections, {count} directions per section.',
        extrapolation='Allowed; normalized compass saturation and controller limits remain.',
        full_shape_match_verified=False,contact_navigation_verified=False,direction_registration_verified=False,
        baseline_rms=checked['baseline']['summary'],independent_repeat_rms=checked['repeat']['summary'],
        evidence_directory=str(run.resolve()))
    destination=Path(destination)
    if destination.exists():
        (run/('previous_profile_'+unique_stamp()+'.json')).write_bytes(destination.read_bytes())
    if guard is not None:guard()
    write(destination,candidate)
    write(run/'applied_profile.json',candidate)
    session['applied']=entry['directory'];write(folder/'session.json',session)
    return candidate


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--stage',choices=('create','auto','baseline','iterate','return','apply'),required=True)
    parser.add_argument('--heartbeat',type=Path)
    parser.add_argument('--endpoint',default='192.168.0.250')
    parser.add_argument('--port',default='COM6')
    parser.add_argument('--camera',type=int,default=1)
    parser.add_argument('--amplitude',type=float,default=.08)
    parser.add_argument('--target-rms',type=float,default=3.)
    parser.add_argument('--max-rounds',type=int,default=3)
    parser.add_argument('--directions',type=int,choices=(4,8,16),default=8)
    args=parser.parse_args()
    try:
        if args.stage=='create':
            folder=create_session(dict(endpoint=args.endpoint,port=args.port,camera=args.camera,
                amplitude=args.amplitude,target_rms_deg=args.target_rms,max_rounds=args.max_rounds,direction_count=args.directions),args.session)
            emit('created',session=str(folder.resolve()))
        elif args.stage=='apply':
            apply_result(args.session);emit('applied')
        else:run_stage(args.session,args.stage,args.heartbeat)
    except Exception as exc:
        emit('failed',error=str(exc));raise SystemExit(1)
