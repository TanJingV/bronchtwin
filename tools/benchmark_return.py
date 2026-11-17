"""Measure real two-section return time and reverse motion without a renderer."""
import argparse
import cProfile
import json
from pathlib import Path
import sys
import time
import pstats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mujoco_desktop_system.desktop_launcher.bootstrap import configure_runtime


def run(args):
    configure_runtime()
    import numpy as np
    from mujoco_desktop_system.runtime_v2.original_backend import OriginalWorkbenchBackend
    b = OriginalWorkbenchBackend({'model_path': str(ROOT/'mujoco_desktop_system/meshes/bronchtwin.xml')}, .0002)
    response = original = None
    try:
        sim, m, d = b.sim, b.model, b.data
        p, reg, guard = sim.physics_panel, sim.contact_regularizer, sim.navigation_contact_guard
        sim.lung_breathing.configure(enabled=False, rate_bpm=15., amplitude_mm=4., sway_deg=1.)
        sim.set_lung_model_enabled(args.contact)
        if args.damping is not None: reg.return_damping = args.damping
        if args.braking is not None: reg.return_braking_angle_rad = np.radians(args.braking)
        if args.armature is not None: reg.contact_armature = args.armature
        if args.gain is not None or args.legacy_return:
            import mujoco_desktop_system.modeling_v2.manual_bend_response as response
            original = response.bend_motor_command
            def candidate(target, measured, correction, previous_target, elapsed_s, **kwargs):
                if args.legacy_return:
                    kwargs['return_gain'] = None
                    return original(target, measured, correction, previous_target, elapsed_s, **kwargs)
                if np.dot(target, target) < 1e-16:
                    correction[:] = 0.
                    command = -args.gain*np.asarray(measured)
                    norm = np.linalg.norm(command)
                    return command * min(1., args.limit/max(norm, 1e-15))
                return original(target, measured, correction, previous_target, elapsed_s, **kwargs)
            response.bend_motor_command = candidate
        def command(vectors):
            b.set_manual(dict(vectors=vectors, slider_val=args.feed_mm/577., virtual_feed=0,
                dragging=None, sync_zeroing=False, auto_action=None, input_mode='ui',
                gamepad=None, sent_ns=time.perf_counter_ns()))
        vectors = json.loads(args.vectors)
        final = json.loads(args.final)
        samples = []
        started = time.perf_counter()
        next_sample = 0.
        phase = None
        hold = .8 if args.contact else .1
        release = hold+args.hold
        release_wall = None
        release_directions = None
        reverse_peak = np.zeros(2)
        profile = cProfile.Profile() if args.profile else None
        while d.time < release+args.duration-1e-10:
            new_phase = 0 if d.time < hold-1e-10 else 1 if d.time < release-1e-10 else 2
            if new_phase != phase:
                command([[0., 0.], [0., 0.]] if new_phase == 0 else vectors if new_phase == 1 else final)
                if new_phase == 2:
                    release_wall = time.perf_counter()
                    release_vectors = np.array([np.degrees(d.qpos[q].reshape(-1,2).sum(axis=0))
                                                for q in reg.section_qpos_ids])
                    release_directions = release_vectors/np.maximum(
                        np.linalg.norm(release_vectors,axis=1,keepdims=True),1e-15)
                    if profile: profile.enable()
                phase = new_phase
            error = b.advance('manual')
            if error: raise RuntimeError(str(error))
            if phase == 2:
                bends_now = np.array([np.degrees(d.qpos[q].reshape(-1,2).sum(axis=0))
                                      for q in reg.section_qpos_ids])
                reverse_peak = np.maximum(reverse_peak,-np.sum(bends_now*release_directions,axis=1))
            if d.time >= next_sample-1e-10:
                indices = guard._wall_contact_indices()
                samples.append(dict(t=float(d.time),wall_s=time.perf_counter()-started,
                    bend_deg=[np.degrees(d.qpos[q].reshape(-1, 2).sum(axis=0)).tolist() for q in reg.section_qpos_ids],
                    contacts=len(indices),force_n=float(guard._solved_wall_force_n or 0.),
                    penetration_mm=guard._wall_penetration(indices)*1000,
                    distal_force_scale=float(p.tendon_controller.proximal_reaction.last_distal_force_scale),
                    mode=sim._manual_step_cadence.mode))
                next_sample += .004
            if time.perf_counter()-started > 180: raise TimeoutError('Return benchmark >180 seconds')
        if profile:
            profile.disable()
            with Path(args.output).with_suffix('.profile.txt').open('w',encoding='utf-8') as stream:
                pstats.Stats(profile,stream=stream).strip_dirs().sort_stats('cumtime').print_stats(35)
        before = min(samples, key=lambda s: abs(s['t']-release))
        after = [s for s in samples if s['t'] >= release-1e-10]
        metrics = []
        for section in (0, 1):
            initial = np.asarray(before['bend_deg'][section])
            bends = np.asarray([s['bend_deg'][section] for s in after])
            angles = np.linalg.norm(bends, axis=1)
            def settled(tolerance):
                outside = np.flatnonzero(angles > tolerance)
                i = int(outside[-1])+1 if len(outside) else 0
                return float(after[i]['t']-release) if i < len(after) else None
            metrics.append(dict(initial_deg=float(np.linalg.norm(initial)),final_deg=float(angles[-1]),
                settle_1deg_s=settled(1.),settle_5pct_s=settled(.05*np.linalg.norm(initial)),
                reverse_deg=float(reverse_peak[section])))
            t_settle = metrics[-1]['settle_1deg_s']
            metrics[-1]['settle_1deg_wall_s'] = (None if t_settle is None else
                min(after,key=lambda s:abs(s['t']-release-t_settle))['wall_s']-(release_wall-started))
            metrics[-1]['held_vector_change_deg'] = (float(np.max(np.linalg.norm(bends-initial,axis=1)))
                if np.linalg.norm(final[section]) > 1e-8 else None)
        result=dict(vectors=vectors,final=final,contact=args.contact,feed_mm=args.feed_mm,
            tuning=dict(legacy_return=args.legacy_return,gain=args.gain,limit=args.limit,damping=args.damping,braking=args.braking,armature=args.armature),
            release_s=release,return_wall_s=time.perf_counter()-release_wall,
            sim_s=float(d.time),wall_s=time.perf_counter()-started,sections=metrics,
            warnings=int(d.warning.number.sum()),failure=b.failure,
            max_penetration_mm=guard.peak_penetration_m*1000,
            max_force_n=max(s['force_n'] for s in samples),samples=samples)
        dest = Path(args.output); dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({k:v for k,v in result.items() if k!='samples'}),flush=True)
        return result
    finally:
        if original is not None:
            response.bend_motor_command = original
        b.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--vectors',default='[[0.75,0],[0,0.8]]')
    parser.add_argument('--final',default='[[0,0],[0,0]]')
    parser.add_argument('--contact',action='store_true')
    parser.add_argument('--feed-mm',type=float,default=0.)
    parser.add_argument('--hold',type=float,default=.5)
    parser.add_argument('--duration',type=float,default=1.)
    parser.add_argument('--gain',type=float)
    parser.add_argument('--limit',type=float,default=.3)
    parser.add_argument('--damping',type=float)
    parser.add_argument('--braking',type=float)
    parser.add_argument('--armature',type=float)
    parser.add_argument('--profile',action='store_true')
    parser.add_argument('--legacy-return',action='store_true')
    run(parser.parse_args())
