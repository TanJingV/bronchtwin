"""Repeat the same manual trajectories; report physics speed and solved contacts."""
import argparse
import cProfile
import importlib.util
import json
import os
from pathlib import Path
import pstats
import sys
import time
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mujoco_desktop_system.desktop_launcher.bootstrap import configure_runtime


def run(args):
    configure_runtime()
    import mujoco
    import numpy as np
    from mujoco_desktop_system.runtime_v2.original_backend import OriginalWorkbenchBackend
    backend = OriginalWorkbenchBackend({'model_path': str(Path(args.model).resolve())}, .0002)
    try:
        sim, m, d = backend.sim, backend.model, backend.data
        if args.iterations: m.opt.iterations = args.iterations
        if args.tolerance: m.opt.tolerance = args.tolerance
        if args.solver: m.opt.solver = getattr(mujoco.mjtSolver, 'mjSOL_'+args.solver)
        if args.baseline_cadence:
            spec = importlib.util.spec_from_file_location('baseline_cadence', args.baseline_cadence)
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            sim._manual_step_cadence = module.ManualStepCadence(.0002, .004)
            sim.fixed_control_period = False
            sim.navigation_contact_guard.fallback_timestep_s = None
        if args.contact_step is not None:
            sim._manual_step_cadence.contact_timestep_s = args.contact_step
        if args.scenario == 'loaded':
            # Same old/new geometry location: remove the new scene's 50 mm setback.
            m.body_pos[m.body('pipe').id] -= np.array([.9999996830307982,.0007962024260461664,0.])*.05
        sim.lung_breathing.configure(enabled=args.breathing, rate_bpm=15., amplitude_mm=4., sway_deg=1.)
        mujoco.mj_forward(m, d); sim.navigation_contact_guard.invalidate()
        guard = sim.navigation_contact_guard
        duration = .9 if args.scenario == 'loaded' else 1.6
        phases = (.3, .6) if args.scenario == 'loaded' else (.8, 1.2)
        target = .02 if args.scenario == 'loaded' else .085
        if args.scenario == 'stress': duration, phases, target = 2.4, (.8, 1.8), .14
        last_phase = None; next_sample = 0.
        timings, samples, solver_iters = [], [], []
        step_counts, modes = Counter(), Counter()
        contact_wall = contact_sim = 0.
        profile = cProfile.Profile() if args.profile else None
        if profile: profile.enable()
        started = time.perf_counter()
        while d.time < duration-1e-10:
            phase = int(d.time >= phases[0]-1e-10)+int(d.time >= phases[1]-1e-10)
            if phase != last_phase:
                vectors = [[.25,0.],[0.,.4]] if phase == 1 else [[0.,0.],[0.,0.]]
                if args.scenario == 'stress' and phase == 1: vectors = [[.5,.3],[.3,.7]]
                backend.set_manual(dict(vectors=vectors, slider_val=target/.577, virtual_feed=0,
                    dragging=None, sync_zeroing=False, auto_action=None, input_mode='ui',
                    gamepad=None, sent_ns=time.perf_counter_ns()))
                last_phase = phase
            t0 = time.perf_counter(); before = float(d.time)
            outcome = backend.advance('manual')
            elapsed = time.perf_counter()-t0
            timings.append(elapsed)
            step_counts[str(round(float(m.opt.timestep),7))] += 1
            modes[sim._manual_step_cadence.mode] += 1
            solver_iters.append(int(np.max(d.solver_niter, initial=0)))
            indices = guard._wall_contact_indices()
            if len(indices):
                contact_wall += elapsed; contact_sim += float(d.time)-before
            if outcome or float(d.time) >= next_sample:
                sim.physics_panel.measure_real_angles()
                samples.append(dict(time_s=float(d.time),feed_mm=float(d.qpos[m.joint('slid_M').qposadr[0]])*1000,
                    contacts=len(indices),penetration_mm=guard._wall_penetration(indices)*1000,
                    solved_wall_force_n=guard._solved_wall_force_n,
                    angles_deg=[s['real_angle'] for s in sim.physics_panel.segments],
                    mode=sim._manual_step_cadence.mode,dt_ms=float(m.opt.timestep)*1000))
                next_sample += .02
            if outcome: break
            if time.perf_counter()-started > 120: raise TimeoutError('Benchmark exceeded120seconds')
        wall_s = time.perf_counter()-started
        if profile:
            profile.disable()
            with Path(args.output).with_suffix('.profile.txt').open('w') as stream:
                pstats.Stats(profile,stream=stream).strip_dirs().sort_stats('cumtime').print_stats(45)
        result=dict(scenario=args.scenario, model=str(args.model), sim_s=float(d.time),wall_s=wall_s,
            realtime_factor=float(d.time)/wall_s, contact_realtime_factor=contact_sim/contact_wall if contact_wall else None,
            contact_sim_s=contact_sim,step_ms_p50=float(np.percentile(timings,50))*1000,
            step_ms_p95=float(np.percentile(timings,95))*1000,steps=dict(step_counts),modes=dict(modes),
            solver_iterations_p95=float(np.percentile(solver_iters,95)),solver_iterations_max=max(solver_iters),
            iterations=int(m.opt.iterations),tolerance=float(m.opt.tolerance),
            solver=int(m.opt.solver),fallbacks=guard.fallback_steps,
            max_penetration_mm=guard.peak_penetration_m*1000,
            sampled_peak_force_n=max([s['solved_wall_force_n'] or 0 for s in samples]),
            warnings=int(d.warning.number.sum()),rejected=guard.rejected_steps,failure=backend.failure,samples=samples)
        Path(args.output).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({k:v for k,v in result.items() if k!='samples'}),flush=True)
    finally: backend.close()


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',default=str(ROOT/'mujoco_desktop_system/meshes/bronchtwin.xml'))
    parser.add_argument('--output',required=True)
    parser.add_argument('--scenario',choices=['loaded','entry','stress'],default='loaded')
    parser.add_argument('--solver',choices=['CG','NEWTON'])
    parser.add_argument('--iterations',type=int)
    parser.add_argument('--tolerance',type=float)
    parser.add_argument('--contact-step',type=float)
    parser.add_argument('--baseline-cadence')
    parser.add_argument('--breathing',action='store_true')
    parser.add_argument('--profile',action='store_true')
    run(parser.parse_args())
