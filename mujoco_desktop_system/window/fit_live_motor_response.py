"""Identify observed direction-dependent motor/NDI curves, with held-out checks.

This identifies real response only. It deliberately cannot be loaded as a
simulation-to-hardware SyncProfile without independent simulation pairing.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def pose(sample, port=10):
    matrices = np.array([np.asarray(o['poses'][str(port)])
                         for o in sample['observations']])
    return (matrices[:, :3, 3].mean(0), Rotation.from_matrix(matrices[:, :3, :3]).mean(),
            matrices[:, :3, 3].std(0))


def fit(paths, port=10):
    curves = []
    for path in paths:
        run = json.loads(path.read_text(encoding='utf-8'))
        samples_before_coupling = []
        for sample in run['samples']:
            if sample['label'].startswith('coupled_'):
                break
            samples_before_coupling.append(sample)
        by_name = {s['label']: s for s in samples_before_coupling}
        for axis in range(7):
            prefix = f'axis_{axis}_'
            zero = by_name.get(prefix+'zero')
            positive = by_name.get(prefix+'+1')
            negative = by_name.get(prefix+'-1')
            positive_return = by_name.get(prefix+'return_+1')
            negative_return = by_name.get(prefix+'return_-1')
            if zero is None or positive is None:
                continue
            cycle_position, cycle_rotation, _ = pose(zero, port)
            groups = [
                ('positive_loading', zero, positive, prefix+'ramp_+'),
                ('positive_unloading', positive, positive_return, prefix+'return_path_+'),
                ('negative_loading', positive_return, negative, prefix+'ramp_-'),
                ('negative_unloading', negative, negative_return, prefix+'return_path_-')]
            for name, start, end, mid_prefix in groups:
                if start is None or end is None:
                    continue
                first = samples_before_coupling.index(start)
                last = samples_before_coupling.index(end)
                samples = [start]+[s for s in samples_before_coupling[first+1:last]
                                   if s['label'].startswith(mid_prefix)]+[end]
                p0, r0, noise = pose(start, port)
                xs, ys, knots = [], [], []
                for sample in samples:
                    position, rotation, std = pose(sample, port)
                    rotvec = np.degrees((rotation*r0.inv()).as_rotvec())
                    x = float(sample['native'][axis])
                    y = np.r_[position-p0, rotvec]
                    xs.append(x)
                    ys.append(y)
                    knots.append({'native': x, 'position_reference_mm': position.tolist(),
                        'rotation_reference_xyzw': rotation.as_quat().tolist(),
                        'position_std_mm': std.tolist(), 'label': sample['label']})
                x, y = np.asarray(xs), np.asarray(ys)
                # Independent interior held-out knots: interpolate from their
                # two remaining neighbours. No claimed validation of endpoints.
                order = np.argsort(x)
                x, y = x[order], y[order]
                errors = []
                for i in range(1, len(x)-1):
                    if x[i+1]-x[i-1] < 1e-6:
                        continue
                    fraction = (x[i]-x[i-1])/(x[i+1]-x[i-1])
                    prediction = y[i-1]+fraction*(y[i+1]-y[i-1])
                    errors.append(prediction-y[i])
                active = [i for i, value in enumerate(ys) if
                          np.linalg.norm(value[:3]) > max(.1, 5*np.linalg.norm(noise)) or
                          np.linalg.norm(value[3:]) > .5]
                onset = None
                if active:
                    i = active[0]
                    onset = sorted([abs(xs[max(0, i-1)]-xs[0]), abs(xs[i]-xs[0])])
                curves.append({'axis': axis, 'branch': name, 'source': str(path),
                    'cycle_zero': {'native': zero['native'][axis],
                                   'position_reference_mm': cycle_position.tolist(),
                                   'rotation_reference_xyzw': cycle_rotation.as_quat().tolist()},
                    'native_interval': [float(x.min()), float(x.max())],
                    'knots_in_acquisition_order': knots,
                    'first_detectable_response_interval_native': onset,
                    'observed_tip_span_mm': float(np.linalg.norm(ys[-1][:3])),
                    'observed_orientation_span_deg': float(np.linalg.norm(ys[-1][3:])),
                    'interior_holdout_count': len(errors),
                    'interior_holdout_rms_mm': float(np.sqrt(np.mean(np.sum(np.array(errors)[:, :3]**2, axis=1)))) if errors else None,
                    'interior_holdout_rms_deg': float(np.sqrt(np.mean(np.sum(np.array(errors)[:, 3:]**2, axis=1)))) if errors else None,
                    'independent_repeat_validated': False})
    return {'schema_version': 1, 'kind': 'measured_motor_pose_branches',
            'coordinate_frame': 'NDI tracker world', 'tracked_port': port,
            'probe_roles': {'10': 'tip', '11': 'moving point on active section; arclength unknown'}, 'curves': curves,
            'accepted_for_hardware': False,
            'remaining_requirements': ['Independent repeat validation of direction-dependent response',
                'Simulation-to-real matched poses and coordinate registration',
                'Multi-axis coupling validation; single-axis curves cannot be blindly superposed']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, choices=(10,11), default=10)
    args = parser.parse_args()
    report = fit(args.inputs, args.port)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'curves': len(report['curves']), 'output': str(args.output),
        'validated_interior_curves': sum(c['interior_holdout_count'] >= 2 for c in report['curves']),
        'accepted_for_hardware': False}))
