"""Measure insertion sign/scale using both moving probes in NDI world.

The initial chord from active point 11 toward tip 10 defines the stated forward
direction for this near-straight calibration posture. Probe 11 is never fixed.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from fit_live_motor_response import pose


def samples(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    rows = []
    for sample in data['samples']:
        if sample['label'].startswith('coupled_'):
            break
        if sample['label'].startswith('axis_6_'):
            rows.append(sample)
    zero = next(r for r in rows if r['label']=='axis_6_zero')
    return data, rows, zero


def calibrate(train_path, test_path):
    train, rows, zero = samples(train_path)
    test, repeat, repeat_zero = samples(test_path)
    initial_tip = pose(zero, 10)[0]
    initial_active = pose(zero, 11)[0]
    forward = initial_tip-initial_active
    forward /= np.linalg.norm(forward)
    x = np.array([r['native'][6]-zero['native'][6] for r in rows])
    xt = np.array([r['native'][6]-repeat_zero['native'][6] for r in repeat])
    reports = []
    for port in (10,11):
        p0, pt0 = pose(zero, port)[0], pose(repeat_zero, port)[0]
        y = np.array([pose(r, port)[0]-p0 for r in rows])
        yt = np.array([pose(r, port)[0]-pt0 for r in repeat])
        gain_vector = (x[:,None]*y).sum(0)/np.dot(x,x)
        signed_gain = float(np.dot(gain_vector, forward))
        error = xt[:,None]*gain_vector-yt
        reports.append({'port':port,'world_mm_per_native':gain_vector.tolist(),
            'signed_forward_mm_per_native':signed_gain,
            'native_per_forward_mm':1/signed_gain,
            'world_rms_mm':float(np.sqrt(np.mean(np.sum(error**2,axis=1)))),
            'forward_rms_mm':float(np.sqrt(np.mean((error@forward)**2))),
            'forward_max_abs_mm':float(np.max(abs(error@forward)))})
    return {'schema_version':1,'kind':'relative_feed_gain_diagnostic','axis':6,
        'endpoint':train['endpoint'],'controller_units':train['units'][6],
        'training':str(train_path),'independent_repeat':str(test_path),
        'probe_roles':{'10':'tip','11':'moving point on active section'},
        'coordinate_frame':'NDI tracker world',
        'forward_definition':'initial near-straight chord from moving probe 11 toward tip probe 10',
        'forward_world_unit_vector':forward.tolist(),
        'observed_native_interval_relative_to_zero':[float(x.min()),float(x.max())],
        'per_moving_probe_estimates':reports,
        'nominal_native_per_forward_mm':reports[0]['native_per_forward_mm'],
        'accepted_full_sync_profile':False,
        'limitations':['Gain is local to the measured posture and range; feedback compensation still required.',
                       'This is not a rigid simulation registration or a full seven-axis execution profile.']}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',type=Path,required=True)
    parser.add_argument('--test',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); result=calibrate(args.train,args.test)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))
