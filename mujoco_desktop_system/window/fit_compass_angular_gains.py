"""Propose a bounded 4/8/16-azimuth amplitude table from measured NDI responses.

Writes an unaccepted candidate only. Physical validation and an independent
repeat are required before copying its parameters to the production profile.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from measure_compass_bend_match import commands
from virtual_joystick import angular_bend_factors, angular_gain_table, motor_targets


def fit(config, report, amplitude=.08, max_step=1.15, direction_count=8):
    direction=np.asarray(config['direction_gains'],float)
    previous=angular_gain_table(config.get('angular_gains',np.ones((2,8))))
    samples=dict(commands(amplitude,True,direction_count))
    # Start at the old response interpolated on the new grid, never at unity.
    angular=np.array([np.interp(np.linspace(0,360,direction_count,endpoint=False),
        np.linspace(0,360,len(row)+1),np.r_[row,row[0]]) for row in previous])
    expected={label for label in samples if label.startswith(('axis','diag'))}
    labels=[row['label'] for row in report['rows'] if row['label'].startswith(('axis','diag'))]
    if set(labels)!=expected or len(labels)!=len(expected):raise ValueError('方向采集不完整或与模式不匹配')
    for row in report['rows']:
        label=row['label']
        if not label.startswith(('axis','diag')):
            continue
        raw=samples[label]
        section=0 if np.linalg.norm(raw[:2]) else 1
        angle=np.arctan2(raw[2*section+1],raw[2*section]) % (2*np.pi)
        index=int(round(angle/(2*np.pi/direction_count)))%direction_count
        factor=np.clip((row['sim_heading_change_deg']/max(.5,row['real_heading_change_deg']))**.5,
                       1/max_step,max_step)
        mapped=raw*direction[np.arange(4),(raw<0).astype(int)]
        peak=np.max(abs(motor_targets(np.r_[mapped,0.])))
        angular[section,index]=np.clip(min(angular[section,index]*factor,39.5/peak,
                                          .445/np.max(abs(mapped))),.25,2.)
    for label,raw in samples.items():
        mapped=raw*direction[np.arange(4),(raw<0).astype(int)]*angular_bend_factors(raw,angular)
        if max(abs(motor_targets(np.r_[mapped,0.])))>40:
            raise ValueError('Combined native motor bound exceeded: '+label)
    return dict(schema_version=1,accepted_for_execution=False,
                kind='angular_compass_amplitude',direction_count=direction_count,direction_gains=direction.tolist(),
                angular_gains=angular.tolist(),calibrated_input_max=amplitude,global_bend_gain=1.)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config',type=Path)
    parser.add_argument('comparison',type=Path)
    parser.add_argument('--max-step',type=float,default=1.15)
    parser.add_argument('--directions',type=int,choices=(4,8,16),default=8)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): parser.error('Output already exists')
    if not 1<=args.max_step<=1.25: parser.error('Step must be in [1,1.25]')
    report=json.loads(args.comparison.read_text())[-1]
    if not report['completed']: parser.error('Measurement must be complete')
    candidate=fit(json.loads(args.config.read_text()),report,max_step=args.max_step,direction_count=args.directions)
    candidate['fit_source']=str(args.comparison)
    args.output.write_text(json.dumps(candidate,indent=2),encoding='utf-8')
    print(json.dumps(candidate))
