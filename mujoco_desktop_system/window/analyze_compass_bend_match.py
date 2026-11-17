"""Compare independently measured per-excursion pose changes, without fitting away errors."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def pose(sample):
    if 'pose' in sample:
        return np.asarray(sample['pose'])
    values = np.array([o['10'] for o in sample['observations']])
    result = np.eye(4)
    result[:3,3] = values[:,:3,3].mean(0)
    result[:3,:3] = Rotation.from_matrix(values[:,:3,:3]).mean().as_matrix()
    return result


def deltas(data):
    result = {}; zero = None
    for sample in data['samples']:
        current = pose(sample)
        if sample['label']=='zero' or sample['label'].startswith('return'):
            zero=current
        else:
            result[sample['label']] = (current[:3,3]-zero[:3,3],
                Rotation.from_matrix(current[:3,:3]@zero[:3,:3].T).as_rotvec())
    return result


def heading_angles(data):
    result = {}; zero = None
    for sample in data['samples']:
        forward = pose(sample)[:3,2]
        forward = forward/np.linalg.norm(forward)
        if sample['label']=='zero' or sample['label'].startswith('return'):
            zero = forward
        else:
            result[sample['label']] = float(np.degrees(np.arccos(np.clip(np.dot(zero,forward),-1.,1.))))
    return result


def compare(simulation, physical, registration):
    sim,real = deltas(simulation),deltas(physical)
    sim_heading,real_heading = heading_angles(simulation),heading_angles(physical)
    rotation = np.asarray(registration['rotation_real_from_sim'])
    rows=[]
    for label,(p,r) in real.items():
        sp,sr = sim[label]; sp=rotation@sp; sr=rotation@sr
        rows.append(dict(label=label,real_displacement_mm=p.tolist(),sim_displacement_in_old_real_frame_mm=sp.tolist(),
            real_heading_change_deg=real_heading[label],sim_heading_change_deg=sim_heading[label],
            heading_magnitude_error_deg=abs(real_heading[label]-sim_heading[label]),
            real_bend_deg=float(np.degrees(np.linalg.norm(r))),sim_bend_deg=float(np.degrees(np.linalg.norm(sr))),
            displacement_magnitude_error_mm=float(abs(np.linalg.norm(p)-np.linalg.norm(sp))),
            position_vector_error_mm=float(np.linalg.norm(p-sp)),
            orientation_vector_error_deg=float(np.degrees(np.linalg.norm(r-sr))),
            bend_magnitude_error_deg=float(np.degrees(abs(np.linalg.norm(r)-np.linalg.norm(sr))))))
    summary={}
    for name,selected in [('single_direction',[r for r in rows if r['label'].startswith('axis')]),
                          ('held_out_combination',[r for r in rows if r['label'].startswith('mixed')]),
                          ('diagonal_direction',[r for r in rows if r['label'].startswith('diag')]),
                          ('all_single_section_directions',[r for r in rows if r['label'].startswith(('axis','diag'))]),
                          ('cross_section_combination',[r for r in rows if r['label'] in ('mixed2','mixed3')])]:
        if not selected: continue
        summary[name]={k:float(np.sqrt(np.mean([r[k]**2 for r in selected]))) for k in (
            'displacement_magnitude_error_mm','position_vector_error_mm','orientation_vector_error_deg','bend_magnitude_error_deg','heading_magnitude_error_deg')}
    return dict(gain=physical['gain'],completed=physical['completed'],rows=rows,summary=summary,
                note='Old world rotation is diagnostic only; magnitude errors do not depend on its roll. No full-shape or anatomical registration claim.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('physical',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    sim=json.loads((args.physical[0].parent/'simulation.json').read_text())
    reg=json.loads((root/'config/calibration/sim_real_local_profile.json').read_text())['registration']
    reports=[compare(sim,json.loads(p.read_text()),reg) for p in args.physical]
    args.output.write_text(json.dumps(reports,indent=2),encoding='utf-8')
    print(json.dumps([dict(gain=r['gain'],summary=r['summary']) for r in reports]))
