"""Fit a rigid NDI-to-D435 projection and sensor-to-visible-marker offset.

Uses stationary paired observations, known RGB intrinsics, and a separate run
for evaluation. This does not use probe 11 as a fixed frame or background depth.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from calibrate_rgbd_world_projection import extract
from fit_live_motor_response import pose


def observations(paths):
    rows, rejected = extract(paths)
    rotations = {}
    for path in paths:
        data = json.loads(path.read_text(encoding='utf-8'))
        for sample in data['samples']:
            rotations[str(path), sample['label']] = pose(sample)[1].as_matrix()
    for row in rows:
        row['sensor_rotation'] = rotations[row['source'], row['label']].tolist()
    return rows, rejected


def project(parameters, positions, rotations, intrinsics):
    points = positions+np.einsum('nij,j->ni', rotations, parameters[6:9])
    camera = points@Rotation.from_rotvec(parameters[:3]).as_matrix().T+parameters[3:6]
    pixels = camera[:, :2]/camera[:, 2:3]
    pixels = pixels*intrinsics[[0, 1], [0, 1]]+intrinsics[:2, 2]
    return pixels, camera[:, 2]


def fit_camera(train_paths, test_paths, camera_path, output, max_rms_px=5.):
    train, rejected = observations(train_paths)
    test, rejected_test = observations(test_paths)
    meta = json.loads(camera_path.read_text())
    c = meta['color']
    if any(abs(v) > 1e-8 for v in c['coeffs']):
        raise ValueError('This calibration currently requires zero RGB distortion coefficients')
    k = np.array([[c['fx'], 0, c['ppx']], [0, c['fy'], c['ppy']], [0, 0, 1.]])
    p, q, r = (np.array([row[key] for row in train]) for key in ('tip_world_mm', 'tip_pixel', 'sensor_rotation'))
    ok, rv, tv = cv2.solvePnP(p, q, k, np.zeros(5), flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise RuntimeError('Camera PnP failed')
    initial = np.r_[rv.ravel(), tv.ravel(), np.zeros(3)]
    def residual(x):
        pixels, depths = project(x, p, r, k)
        return np.r_[(pixels-q).ravel(), np.minimum(depths-50., 0.)]
    fit = least_squares(residual, initial, bounds=(np.r_[[-np.inf]*6, [-20.]*3], np.r_[[np.inf]*6, [20.]*3]),
                        loss='soft_l1', f_scale=1., max_nfev=2000, x_scale='jac')
    singular = np.linalg.svd(fit.jac, compute_uv=False)
    result = {'kind': 'rigid_NDI_world_to_D435_with_tip_marker_offset', 'camera_serial': meta['serial'],
              'camera_matrix': k.tolist(), 'rotation_camera_from_world': Rotation.from_rotvec(fit.x[:3]).as_matrix().tolist(),
              'translation_camera_from_world_mm': fit.x[3:6].tolist(),
              'marker_offset_in_probe10_mm': fit.x[6:9].tolist(),
              'optimizer_success': bool(fit.success), 'jacobian_condition': float(singular[0]/singular[-1]),
              'training_sources': list(map(str, train_paths)), 'test_sources': list(map(str, test_paths)),
              'rejected': rejected+rejected_test, 'parameters': fit.x.tolist(),
              'accepted_for_metric_overlay': False,
              'limitations': ['Local robot motion only; no external calibration target',
                             'Sensor-to-marker rigid offset is estimated, not independently surveyed',
                             'Repeated-run holdout has been used in previous exploratory diagnostics']}
    for name, rows in [('training', train), ('holdout', test)]:
        pos, rot = (np.array([row[key] for row in rows]) for key in ('tip_world_mm', 'sensor_rotation'))
        predicted, depths = project(fit.x, pos, rot, k)
        error = np.linalg.norm(predicted-np.array([row['tip_pixel'] for row in rows]), axis=1)
        result[name] = {'count': len(rows), 'rms_px': float(np.sqrt(np.mean(error**2))),
                        'max_px': float(error.max()), 'min_depth_mm': float(depths.min())}
    # Predefined local image criterion, distinct from full robot registration.
    result['projection_criterion'] = {'rms_px': max_rms_px, 'maximum_error': 'reported separately',
                                     'source': 'operator accepted approximately 5 pixels'}
    result['passes_local_projection_criterion'] = bool(result['holdout']['rms_px'] <= max_rms_px
                                                       and result['holdout']['min_depth_mm'] > 50.)
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, nargs='+', required=True)
    parser.add_argument('--test', type=Path, nargs='+', required=True)
    parser.add_argument('--camera', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    fit_camera(args.train, args.test, args.camera, args.output)
