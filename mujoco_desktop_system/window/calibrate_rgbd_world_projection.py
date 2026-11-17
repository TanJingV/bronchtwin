"""Local RGB/NDI cross-check for the observed stationary camera setup.

The visible light tip marker is detected in a restricted, inspected image ROI.
An affine projection is diagnostic only: it is neither a metric camera pose nor
a simulation registration. No background depth is used as tube surface depth.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from fit_live_motor_response import pose


def extract(paths):
    rows, rejected = [], []
    for path in paths:
        run = json.loads(path.read_text(encoding='utf-8'))
        for sample in run['samples']:
            rgb = sample.get('rgbd', {}).get('rgb')
            if not rgb:
                continue
            im = cv2.imread(rgb)
            if im is None or im.shape[:2] != (480, 640):
                rejected.append({'source': str(path), 'label': sample['label'], 'reason': 'missing or changed image geometry'})
                continue
            hsv = cv2.cvtColor(im[185:270, 325:420], cv2.COLOR_BGR2HSV)
            mask = ((hsv[:, :, 1] < 100) & (hsv[:, :, 2] > 115)).astype('uint8')
            count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
            candidates = [i for i in range(1, count) if 6 <= stats[i, 4] <= 60
                          and stats[i, 2] <= 10 and stats[i, 3] <= 14]
            if len(candidates) != 1:
                rejected.append({'source': str(path), 'label': sample['label'], 'reason': 'ambiguous or absent light tip marker', 'candidates': len(candidates)})
                continue
            point, _, _ = pose(sample, 10)
            index = candidates[0]
            rows.append({'source': str(path), 'label': sample['label'], 'rgb': rgb,
                         'tip_world_mm': point.tolist(),
                         'tip_pixel': (centers[index] + [325, 185]).tolist(),
                         'marker_area_px': int(stats[index, 4])})
    return rows, rejected


def calibrate(train_paths, test_paths, output):
    if set(p.resolve() for p in train_paths) & set(p.resolve() for p in test_paths):
        raise ValueError('Training and independent test runs must be distinct')
    train, train_rejected = extract(train_paths)
    test, test_rejected = extract(test_paths)
    if len(train) < 12 or len(test) < 8:
        raise ValueError('Insufficient independently detected RGB/NDI pairs')
    world = np.array([r['tip_world_mm'] for r in train])
    pixels = np.array([r['tip_pixel'] for r in train])
    center = world.mean(0)
    design = np.column_stack([world-center, np.ones(len(world))])
    matrix, _, rank, singular = np.linalg.lstsq(design, pixels, rcond=None)
    if rank != 4:
        raise ValueError('World position coverage does not identify a local affine projection')
    for row in train + test:
        predicted = np.r_[np.array(row['tip_world_mm'])-center, 1.] @ matrix
        row['predicted_pixel'] = predicted.tolist()
        row['pixel_error'] = float(np.linalg.norm(predicted-row['tip_pixel']))
    def score(rows):
        errors = np.array([r['pixel_error'] for r in rows])
        return {'count': len(rows), 'rms_px': float(np.sqrt(np.mean(errors**2))),
                'median_px': float(np.median(errors)), 'max_px': float(errors.max())}
    report = {'kind': 'local_RGB_NDI_affine_cross_check',
              'coordinate_frame': 'NDI tracker world; probe 10 tip; probe 11 not used as fixed reference',
              'image_size': [640, 480], 'roi_xyxy': [325, 185, 420, 270],
              'world_center_mm': center.tolist(), 'centered_world_to_pixel': matrix.tolist(),
              'design_singular_values': singular.tolist(),
              'design_condition': float(singular[0]/singular[-1]),
              'training_score': score(train), 'independent_test_score': score(test),
              'training': train, 'independent_test': test,
              'rejected': train_rejected+test_rejected, 'accepted_for_hardware': False,
              'limitations': ['Local affine approximation in this camera setup only',
                  'Visible tip marker may have an offset from NDI sensor origin',
                  'No metric depth, camera extrinsics, or simulation point correspondence established',
                  'Stationary RGB and NDI holds are sequential, not hardware synchronized']}
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    # Inspect evenly spaced held-out observations, including the worst residual.
    indices = sorted(set(np.linspace(0, len(test)-1, 7, dtype=int).tolist()+
                         [int(np.argmax([r['pixel_error'] for r in test]))]))
    panels = []
    for index in indices:
        row = test[index]
        im = cv2.imread(row['rgb'])
        for key, color in [('tip_pixel', (0, 255, 255)), ('predicted_pixel', (255, 0, 255))]:
            cv2.circle(im, tuple(np.round(row[key]).astype(int)), 4, color, 1)
        crop = cv2.resize(im[175:280, 320:425], (315, 315))
        crop = cv2.copyMakeBorder(crop, 42, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(crop, f"{row['label']}  {row['pixel_error']:.2f}px", (5, 25), cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 0, 0), 1)
        panels.append(crop)
    while len(panels) % 4:
        panels.append(np.full_like(panels[0], 255))
    cv2.imwrite(str(output.with_suffix('.jpg')), np.vstack([np.hstack(panels[i:i+4]) for i in range(0, len(panels), 4)]))
    print(json.dumps({k: report[k] for k in ('training_score', 'independent_test_score', 'design_condition')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', nargs='+', type=Path, required=True)
    parser.add_argument('--test', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    calibrate(args.train, args.test, args.output)
