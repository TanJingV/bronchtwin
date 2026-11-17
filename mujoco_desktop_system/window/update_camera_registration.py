"""Transfer a local NDI/RGB calibration after camera motion using static RGB-D.

Depth belongs to static scene features, never to the thin robot's surface.
Current NDI tip projection is an independent check, not an optimization target.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from calibrate_camera_pose import project


def detect_marker(image):
    # Broad vertical range accommodates a moved camera; excludes fixture top.
    hsv = cv2.cvtColor(image[190:360, 330:410], cv2.COLOR_BGR2HSV)
    n, _, stats, centers = cv2.connectedComponentsWithStats(((hsv[:, :, 1] < 100) & (hsv[:, :, 2] > 115)).astype('uint8'))
    candidates = [centers[i]+[330, 190] for i in range(1, n) if 6 <= stats[i, 4] <= 60
                  and stats[i, 2] <= 10 and stats[i, 3] <= 14]
    if len(candidates) != 1:
        raise RuntimeError(f'Current visible tip marker ambiguous: {len(candidates)} candidates')
    return candidates[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-rgb', type=Path, required=True)
    parser.add_argument('--new-rgb', type=Path, required=True)
    parser.add_argument('--ndi', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    old, new = cv2.imread(str(args.old_rgb)), cv2.imread(str(args.new_rgb))
    camera = json.loads((args.old_rgb.parent/'camera.json').read_text())
    current_camera = json.loads((args.new_rgb.parent/'camera.json').read_text())
    if camera['serial'] != current_camera['serial'] or camera['color'] != current_camera['color']:
        raise ValueError('Camera identity or RGB intrinsics changed')
    depth = np.load(args.old_rgb.with_name(args.old_rgb.stem+'_depth.npy'))*camera['depth_scale_m']*1000
    calibration = json.loads(args.calibration.read_text())
    k = np.array(calibration['camera_matrix'])
    mask = np.full(old.shape[:2], 255, dtype='uint8')
    mask[140:290, 320:430] = 0  # moving active tube, not static registration features
    sift = cv2.SIFT_create(nfeatures=4000)
    ka, da = sift.detectAndCompute(old, mask)
    kb, db = sift.detectAndCompute(new, None)
    matches = cv2.BFMatcher().knnMatch(da, db, k=2)
    pairs = [a for a, b in matches if a.distance < .65*b.distance]
    points, pixels = [], []
    for pair in pairs:
        u, v = ka[pair.queryIdx].pt
        x, y = int(round(u)), int(round(v))
        if not (2 <= x < 638 and 2 <= y < 478):
            continue
        patch = depth[y-1:y+2, x-1:x+2]
        good = patch[(patch > 150) & (patch < 800)]
        if len(good) < 7 or np.ptp(good) > 5:
            continue
        z = float(np.median(good))
        points.append([(u-k[0, 2])*z/k[0, 0], (v-k[1, 2])*z/k[1, 1], z])
        pixels.append(kb[pair.trainIdx].pt)
    points, pixels = np.array(points), np.array(pixels)
    if len(points) < 15:
        raise RuntimeError(f'Insufficient reliable static RGB-D matches: {len(points)}')
    ok, rv, tv, inliers = cv2.solvePnPRansac(points, pixels, k, np.zeros(5), iterationsCount=2000,
                                           reprojectionError=2., confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or len(inliers) < 12:
        raise RuntimeError('Static camera motion registration failed')
    ids = inliers.ravel()
    rv, tv = cv2.solvePnPRefineLM(points[ids], pixels[ids], k, np.zeros(5), rv, tv)
    projected, _ = cv2.projectPoints(points[ids], rv, tv, k, np.zeros(5))
    err = np.linalg.norm(projected.reshape(-1, 2)-pixels[ids], axis=1)
    delta = Rotation.from_rotvec(rv.ravel()).as_matrix()
    rotation = delta@np.array(calibration['rotation_camera_from_world'])
    translation = delta@np.array(calibration['translation_camera_from_world_mm'])+tv.ravel()
    parameters = np.r_[Rotation.from_matrix(rotation).as_rotvec(), translation, calibration['marker_offset_in_probe10_mm']]
    ndi = json.loads(args.ndi.read_text())
    poses = np.array([t['transform'] for frame in ndi['frames'] for t in frame['tools'] if t['handle'] == 10 and t['valid']])
    point = poses[:, :3, 3].mean(0)
    sensor_rotation = Rotation.from_matrix(poses[:, :3, :3]).mean().as_matrix()
    predicted, _ = project(parameters, point[None], sensor_rotation[None], k)
    observed = detect_marker(new)
    tip_error = float(np.linalg.norm(predicted[0]-observed))
    result = dict(calibration, parameters=parameters.tolist(), rotation_camera_from_world=rotation.tolist(),
                  translation_camera_from_world_mm=translation.tolist(),
                  accepted_for_metric_overlay=False, accepted_for_local_pixel_overlay=bool(tip_error <= 5 and np.sqrt(np.mean(err**2)) <= 5),
                  current_tip_check={'predicted_pixel': predicted[0].tolist(), 'observed_pixel': observed.tolist(), 'error_px': tip_error},
                  projection_criterion={'rms_px': 5., 'current_tip_error_px': 5., 'source': 'operator'},
                  camera_motion={'static_matches': len(points), 'inliers': len(ids), 'inlier_rms_px': float(np.sqrt(np.mean(err**2))),
                                 'rotation_vector': rv.ravel().tolist(), 'translation_mm': tv.ravel().tolist()},
                  registration_sources={'old_rgb': str(args.old_rgb), 'new_rgb': str(args.new_rgb), 'ndi': str(args.ndi)})
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('camera_motion', 'current_tip_check', 'accepted_for_local_pixel_overlay')}))


if __name__ == '__main__':
    main()
