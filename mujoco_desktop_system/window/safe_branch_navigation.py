"""Conservative centreline target selection and honest achieved-depth records.

A clearance-qualified target is a candidate, not proof of whole-body passage.
The achieved frontier is recorded independently from that geometric target.
"""
from pathlib import Path
import json
import time
import xml.etree.ElementTree as ET

import numpy as np
import vtk
from lumen_clearance import LumenClearance


def sample_path(path, spacing=.5):
    points = np.asarray(path, dtype=float)
    dense = [points[0]]
    for a, b in zip(points[:-1], points[1:]):
        dense.extend(np.linspace(a, b, max(1, int(np.ceil(np.linalg.norm(b-a)/spacing)))+1)[1:])
    return np.asarray(dense)


def clearance_prefix(path, clearance, required_mm, inlet_exemption_mm=10.):
    """Stop before the FIRST downstream bottleneck; never jump to a clear pocket."""
    dense = sample_path(path)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    distances = np.asarray([clearance(p) for p in dense])
    bad = np.flatnonzero((arc > inlet_exemption_mm) & (distances < required_mm))
    end = max(0, int(bad[0])-1) if len(bad) else len(dense)-1
    selected = dense[:end+1]
    metadata = dict(original_endpoint_mm=dense[-1].tolist(), candidate_endpoint_mm=dense[end].tolist(),
                    original_length_mm=float(arc[-1]), candidate_length_mm=float(arc[end]),
                    candidate_setback_along_path_mm=float(arc[-1]-arc[end]),
                    candidate_endpoint_distance_mm=float(np.linalg.norm(dense[-1]-dense[end])),
                    clearance_required_mm=float(required_mm),
                    first_bottleneck_arc_mm=float(arc[bad[0]]) if len(bad) else None,
                    candidate_only=True, whole_robot_reachability_verified=False,
                    inlet_exemption_mm=float(inlet_exemption_mm))
    # Keep every original corner; subsampling dense points could cut corners.
    original = np.asarray(path, dtype=float)
    original_arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(original, axis=0), axis=1))]
    prefix = original[original_arc < arc[end]-1e-9]
    return sample_path(np.vstack([prefix, selected[-1]]), spacing=2.), metadata


class SafeBranchPlanner:
    def __init__(self, xml_path=None, centerline_path=None):
        root = Path(__file__).resolve().parents[1]
        xml_file = Path(xml_path).resolve() if xml_path else (root/'meshes/cable_robot_bronch_final_seg2.xml')
        xml = ET.parse(xml_file)
        flex = xml.find('.//flexcomp')
        visual = xml.find('.//geom[@name="bronchial_visual"]')
        tip = xml.find('.//geom[@name="distal_tip_rigid_collision"]')
        self.required_mm = 1000*(float(flex.get('radius')) + float(tip.get('size').split()[0])
                                + float(flex.find('contact').get('margin', '0')))
        self.offset = 1000*(np.fromstring(flex.get('pos', '0 0 0'), sep=' ')
                           - np.fromstring(visual.get('pos', '0 0 0'), sep=' '))
        wall_file = Path(flex.get('file'))
        if not wall_file.is_absolute():
            wall_file = (xml_file.parent / wall_file).resolve()
        reader = vtk.vtkSTLReader()
        reader.SetFileName(str(wall_file))
        reader.Update()
        from export_terminal_branch_trajectories import read_centerline_curves, DEFAULT_INPUT
        igs_file = str(Path(centerline_path).resolve()) if centerline_path else DEFAULT_INPUT
        curves = [np.asarray(c)-self.offset for c in read_centerline_curves(igs_file)]
        self.lumen = LumenClearance(reader.GetOutput(), curves)
        # Kept for diagnostic callers; this raw distance describes wall material.
        # Navigation must use clearance(), which also verifies lumen membership.
        self.distance = self.lumen.distance

    def clearance(self, point):
        return self.lumen.clearance(np.asarray(point)-self.offset)

    def clearance_and_gradient(self, point):
        result = self.lumen.query(np.asarray(point)-self.offset, gradient=True)
        return result['clearance_mm'], result['gradient']

    def plan(self, path):
        candidate, metadata = clearance_prefix(path, self.clearance, self.required_mm)
        metadata['lumen_classification'] = dict(self.lumen.metadata)
        endpoint = self.lumen.query(np.asarray(path[-1])-self.offset)
        metadata['original_endpoint_in_lumen'] = endpoint['inside']
        metadata['original_endpoint_lumen_reason'] = endpoint['reason']
        metadata['original_endpoint_lumen_clearance_mm'] = float(endpoint['clearance_mm'])
        metadata['original_endpoint_lumen_reliable'] = endpoint['reliable']
        return candidate, metadata


class AchievedFrontier:
    def __init__(self, original_path, metadata):
        self.path = np.asarray(original_path, dtype=float)
        self.lengths = np.linalg.norm(np.diff(self.path, axis=0), axis=1)
        self.arc = np.r_[0., np.cumsum(self.lengths)]
        self.metadata = dict(metadata)
        self.best = None

    def update(self, position, contact_status, simulation_time):
        p = np.asarray(position, dtype=float)
        if not contact_status['completion_safe'] or not np.isfinite(p).all():
            return
        delta = np.diff(self.path, axis=0)
        alpha = np.clip(np.sum((p-self.path[:-1])*delta, axis=1)/np.maximum(self.lengths**2, 1e-12), 0, 1)
        projected = self.path[:-1] + alpha[:, None]*delta
        distances = np.linalg.norm(projected-p, axis=1)
        index = int(np.argmin(distances))
        # A crossed wall or an unrelated neighbouring branch is not progress.
        if distances[index] > 5.:
            return
        progress = float(self.arc[index]+alpha[index]*self.lengths[index])
        if self.best is None or progress > self.best['progress_along_original_path_mm']:
            self.best = dict(tip_position_mm=p.tolist(), simulation_time_s=float(simulation_time),
                             progress_along_original_path_mm=progress,
                             remaining_along_original_path_mm=float(self.arc[-1]-progress),
                             distance_to_original_endpoint_mm=float(np.linalg.norm(p-self.path[-1])),
                             cross_track_mm=float(distances[index]), contact=dict(contact_status))

    def save(self, directory, reason):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory/f'navigation_frontier_{time.time_ns()}.json'
        payload = dict(target=self.metadata, termination_reason=reason,
                       deepest_observed_safe_state=self.best,
                       global_deepest_reachable_proven=False)
        destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
        return destination
