"""Arc-length speed scheduling for large bends on an unchanged 3-D path.

Only the analysis samples are smoothed. The caller's path, targets and steering
preview are never changed. Speeds are planning heuristics, not certificates of
collision-free motion or guaranteed lateral acceleration under wall contact.
"""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class _Bend:
    start: float
    end: float
    peak_curvature: float
    peak_progress: float
    severity: float


def _smooth(value):
    value = min(1., max(0., float(value)))
    return value*value*(3.-2.*value)


class CurvatureSpeedPlan:
    """Precompute fixed-distance curvature and continuous large-bend intervals.

    ``intervals`` contains the default 24 mm approach and 12 mm recovery ranges.
    ``sample`` returns fresh interval dictionaries with the requested approach
    length; changing live speed/preview settings does not recompute geometry.

    Curvature uses a 3-point circumcircle, 8 mm on either side, after a 2 mm
    triangular position smoothing window. Thresholds correspond approximately
    to the old 35/75 degree chord angles at that fixed physical scale. Splitting
    the same polyline into more vertices cannot change the analysis scale.
    """
    DEFAULT_PREVIEW_MM = 24.
    SHARP_CORE_MIN_RATIO = .45

    def __init__(self, path, *, sample_step_mm=1., chord_mm=8.,
                 smoothing_mm=2., recovery_mm=12.):
        points = np.asarray(path, dtype=float)
        if points.size == 0:
            points = np.empty((0, 3), dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError('Path must contain finite XYZ points')
        settings = np.asarray([sample_step_mm, chord_mm, smoothing_mm, recovery_mm], dtype=float)
        if not np.isfinite(settings).all() or min(settings[:2]) <= 0. or min(settings[2:]) < 0.:
            raise ValueError('Curvature distances must be finite and positive; smoothing/recovery may be zero')
        self.path = points.copy()
        self.path.setflags(write=False)
        self.sample_step_mm, self.chord_mm, self.smoothing_mm, self.recovery_mm = map(float, settings)
        self.start_curvature_mm_inv = 2.*math.sin(math.radians(35.)/2.)/self.chord_mm
        self.full_curvature_mm_inv = 2.*math.sin(math.radians(75.)/2.)/self.chord_mm
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        self.arc_mm = np.r_[0., np.cumsum(lengths)] if len(points) else np.array([0.])
        self.length_mm = float(self.arc_mm[-1])
        self._bends = []
        self.sample_arc_mm = np.array([0.])
        self.curvature_mm_inv = np.array([0.])
        if len(points) < 2 or self.length_mm <= 1e-9:
            self.intervals = []
            return
        keep = np.r_[True, lengths > 1e-12]
        self._vertices, self._vertex_arc = points[keep].copy(), self.arc_mm[keep].copy()
        count = max(1, int(math.ceil(self.length_mm/self.sample_step_mm-1e-9)))
        self.sample_arc_mm = np.linspace(0., self.length_mm, count+1)
        center = self._smoothed_points(self.sample_arc_mm)
        incoming = center-self._smoothed_points(self.sample_arc_mm-self.chord_mm)
        outgoing = self._smoothed_points(self.sample_arc_mm+self.chord_mm)-center
        lengths_a, lengths_b = np.linalg.norm(incoming, axis=1), np.linalg.norm(outgoing, axis=1)
        chord = np.linalg.norm(incoming+outgoing, axis=1)
        numerator = 2.*np.linalg.norm(np.cross(incoming, outgoing), axis=1)
        denominator = lengths_a*lengths_b*chord
        self.curvature_mm_inv = np.divide(numerator, denominator, out=np.zeros_like(numerator),
                                          where=denominator > 1e-12)
        # A reversal has coincident outer points and no finite circumcircle.
        # Its turn is maximally sharp, not a straight zero-curvature segment.
        cosine = np.divide(np.sum(incoming*outgoing, axis=1), lengths_a*lengths_b,
                           out=np.ones_like(lengths_a), where=lengths_a*lengths_b > 1e-12)
        reversal = ((lengths_a > 1e-9) & (lengths_b > 1e-9) & (cosine < -1.+1e-6))
        self.curvature_mm_inv[reversal] = 2./self.chord_mm
        self._find_intervals()
        self.intervals = [self._interval(i, self.DEFAULT_PREVIEW_MM) for i in range(len(self._bends))]

    def _points(self, progress):
        progress = np.asarray(progress, dtype=float)
        points = np.column_stack([np.interp(progress, self._vertex_arc, self._vertices[:, i])
                                  for i in range(3)])
        # Tangent extension avoids inventing endpoint curvature through clamping.
        for mask, index, other in ((progress < 0., 0, 1), (progress > self.length_mm, -1, -2)):
            direction = (self._vertices[index]-self._vertices[other])/(self._vertex_arc[index]-self._vertex_arc[other])
            points[mask] = self._vertices[index]+(progress[mask]-self._vertex_arc[index])[:, None]*direction
        return points

    def _smoothed_points(self, progress):
        if self.smoothing_mm == 0.:
            return self._points(progress)
        offsets = np.linspace(-self.smoothing_mm, self.smoothing_mm, 5)
        weights = np.array([1., 2., 3., 2., 1.])/9.
        return sum(weight*self._points(progress+offset) for offset, weight in zip(offsets, weights))

    def _severity(self, curvature):
        return _smooth((curvature-self.start_curvature_mm_inv)/
                       (self.full_curvature_mm_inv-self.start_curvature_mm_inv))

    def _crossing(self, left, right):
        first, second = self.curvature_mm_inv[[left, right]]
        fraction = (self.start_curvature_mm_inv-first)/(second-first)
        return float(self.sample_arc_mm[left]+fraction*(self.sample_arc_mm[right]-self.sample_arc_mm[left]))

    def _find_intervals(self):
        active = self.curvature_mm_inv >= self.start_curvature_mm_inv
        edges = np.diff(np.r_[False, active, False].astype(int))
        for first, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            last = stop-1
            start = self._crossing(first-1, first) if first else 0.
            end = self._crossing(last, stop) if stop < len(active) else self.length_mm
            peak = first+int(np.argmax(self.curvature_mm_inv[first:stop]))
            curvature = float(self.curvature_mm_inv[peak])
            self._bends.append(_Bend(start, end, curvature, float(self.sample_arc_mm[peak]),
                                     self._severity(curvature)))

    def _interval(self, index, preview):
        bend = self._bends[index]
        return dict(index=index, approach_start_mm=max(0., bend.start-preview),
                    core_start_mm=bend.start, core_end_mm=bend.end,
                    recovery_end_mm=min(self.length_mm, bend.end+self.recovery_mm),
                    peak_progress_mm=bend.peak_progress,
                    peak_curvature_mm_inv=bend.peak_curvature, peak_severity=bend.severity)

    def sample(self, progress, cruise_speed, preview_mm=24., min_ratio=.75,
               lateral_accel_mm_s2=150.):
        """Return a continuous, stateless speed limit at an arc coordinate.

        ``turn_severity`` is phase_weight * interval peak_severity: it rises in
        approach, stays at full interval severity in core, decays in recovery.
        Ordinary slowdown also scales by peak severity, so a bend just above
        the classification threshold stays arbitrarily close to cruise speed.
        ``core_severity`` describes local curvature and permits an additional
        reduction toward 0.45 cruise only inside sharp core portions. A separate
        caller must apply any desired strictly positive speed floor and enforce
        actuator acceleration/deceleration. Overlapping intervals take their
        minimum speed; clearing one bend cannot cancel another bend's limit.
        """
        values = np.asarray([progress, cruise_speed, preview_mm, min_ratio, lateral_accel_mm_s2], dtype=float)
        if not np.isfinite(values).all() or min(values[[1, 2, 4]]) < 0. or not 0. <= min_ratio <= 1.:
            raise ValueError('Speed-plan query must be finite, with nonnegative speed/distances and ratio in [0,1]')
        s = min(self.length_mm, max(0., float(progress)))
        cruise_speed, preview_mm, min_ratio, lateral_accel_mm_s2 = map(float, values[1:])
        curvature = float(np.interp(s, self.sample_arc_mm, self.curvature_mm_inv))
        core_severity = self._severity(curvature)
        active = []
        for index, bend in enumerate(self._bends):
            interval = self._interval(index, preview_mm)
            approach, recovery = interval['approach_start_mm'], interval['recovery_end_mm']
            if s < approach or s > recovery:
                continue
            base_ratio = 1.-(1.-min_ratio)*bend.severity
            if s < bend.start:
                phase = 'approach'
                weight = _smooth((s-approach)/max(bend.start-approach, 1e-12))
                ratio = 1.-(1.-base_ratio)*weight
            elif s <= bend.end:
                phase, weight = 'core', 1.
                floor = min(min_ratio, self.SHARP_CORE_MIN_RATIO)
                curvature_ratio = base_ratio-(base_ratio-floor)*core_severity
                lateral_ratio = (math.sqrt(lateral_accel_mm_s2/max(curvature, 1e-12))/cruise_speed
                                 if cruise_speed > 0. else 1.)
                # A just-detected weak bend must not acquire a discontinuous
                # lateral cap at the curvature classification threshold.
                lateral_ratio = base_ratio+(min(base_ratio, lateral_ratio)-base_ratio)*bend.severity
                requested_ratio = max(floor, min(curvature_ratio, lateral_ratio))
                # Local k and its lateral cap may differ sharply at a detected
                # threshold. Blend over 2 mm at both core edges to join phases.
                edge_width = min(2., (bend.end-bend.start)/2.)
                start_weight = _smooth((s-bend.start)/max(edge_width, 1e-12))
                end_weight = _smooth((bend.end-s)/max(edge_width, 1e-12))
                start_ratio = base_ratio if approach < bend.start else 1.
                end_ratio = base_ratio if recovery > bend.end else 1.
                ratio = max(requested_ratio,
                            requested_ratio+(start_ratio-requested_ratio)*(1.-start_weight),
                            requested_ratio+(end_ratio-requested_ratio)*(1.-end_weight))
            elif s < recovery:
                phase = 'recovery'
                weight = 1.-_smooth((s-bend.end)/max(recovery-bend.end, 1e-12))
                ratio = 1.-(1.-base_ratio)*weight
            else:
                continue
            active.append(dict(index=index, phase=phase, phase_weight=weight,
                               speed_limit_mm_s=cruise_speed*ratio,
                               turn_severity=weight*bend.severity, interval=interval))
        selected = min(active, key=lambda item: item['speed_limit_mm_s']) if active else None
        limit = selected['speed_limit_mm_s'] if selected else cruise_speed
        return dict(speed_limit_mm_s=float(limit), speed_limit=float(limit),
                    phase=selected['phase'] if selected else 'straight',
                    phase_weight=float(selected['phase_weight']) if selected else 0.,
                    curvature_mm_inv=curvature, local_curvature_mm_inv=curvature,
                    curvature=curvature, core_severity=core_severity,
                    turn_severity=max((item['turn_severity'] for item in active), default=0.),
                    peak_severity=selected['interval']['peak_severity'] if selected else 0.,
                    interval=selected['interval'] if selected else None,
                    limiting_intervals=active)
