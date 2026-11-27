"""Help the upstream sections carry the tip into deep, returning branches."""
import numpy as np

from progress_navigation import ProgressNavigator, bounded_velocity_solve


def returning_branch(path, arc, section_length):
    """Detect a returning turn that fits inside the two active sections."""
    if len(path) < 3 or section_length <= 0. or arc[-1] < 2.*section_length:
        return False

    def point(station):
        return np.asarray([np.interp(station, arc, coordinate) for coordinate in path.T])

    entry = point(30.) - point(3.)
    final = path[-1] - point(arc[-1] - 20.)
    if min(np.linalg.norm(entry), np.linalg.norm(final)) < 1.e-6:
        return False
    entry /= np.linalg.norm(entry)
    final /= np.linalg.norm(final)
    backtrack = np.max((path - path[-1]) @ entry)
    chord = np.linalg.norm(path[-1] - point(arc[-1] - section_length))
    if not (2.*section_length/3. <= backtrack <= section_length
            and chord >= .85*section_length and final @ entry <= -.45):
        return False
    # The passive shaft must already face back into the return. A straight
    # terminal section gains little from redistributing the two bends.
    end = arc[-1]
    root = point(end-section_length) - point(end-1.3*section_length)
    proximal = point(end-25.) - point(end-50.)
    proximal_length = np.linalg.norm(proximal)
    if proximal_length < 1.e-9:
        return False
    return bool(root @ entry < 0. and final @ (proximal/proximal_length) < np.cos(np.radians(15.)))


def projected_reach(vector, tangent, remaining_mm, bend_radius_mm):
    """Return axial reach deficit and its position/rotation gradients.

    The reference bends maximally toward the target, then goes straight for
    the remaining length. The radius describes a steering reference in mm.
    """
    distance = np.linalg.norm(vector)
    direction = vector / max(distance, 1.e-9)
    cosine = float(np.clip(tangent @ direction, -1., 1.))
    angle = float(np.arccos(cosine))
    turn = min(angle, remaining_mm/bend_radius_mm)
    reach = (bend_radius_mm * (np.sin(angle) - np.sin(angle-turn))
             + (remaining_mm-bend_radius_mm*turn) * np.cos(angle-turn))
    derivative = (bend_radius_mm * (np.cos(angle) - np.cos(angle-turn))
                  - (remaining_mm-bend_radius_mm*turn) * np.sin(angle-turn))
    factor = derivative / max(np.sqrt(max(0., 1.-cosine*cosine)), 1.e-6)
    translation = -direction - factor*(tangent-cosine*direction)/max(distance, 1.e-9)
    rotation = factor * np.cross(tangent, direction)
    return distance-reach, translation, rotation


class RouteNavigator(ProgressNavigator):
    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.use_reach_assistance = None

    def compute(self, position, rotation, target_index, point_threshold, centerline_tolerance,
                max_step, speed_scale=1., control_time_s=None, feed_reference=None, **kwargs):
        observation = self.task_observation or {}
        offsets = observation.get('shape_offsets_mm', ())
        if self.use_reach_assistance is None and len(offsets):
            self.use_reach_assistance = returning_branch(self.path, self.arc, max(offsets))
        assist = self.use_reach_assistance
        before = self.motor.copy() if assist else None
        cached = self.last_control_time == control_time_s
        action = super().compute(position, rotation, target_index, point_threshold, centerline_tolerance,
                                 max_step, speed_scale, control_time_s=control_time_s,
                                 feed_reference=feed_reference, **kwargs)
        if not assist or cached or action is None or action['recovery_phase'] != 'track' or self.outlet_notice:
            return action
        distance = float(np.linalg.norm(self.path[-1]-position))
        if distance > 72. or not len(offsets):
            return action

        frame = np.asarray(rotation).T
        progress = float(action['path_progress_mm'])
        guide = self.point(min(progress+7., self.arc[-1]))
        ahead = self.point(min(progress+max(13., min(distance, 25.)), self.arc[-1]))
        to_goal = frame @ (ahead-position)
        feed_cap = max(.6, min(action['feed_speed_limits_mm_s'].values()))
        tangent = frame @ self.path_tangent(progress+4.)
        target = frame @ (guide-position)
        target *= min(1., 8./max(np.linalg.norm(target), 1.e-9))
        velocity = 3.*target + min(feed_cap, 8.)*tangent
        velocity -= np.clip((10.-distance)/6., 0., 1.) * np.asarray(observation['relative_tip_velocity_local_mm_s'])
        rows = [np.column_stack([observation['tip_position_jacobian_local'],
                                 observation['tip_feed_position_jacobian_local']])]
        terms = [velocity]
        deficits = []
        for i, name in enumerate(observation['shape_site_keys']):
            if name not in ('active_base', 'interface', 'distal_14mm'):
                continue
            deficit, translation, angular = projected_reach(
                to_goal-observation['shape_positions_local_mm'][i],
                np.asarray(observation['shape_directions_local'][i]), float(offsets[i]), 10.)
            deficits.append(deficit)
            if deficit > -1.:
                weight = min(3., 1.+.3*max(0., deficit))
                linear_jac = np.column_stack([observation['shape_position_jacobians_local'][i],
                                              observation['shape_feed_position_jacobians_local'][i]])
                angular_jac = np.column_stack([observation['shape_angular_jacobians_local'][i],
                                               observation['shape_feed_angular_jacobians_local'][i]])
                rows.append((weight*(translation @ linear_jac + angular @ angular_jac))[None, :])
                terms.append(np.array([-weight*min(15., 3.*(deficit+1.))]))
        if max(deficits, default=-2.) < -1.:
            return action
        rates = np.repeat([self.feedback.max_bend_rate_deg_s, self.feedback.distal_bend_rate_deg_s], 2)/160.
        change, _ = bounded_velocity_solve(np.vstack(rows), np.concatenate(terms), rates, feed_cap, min(feed_cap, .4))
        self._physical_command(action, before, before+self.dt*change[:4].reshape(2, 2), float(change[4]))
        action.update(navigation_strategy='active_section_projected_reach', reach_deficits_mm=deficits)
        self.last_action = dict(action)
        return action
