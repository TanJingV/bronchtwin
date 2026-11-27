"""Contact tuning and proactive step-size advice without changing robot state.

The airway already uses frictionless normal contact. These parameters cannot
smooth mesh normals or remove a geometric obstruction. They preserve collision
geometry, shell radius, contact margin, inertias, and actuator limits.

MuJoCo's positive-solref ``refsafe`` clamp remains enabled: a short authored
time constant is resolved only when the caller actually uses smaller steps.
See https://mujoco.readthedocs.io/en/stable/modeling.html#solver-parameters .
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class NavigationContactProfile:
    time_constant_s: float = .001
    damping_ratio: float = 1.
    impedance: tuple = (.99, .999, .0005, .5, 2.)


FIRM_CONTACT_PROFILE = NavigationContactProfile()
# Experimental until whole-robot high-load navigation validates the profile.
# Local real-wall probes exercise these without disabling collision or restoring
# an earlier state. The default apply function deliberately preserves firm contact.
FIRM_HIGH_LOAD_CANDIDATE = NavigationContactProfile(.0002, 1., (.99, .9999, .0001, .5, 2.))
CONTINUOUS_HIGH_LOAD_CANDIDATE = NavigationContactProfile(.0002, 1., (0., .9999, .0001, .5, 2.))
SMOOTH_HIGH_LOAD_CANDIDATE = NavigationContactProfile(.0004, 1., (0., .9999, .00015, .5, 2.))


def predicted_free_motion_m(*, step_s, force_n, speed_m_s, effective_mass_kg):
    """Magnitude bound for constant axial load, ignoring a resisting contact.

    This does not bound articulated bending or stored elastic energy; use the
    actual slide effective mass and speed, and retain independent containment
    checks. All inputs must be finite and the duration and mass positive.
    """
    values = (step_s, force_n, speed_m_s, effective_mass_kg)
    if not all(math.isfinite(float(x)) for x in values):
        raise ValueError("Contact step inputs must be finite")
    if step_s <= 0 or effective_mass_kg <= 0:
        raise ValueError("Contact step duration and effective mass must be positive")
    return abs(float(speed_m_s))*step_s + .5*abs(float(force_n))/effective_mass_kg*step_s*step_s


def recommended_contact_substeps(*, step_s, force_n, speed_m_s,
                                 effective_mass_kg, max_displacement_m=.00005,
                                 max_substeps=16):
    """Return 1, 2, 4, ... proactive subdivisions of one existing physics step.

    The caller must integrate *all* subdivisions, preserving the original time
    interval. This function performs no stepping, qpos writes, rewind, or force
    limiting. If the cap is reached it returns the cap even when the estimate
    exceeds the requested displacement, so the return value is not a safety
    certificate. The default 50 um budget is below the .125 mm shell reserve.
    """
    if not math.isfinite(float(max_displacement_m)) or max_displacement_m <= 0:
        raise ValueError("Contact displacement budget must be finite and positive")
    if isinstance(max_substeps, bool) or int(max_substeps) != max_substeps:
        raise ValueError("max_substeps must be a positive power of two")
    max_substeps = int(max_substeps)
    if max_substeps < 1 or max_substeps & (max_substeps-1):
        raise ValueError("max_substeps must be a positive power of two")
    predicted_free_motion_m(step_s=step_s, force_n=force_n,
                            speed_m_s=speed_m_s, effective_mass_kg=effective_mass_kg)
    count = 1
    while predicted_substep_motion_m(step_s=step_s, substeps=count, force_n=force_n,
            speed_m_s=speed_m_s, effective_mass_kg=effective_mass_kg) > max_displacement_m:
        if count >= max_substeps:
            break
        count *= 2
    return count


def predicted_substep_motion_m(*, step_s, substeps, force_n, speed_m_s, effective_mass_kg):
    """Largest substep motion assuming the load accelerates through the interval.

    Using only the initial speed would under-estimate later subdivisions before
    contact. This estimates the last subdivision, with same-direction velocity
    and acceleration; normal constraints can reduce, not increase this free
    axial acceleration model. Articulated elastic release is outside its scope.
    """
    predicted_free_motion_m(step_s=step_s, force_n=force_n,
                            speed_m_s=speed_m_s, effective_mass_kg=effective_mass_kg)
    if isinstance(substeps, bool) or int(substeps) != substeps or substeps < 1:
        raise ValueError("substeps must be a positive integer")
    h = step_s/substeps
    acceleration = abs(float(force_n))/effective_mass_kg
    return abs(float(speed_m_s))*h + acceleration*(step_s*h-.5*h*h)


def apply_navigation_contact_profile(model, profile=FIRM_CONTACT_PROFILE):
    """Apply an explicit contact profile to the existing wall and robot geoms.

    No model topology, collision masks, shell/margin, mass, stiffness of joints,
    passive actuation, force ceiling, or state is changed. Call the controller's
    cache invalidation after applying this outside its normal setup path.
    Returns JSON-safe metadata; fails before mutation for an invalid profile.
    """
    import mujoco
    values = (profile.time_constant_s, profile.damping_ratio, *profile.impedance)
    if len(profile.impedance) != 5 or not all(math.isfinite(float(x)) for x in values):
        raise ValueError("Contact profile must contain finite solref and five solimp values")
    d0, d1, width, midpoint, power = profile.impedance
    if (profile.time_constant_s <= 0 or profile.damping_ratio <= 0 or
            not 0 <= d0 <= d1 < 1 or width <= 0 or not 0 < midpoint < 1 or power < 1):
        raise ValueError("Invalid contact solver profile")
    flex = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, 'bronchial_wall_nonconvex')
    if flex < 0:
        raise ValueError("Navigation contact profile requires bronchial_wall_nonconvex")
    if model.flex_dim[flex] != 2:
        raise ValueError("Navigation wall must be an existing triangle flex")
    robot_types = (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER))
    ids = [i for i in range(model.ngeom) if model.geom_contype[i] & 1 and
           model.geom_type[i] in robot_types]
    ref = (profile.time_constant_s, profile.damping_ratio)
    model.flex_solref[flex] = ref
    model.flex_solimp[flex] = profile.impedance
    model.flex_condim[flex] = 1
    model.flex_friction[flex] = 0.
    for i in ids:
        model.geom_solref[i] = ref
        model.geom_solimp[i] = profile.impedance
        model.geom_condim[i] = 1
        model.geom_friction[i] = 0.
    return dict(flex_id=int(flex), robot_contact_geom_count=len(ids),
                solref=list(ref), solimp=list(profile.impedance), frictionless=True,
                geometry_changed=False, requires_smaller_steps_for_short_time_constant=True)
