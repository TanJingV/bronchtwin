"""Manual tendon feedback without storing transient bend/return errors."""
import numpy as np


def bend_motor_command(target, measured, correction, previous_target, elapsed_s,
                       *, proportional_gain=.7, integral_gain_per_s=15.,
                       integral_error_gate=.08, correction_limit=.30,
                       return_gain=None, return_limit=.30):
    """Update only controller memory; never edit a physical pose or velocity.

    A new target discards the old elastic trim. Integrate near a held target,
    not during the large transient of a blocked or reversing command. Neutral
    has no integral memory. The qualified fixed-cycle model uses bounded
    proportional return assistance, with the existing physical damping and
    cable force limits providing braking. Legacy models retain their original
    neutral response. Geometric compensation is applied by the caller.
    """
    target=np.asarray(target,dtype=float)
    measured=np.asarray(measured,dtype=float)
    if previous_target is None or np.max(np.abs(target-previous_target))>1e-8:
        correction[:]=0.
    if float(target@target)<1e-16:
        correction[:]=0.
        if return_gain is not None:
            # Apply a fresh, bounded restoring command at every control frame;
            # do not store the large return error or relax physical force limits.
            command = -float(return_gain)*measured
            norm = float(np.linalg.norm(command))
            return command*min(1., float(return_limit)/max(norm, 1e-15))
        # Hold a nearly straight section against residual coupling when the
        # other section moves. Fade this small restoring term to zero for a
        # large return; it must not command a full opposite bend to go home.
        near_home=max(0.,1.-float(measured@measured)/.02**2)
        return -proportional_gain*near_home*measured
    error=target-measured
    if float(error@error)<=integral_error_gate**2 and elapsed_s>0:
        correction+=integral_gain_per_s*elapsed_s*error
    norm=float(np.linalg.norm(correction))
    if norm>correction_limit:
        correction*=correction_limit/norm
    return target+proportional_gain*error+correction
