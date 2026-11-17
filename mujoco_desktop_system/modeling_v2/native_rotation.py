"""Convert MuJoCo's orthonormal rotations without repeated matrix repair checks."""
import inspect
from scipy.spatial.transform import Rotation

try:
    _ASSUME_VALID_SUPPORTED = 'assume_valid' in inspect.signature(Rotation.from_matrix).parameters
except (TypeError, ValueError):
    _ASSUME_VALID_SUPPORTED = False


def native_rotation_vector(matrix):
    """Accept only rotations produced by MuJoCo or their relative products.

    Keep SciPy's quaternion conversion and rotation-vector convention. Older
    SciPy installations use the original validated path. External/calibration
    matrices must continue to use Rotation.from_matrix without this shortcut.
    """
    if _ASSUME_VALID_SUPPORTED:
        return Rotation.from_matrix(matrix, assume_valid=True).as_rotvec()
    return Rotation.from_matrix(matrix).as_rotvec()
