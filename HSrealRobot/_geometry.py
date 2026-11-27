"""Rotation math + Cartesian action geometry for the HS hardware interface.

Merged from lerobot's ``utils/rotation.py`` (Apache-2.0, HuggingFace) and
``utils/pose_control.py`` (HS hardware subset). Internal module — import
through the package, not directly.
"""

from collections.abc import Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Rotation primitives (from lerobot utils/rotation.py, Apache-2.0)
# ---------------------------------------------------------------------------


class Rotation:
    """
    Custom rotation class that provides a subset of scipy.spatial.transform.Rotation functionality.

    Supports conversions between rotation vectors, rotation matrices, and quaternions.
    """

    def __init__(self, quat: np.ndarray) -> None:
        """Initialize rotation from quaternion [x, y, z, w]."""
        self._quat = np.asarray(quat, dtype=float)
        if self._quat.shape != (4,):
            raise ValueError(f"Quaternion must have shape (4,), got {self._quat.shape}")
        # Normalize quaternion. Reject the zero vector — it has no orientation.
        norm = np.linalg.norm(self._quat)
        if norm <= 0.0 or not np.isfinite(norm):
            raise ValueError(f"Quaternion must be a non-zero finite vector; got {self._quat} (norm={norm})")
        self._quat = self._quat / norm

    @classmethod
    def from_rotvec(cls, rotvec: np.ndarray) -> "Rotation":
        """
        Create rotation from rotation vector using Rodrigues' formula.

        Args:
            rotvec: Rotation vector [x, y, z] where magnitude is angle in radians

        Returns:
            Rotation instance
        """
        rotvec = np.asarray(rotvec, dtype=float)
        angle = np.linalg.norm(rotvec)

        if angle < 1e-8:
            # For very small angles, use identity quaternion
            quat = np.array([0.0, 0.0, 0.0, 1.0])
        else:
            axis = rotvec / angle
            half_angle = angle / 2.0
            sin_half = np.sin(half_angle)
            cos_half = np.cos(half_angle)

            # Quaternion [x, y, z, w]
            quat = np.array([axis[0] * sin_half, axis[1] * sin_half, axis[2] * sin_half, cos_half])

        return cls(quat)

    @classmethod
    def from_matrix(cls, matrix: np.ndarray) -> "Rotation":
        """
        Create rotation from 3x3 rotation matrix.

        Args:
            matrix: 3x3 rotation matrix

        Returns:
            Rotation instance
        """
        matrix = np.asarray(matrix, dtype=float)

        # Shepherd's method for converting rotation matrix to quaternion
        trace = np.trace(matrix)

        if trace > 0:
            s = np.sqrt(trace + 1.0) * 2  # s = 4 * qw
            qw = 0.25 * s
            qx = (matrix[2, 1] - matrix[1, 2]) / s
            qy = (matrix[0, 2] - matrix[2, 0]) / s
            qz = (matrix[1, 0] - matrix[0, 1]) / s
        elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
            s = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2  # s = 4 * qx
            qw = (matrix[2, 1] - matrix[1, 2]) / s
            qx = 0.25 * s
            qy = (matrix[0, 1] + matrix[1, 0]) / s
            qz = (matrix[0, 2] + matrix[2, 0]) / s
        elif matrix[1, 1] > matrix[2, 2]:
            s = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2  # s = 4 * qy
            qw = (matrix[0, 2] - matrix[2, 0]) / s
            qx = (matrix[0, 1] + matrix[1, 0]) / s
            qy = 0.25 * s
            qz = (matrix[1, 2] + matrix[2, 1]) / s
        else:
            s = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2  # s = 4 * qz
            qw = (matrix[1, 0] - matrix[0, 1]) / s
            qx = (matrix[0, 2] + matrix[2, 0]) / s
            qy = (matrix[1, 2] + matrix[2, 1]) / s
            qz = 0.25 * s

        quat = np.array([qx, qy, qz, qw])
        return cls(quat)

    @classmethod
    def from_quat(cls, quat: np.ndarray) -> "Rotation":
        """
        Create rotation from quaternion.

        Args:
            quat: Quaternion [x, y, z, w] or [w, x, y, z] (specify convention in docstring)
                  This implementation expects [x, y, z, w] format

        Returns:
            Rotation instance
        """
        return cls(quat)

    def as_matrix(self) -> np.ndarray:
        """
        Convert rotation to 3x3 rotation matrix.

        Returns:
            3x3 rotation matrix
        """
        qx, qy, qz, qw = self._quat

        # Compute rotation matrix from quaternion
        return np.array(
            [
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
            ],
            dtype=float,
        )

    def as_rotvec(self) -> np.ndarray:
        """
        Convert rotation to rotation vector.

        Returns:
            Rotation vector [x, y, z] where magnitude is angle in radians
        """
        qx, qy, qz, qw = self._quat

        # Ensure qw is positive for unique representation
        if qw < 0:
            qx, qy, qz, qw = -qx, -qy, -qz, -qw

        # Compute angle and axis
        angle = 2.0 * np.arccos(np.clip(abs(qw), 0.0, 1.0))
        sin_half_angle = np.sqrt(1.0 - qw * qw)

        if sin_half_angle < 1e-8:
            # For very small angles, use linearization: rotvec ≈ 2 * [qx, qy, qz]
            return 2.0 * np.array([qx, qy, qz])

        # Extract axis and scale by angle
        axis = np.array([qx, qy, qz]) / sin_half_angle
        return angle * axis

    def as_quat(self) -> np.ndarray:
        """
        Get quaternion representation.

        Returns:
            Quaternion [x, y, z, w]
        """
        return self._quat.copy()

    def apply(self, vectors: np.ndarray, inverse: bool = False) -> np.ndarray:
        """
        Apply this rotation to a set of vectors.

        This is equivalent to applying the rotation matrix to the vectors:
        self.as_matrix() @ vectors (or self.as_matrix().T @ vectors if inverse=True).

        Args:
            vectors: Array of shape (3,) or (N, 3) representing vectors in 3D space
            inverse: If True, apply the inverse of the rotation. Default is False.

        Returns:
            Rotated vectors with shape:
            - (3,) if input was single vector with shape (3,)
            - (N, 3) in all other cases
        """
        vectors = np.asarray(vectors, dtype=float)
        original_shape = vectors.shape

        # Handle single vector case - ensure it's 2D for matrix multiplication
        if vectors.ndim == 1:
            if len(vectors) != 3:
                raise ValueError("Single vector must have length 3")
            vectors = vectors.reshape(1, 3)
            single_vector = True
        elif vectors.ndim == 2:
            if vectors.shape[1] != 3:
                raise ValueError("Vectors must have shape (N, 3)")
            single_vector = False
        else:
            raise ValueError("Vectors must be 1D or 2D array")

        # Get rotation matrix
        rotation_matrix = self.as_matrix()

        # Apply inverse if requested (transpose for orthogonal rotation matrices)
        if inverse:
            rotation_matrix = rotation_matrix.T

        # Apply rotation: (N, 3) @ (3, 3).T -> (N, 3)
        rotated_vectors = vectors @ rotation_matrix.T

        # Return original shape for single vector case
        if single_vector and original_shape == (3,):
            return rotated_vectors.flatten()

        return rotated_vectors

    def inv(self) -> "Rotation":
        """
        Invert this rotation.

        Composition of a rotation with its inverse results in an identity transformation.

        Returns:
            Rotation instance containing the inverse of this rotation
        """
        qx, qy, qz, qw = self._quat

        # For a unit quaternion, the inverse is the conjugate: [-x, -y, -z, w]
        inverse_quat = np.array([-qx, -qy, -qz, qw])

        return Rotation(inverse_quat)

    def __mul__(self, other: "Rotation") -> "Rotation":
        """
        Compose this rotation with another rotation using the * operator.

        The composition `r2 * r1` means "apply r1 first, then r2".
        This is equivalent to applying rotation matrices: r2.as_matrix() @ r1.as_matrix()

        Args:
            other: Another Rotation instance to compose with

        Returns:
            Rotation instance representing the composition of rotations
        """
        if not isinstance(other, Rotation):
            return NotImplemented

        # Get quaternions [x, y, z, w]
        x1, y1, z1, w1 = other._quat  # Apply first
        x2, y2, z2, w2 = self._quat  # Apply second

        # Quaternion multiplication: q2 * q1 (apply q1 first, then q2)
        composed_quat = np.array(
            [
                w2 * x1 + x2 * w1 + y2 * z1 - z2 * y1,  # x component
                w2 * y1 - x2 * z1 + y2 * w1 + z2 * x1,  # y component
                w2 * z1 + x2 * y1 - y2 * x1 + z2 * w1,  # z component
                w2 * w1 - x2 * x1 - y2 * y1 - z2 * z1,  # w component
            ]
        )

        return Rotation(composed_quat)


ORIENTATION_AXES = ("rx", "ry", "rz")


def validate_orientation_axes(axes: Sequence[str]) -> tuple[str, ...]:
    if len(set(axes)) != len(axes) or set(axes) - set(ORIENTATION_AXES):
        raise ValueError(f"Orientation axes must be unique members of {ORIENTATION_AXES}: {axes}")
    return tuple(axis for axis in ORIENTATION_AXES if axis in axes)


def orientation_mask(axes):
    return np.asarray([axis in validate_orientation_axes(axes) for axis in ORIENTATION_AXES])


def _rotation(euler):
    z, y, x = np.deg2rad(euler)
    cx, cy, cz = np.cos([x, y, z])
    sx, sy, sz = np.sin([x, y, z])
    return Rotation.from_matrix(
        np.array(
            [
                [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
                [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
                [-sy, cy * sx, cy * cx],
            ]
        )
    )


def _validate_native(euler_order, degrees):
    if euler_order != "ZYX" or not degrees:
        raise ValueError("HS native boundary requires ZYX Euler degrees")


def relative_euler_to_rotvec(current_euler, reference_euler, *, euler_order="ZYX", degrees=True):
    _validate_native(euler_order, degrees)
    current, reference = np.broadcast_arrays(
        np.asarray(current_euler, dtype=float), np.asarray(reference_euler, dtype=float)
    )
    if current.shape[-1:] != (3,) or not np.isfinite(current).all() or not np.isfinite(reference).all():
        raise ValueError("Orientations must contain finite triples")
    result = [
        (_rotation(c) * _rotation(r).inv()).as_rotvec()
        for c, r in zip(current.reshape(-1, 3), reference.reshape(-1, 3), strict=True)
    ]
    return np.asarray(result).reshape(current.shape)


def delta_euler_to_rotvec(current_euler, next_euler, **kwargs):
    return relative_euler_to_rotvec(next_euler, current_euler, **kwargs)


def apply_base_frame_rotvec_to_euler(current_euler, delta_rotvec, *, euler_order="ZYX", degrees=True):
    _validate_native(euler_order, degrees)
    current = np.asarray(current_euler, dtype=float)
    delta = np.asarray(delta_rotvec, dtype=float)
    if current.shape != (3,) or delta.shape != (3,) or not np.isfinite([current, delta]).all():
        raise ValueError("Rotation command requires two finite triples")
    m = (Rotation.from_rotvec(delta) * _rotation(current)).as_matrix()
    y = np.arcsin(np.clip(-m[2, 0], -1, 1))
    if abs(np.cos(y)) > 1e-7:
        euler = np.rad2deg([np.arctan2(m[1, 0], m[0, 0]), y, np.arctan2(m[2, 1], m[2, 2])])
        alternate = np.array([euler[0] + 180, 180 - euler[1], euler[2] + 180])
        candidates = [v + 360 * np.round((current - v) / 360) for v in (euler, alternate)]
        return min(candidates, key=lambda v: np.linalg.norm(v - current))
    # At gimbal lock choose the equivalent Z/X pair nearest the previous target.
    invariant = np.rad2deg(np.arctan2(-m[0, 1], m[1, 1]))
    sign = 1 if y > 0 else -1
    invariant += 360 * np.round((current[0] - sign * current[2] - invariant) / 360)
    x = (sign * (current[0] - invariant) + current[2]) / 2
    return np.array([invariant + sign * x, np.rad2deg(y), x])


def cartesian_action_names(axes, *, use_gripper=False):
    return [
        "delta_x",
        "delta_y",
        "delta_z",
        *[f"delta_{a}" for a in validate_orientation_axes(axes)],
        *(["gripper"] if use_gripper else []),
    ]


def cartesian_action_limits(max_delta_mm, axes, max_delta_deg):
    xyz = np.asarray(max_delta_mm, dtype=float).reshape(-1)
    if xyz.size == 1:
        xyz = np.repeat(xyz, 3)
    selected = validate_orientation_axes(axes)
    deg = (
        [max_delta_deg[a] for a in selected]
        if isinstance(max_delta_deg, Mapping)
        else [max_delta_deg] * len(selected)
    )
    limits = np.r_[xyz, np.deg2rad(deg)]
    if xyz.size != 3 or not np.isfinite(limits).all() or (limits <= 0).any():
        raise ValueError("Cartesian limits must be finite positive XYZ mm and rotation degrees")
    return limits.astype(np.float32)


def compact_cartesian_teleop_action(action, axes, *, use_gripper=False):
    return np.asarray(
        [
            action.get(k, action.get("gripper.pos", 0.0) if k == "gripper" else 0.0)
            for k in cartesian_action_names(axes, use_gripper=use_gripper)
        ],
        dtype=np.float32,
    )


def expand_compact_cartesian_action(action, axes, *, use_gripper=False):
    selected = validate_orientation_axes(axes)
    values = np.asarray(action, dtype=np.float32)
    expected = 3 + len(selected) + int(use_gripper)
    if values.shape not in {(expected,), (1, expected)} or not np.isfinite(values).all():
        raise ValueError("Cartesian action dimension or values do not match configured axes")
    values = values.reshape(-1)
    rotation = np.zeros(3, dtype=np.float32)
    for index, axis in enumerate(selected, 3):
        rotation[ORIENTATION_AXES.index(axis)] = values[index]
    return values[:3], rotation, float(values[-1]) if use_gripper else None
