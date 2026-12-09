"""Shared input validation for the CPU and CUDA collision checkers."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def _as_finite_float32(values: object, name: str) -> np.ndarray:
    """Convert a numeric array to contiguous float32 and reject invalid values."""
    array = np.asarray(values)

    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(
        array.dtype, np.complexfloating
    ):
        raise ValueError(f"{name} must contain real numeric values.")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")

    # Check again after conversion: very large finite float64 values can
    # overflow to infinity when represented as float32.
    with np.errstate(over="ignore", invalid="ignore"):
        converted = np.ascontiguousarray(array, dtype=np.float32)

    if not np.all(np.isfinite(converted)):
        raise ValueError(f"{name} contains values outside the float32 range.")

    return converted


def _finite_float32_scalar(value: object, name: str) -> float:
    """Convert a scalar to the precision used by the edge/obstacle arrays."""
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number.") from exc

    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite.")

    with np.errstate(over="ignore", invalid="ignore"):
        converted = np.float32(numeric)

    if not np.isfinite(converted):
        raise ValueError(f"{name} is outside the float32 range.")

    return float(converted)


def validate_collision_inputs(
    edges: object,
    obstacles: object,
    robot_radius: object,
    sample_spacing: object,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Validate and normalize inputs shared by CPU and CUDA implementations.

    Edges must have shape ``(B, 2, 2)`` and obstacles ``(N, 3)``. Empty
    batches and empty obstacle arrays are valid when they retain these shapes.
    All coordinates, radii and spacing values must be finite and representable
    as float32. Obstacle radii and the robot radius must be non-negative;
    sample spacing must be positive.
    """
    edge_array = _as_finite_float32(edges, "edges")
    obstacle_array = _as_finite_float32(obstacles, "obstacles")

    if edge_array.ndim != 3 or edge_array.shape[1:] != (2, 2):
        raise ValueError("Edges must have shape (B, 2, 2).")

    if obstacle_array.ndim != 2 or obstacle_array.shape[1] != 3:
        raise ValueError("Obstacles must have shape (N, 3).")

    radius = _finite_float32_scalar(robot_radius, "robot_radius")
    spacing = _finite_float32_scalar(sample_spacing, "sample_spacing")

    if radius < 0.0:
        raise ValueError("Robot radius must be non-negative.")

    if spacing <= 0.0:
        raise ValueError("Sample spacing must be positive.")

    if obstacle_array.shape[0] and np.any(obstacle_array[:, 2] < 0.0):
        raise ValueError("Obstacle radii must be non-negative.")

    return edge_array, obstacle_array, radius, spacing
