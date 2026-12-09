"""Tests for shared CPU/GPU input validation."""

import numpy as np
import pytest

from input_validation import validate_collision_inputs
from cpu_collision import check_edges_cpu


def valid_inputs():
    edges = np.array([[[0.0, 0.0], [1.0, 0.0]]], dtype=np.float32)
    obstacles = np.empty((0, 3), dtype=np.float32)
    return edges, obstacles, 0.25, 0.10


def test_valid_inputs_are_contiguous_float32():
    edges, obstacles, radius, spacing = validate_collision_inputs(*valid_inputs())

    assert edges.dtype == np.float32 and edges.flags.c_contiguous
    assert obstacles.dtype == np.float32 and obstacles.flags.c_contiguous
    assert radius == np.float32(0.25)
    assert spacing == np.float32(0.10)


@pytest.mark.parametrize(
    "edges",
    [
        np.zeros((2, 4), dtype=np.float32),
        np.zeros((2, 3, 2), dtype=np.float32),
        np.zeros((2, 2, 3), dtype=np.float32),
    ],
)
def test_invalid_edge_shapes_are_rejected(edges):
    _, obstacles, radius, spacing = valid_inputs()
    with pytest.raises(ValueError, match="Edges must have shape"):
        validate_collision_inputs(edges, obstacles, radius, spacing)


@pytest.mark.parametrize(
    "obstacles",
    [
        np.zeros((3, 2), dtype=np.float32),
        np.zeros((3, 4), dtype=np.float32),
        np.zeros((3,), dtype=np.float32),
    ],
)
def test_invalid_obstacle_shapes_are_rejected(obstacles):
    edges, _, radius, spacing = valid_inputs()
    with pytest.raises(ValueError, match="Obstacles must have shape"):
        validate_collision_inputs(edges, obstacles, radius, spacing)


@pytest.mark.parametrize("radius", [-0.1, np.nan, np.inf, "not-a-number"])
def test_invalid_robot_radius_is_rejected(radius):
    edges, obstacles, _, spacing = valid_inputs()
    with pytest.raises(ValueError):
        validate_collision_inputs(edges, obstacles, radius, spacing)


@pytest.mark.parametrize("spacing", [0.0, -0.1, np.nan, np.inf])
def test_invalid_sample_spacing_is_rejected(spacing):
    edges, obstacles, radius, _ = valid_inputs()
    with pytest.raises(ValueError):
        validate_collision_inputs(edges, obstacles, radius, spacing)


def test_negative_obstacle_radius_is_rejected():
    edges = np.array([[[0.0, 0.0], [1.0, 0.0]]], dtype=np.float32)
    obstacles = np.array([[0.5, 0.0, -0.2]], dtype=np.float32)

    with pytest.raises(ValueError, match="Obstacle radii"):
        validate_collision_inputs(edges, obstacles, 0.25, 0.10)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_non_finite_edge_coordinates_are_rejected(bad_value):
    edges, obstacles, radius, spacing = valid_inputs()
    edges[0, 0, 0] = bad_value

    with pytest.raises(ValueError, match="finite"):
        validate_collision_inputs(edges, obstacles, radius, spacing)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_non_finite_obstacle_values_are_rejected(bad_value):
    edges, _, radius, spacing = valid_inputs()
    obstacles = np.array([[0.5, 0.0, 0.2]], dtype=np.float32)
    obstacles[0, 1] = bad_value

    with pytest.raises(ValueError, match="finite"):
        validate_collision_inputs(edges, obstacles, radius, spacing)


def test_complex_inputs_are_rejected():
    edges = np.array([[[0j, 0j], [1 + 0j, 0j]]])
    obstacles = np.empty((0, 3), dtype=np.float32)

    with pytest.raises(ValueError, match="real numeric"):
        validate_collision_inputs(edges, obstacles, 0.25, 0.10)


def test_public_cpu_checker_uses_the_same_validation():
    edges, obstacles, radius, spacing = valid_inputs()
    edges[0, 0, 0] = np.nan

    with pytest.raises(ValueError, match="finite"):
        check_edges_cpu(edges, obstacles, radius, spacing)
