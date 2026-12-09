"""Deterministic tests for the CPU collision checker."""

import numpy as np

from cpu_collision import check_edges_cpu


ROBOT_RADIUS = 0.25
SAMPLE_SPACING = 0.10


def test_reference_collision_cases():
    obstacles = np.array([[5.0, 0.0, 1.0]], dtype=np.float32)
    edges = np.array(
        [
            [[0.0, 0.0], [10.0, 0.0]],       # crosses obstacle
            [[0.0, 2.0], [10.0, 2.0]],       # avoids obstacle
            [[5.0, 0.0], [8.0, 0.0]],         # starts inside
            [[0.0, 1.25], [10.0, 1.25]],      # tangential contact
        ],
        dtype=np.float32,
    )

    expected = np.array([False, True, False, False], dtype=np.bool_)
    np.testing.assert_array_equal(
        check_edges_cpu(edges, obstacles, ROBOT_RADIUS, SAMPLE_SPACING),
        expected,
    )


def test_empty_batch_returns_empty_boolean_array():
    edges = np.empty((0, 2, 2), dtype=np.float32)
    obstacles = np.empty((0, 3), dtype=np.float32)

    result = check_edges_cpu(edges, obstacles, ROBOT_RADIUS, SAMPLE_SPACING)

    assert result.shape == (0,)
    assert result.dtype == np.bool_


def test_empty_obstacle_list_marks_all_edges_valid():
    edges = np.array(
        [[[0.0, 0.0], [1.0, 1.0]], [[-2.0, 1.0], [3.0, 4.0]]],
        dtype=np.float32,
    )
    obstacles = np.empty((0, 3), dtype=np.float32)

    result = check_edges_cpu(edges, obstacles, ROBOT_RADIUS, SAMPLE_SPACING)

    np.testing.assert_array_equal(result, [True, True])


def test_zero_length_edge_is_checked():
    edges = np.array(
        [
            [[0.0, 0.0], [0.0, 0.0]],
            [[3.0, 0.0], [3.0, 0.0]],
        ],
        dtype=np.float32,
    )
    obstacles = np.array([[0.0, 0.0, 0.5]], dtype=np.float32)

    result = check_edges_cpu(edges, obstacles, ROBOT_RADIUS, SAMPLE_SPACING)

    np.testing.assert_array_equal(result, [False, True])


def test_endpoint_contact_counts_as_collision():
    edges = np.array([[[0.0, 0.0], [1.0, 0.0]]], dtype=np.float32)
    # The expanded radius is 1.0; the endpoint is exactly one unit away.
    obstacles = np.array([[2.0, 0.0, 0.75]], dtype=np.float32)

    result = check_edges_cpu(edges, obstacles, ROBOT_RADIUS, SAMPLE_SPACING)

    assert result.tolist() == [False]


def test_integer_inputs_are_normalized_and_supported():
    edges = np.array([[[0, 0], [1, 0]]], dtype=np.int32)
    obstacles = np.empty((0, 3), dtype=np.int64)

    result = check_edges_cpu(edges, obstacles, ROBOT_RADIUS, SAMPLE_SPACING)

    assert result.tolist() == [True]
