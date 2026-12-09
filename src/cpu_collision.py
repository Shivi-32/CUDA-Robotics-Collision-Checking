"""CPU reference implementation for sampled-point collision checking."""

import math

import numpy as np
from numba import njit

from input_validation import validate_collision_inputs


@njit(cache=True)
def _check_edges_cpu_kernel(edges, obstacles, robot_radius, sample_spacing):
    """Compiled numerical loop; inputs are validated by the public wrapper."""
    batch_size = edges.shape[0]
    obstacle_count = obstacles.shape[0]
    valid = np.ones(batch_size, dtype=np.bool_)

    for edge_index in range(batch_size):
        x0 = edges[edge_index, 0, 0]
        y0 = edges[edge_index, 0, 1]
        x1 = edges[edge_index, 1, 0]
        y1 = edges[edge_index, 1, 1]

        dx = x1 - x0
        dy = y1 - y0
        length = math.sqrt(dx * dx + dy * dy)
        steps = max(1, int(math.ceil(length / sample_spacing)))

        for step in range(steps + 1):
            t = step / steps
            px = x0 + t * dx
            py = y0 + t * dy

            for obstacle_index in range(obstacle_count):
                ox = obstacles[obstacle_index, 0]
                oy = obstacles[obstacle_index, 1]
                expanded_radius = robot_radius + obstacles[obstacle_index, 2]

                distance_x = px - ox
                distance_y = py - oy
                distance_squared = (
                    distance_x * distance_x + distance_y * distance_y
                )

                # Contact with the expanded obstacle boundary counts as collision.
                if distance_squared <= expanded_radius * expanded_radius:
                    valid[edge_index] = False
                    break

            if not valid[edge_index]:
                break

    return valid


def check_edges_cpu(edges, obstacles, robot_radius, sample_spacing):
    """Return one Boolean validity flag per candidate edge.

    Inputs use the same validation and float32 normalization as the CUDA
    wrapper so that CPU/GPU comparisons are performed on identical values.
    The geometric test samples both endpoints and intermediate points along
    each edge; it is an approximation to continuous collision detection.
    """
    edge_array, obstacle_array, radius, spacing = validate_collision_inputs(
        edges, obstacles, robot_radius, sample_spacing
    )

    if edge_array.shape[0] == 0:
        return np.empty(0, dtype=np.bool_)

    return _check_edges_cpu_kernel(
        edge_array, obstacle_array, radius, spacing
    )


def run_tests():
    """Run the original deterministic CPU smoke tests."""
    obstacles = np.array([[5.0, 0.0, 1.0]], dtype=np.float32)
    edges = np.array(
        [
            [[0.0, 0.0], [10.0, 0.0]],
            [[0.0, 2.0], [10.0, 2.0]],
            [[5.0, 0.0], [8.0, 0.0]],
            [[0.0, 1.25], [10.0, 1.25]],
        ],
        dtype=np.float32,
    )
    expected = np.array([False, True, False, False], dtype=np.bool_)
    actual = check_edges_cpu(edges, obstacles, 0.25, 0.1)

    if not np.array_equal(actual, expected):
        raise RuntimeError(
            f"CPU collision checker failed: expected {expected}, got {actual}."
        )

    empty_obstacles = np.empty((0, 3), dtype=np.float32)
    if not np.all(check_edges_cpu(edges, empty_obstacles, 0.25, 0.1)):
        raise RuntimeError("CPU checker failed the empty-obstacle test.")

    print("SUCCESS: CPU collision checker smoke tests passed.")


if __name__ == "__main__":
    run_tests()
