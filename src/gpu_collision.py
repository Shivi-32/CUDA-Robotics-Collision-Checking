"""CUDA implementation for sampled-point collision checking."""

import math

import numpy as np
from numba_cuda_mlir import cuda

from input_validation import validate_collision_inputs


@cuda.jit
def check_edges_gpu_kernel(edges, obstacles, robot_radius, sample_spacing, valid):
    """Check one candidate edge per CUDA thread."""
    edge_index = cuda.grid(1)

    if edge_index < edges.shape[0]:
        edge_is_valid = True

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

            for obstacle_index in range(obstacles.shape[0]):
                ox = obstacles[obstacle_index, 0]
                oy = obstacles[obstacle_index, 1]
                expanded_radius = robot_radius + obstacles[obstacle_index, 2]

                distance_x = px - ox
                distance_y = py - oy
                distance_squared = (
                    distance_x * distance_x + distance_y * distance_y
                )

                if distance_squared <= expanded_radius * expanded_radius:
                    edge_is_valid = False
                    break

            if not edge_is_valid:
                break

        valid[edge_index] = edge_is_valid


def check_edges_gpu(edges, obstacles, robot_radius, sample_spacing):
    """Validate, transfer, execute the CUDA kernel and return validity flags."""
    edge_array, obstacle_array, radius, spacing = validate_collision_inputs(
        edges, obstacles, robot_radius, sample_spacing
    )

    if edge_array.shape[0] == 0:
        return np.empty(0, dtype=np.bool_)

    device_edges = cuda.to_device(edge_array)
    device_obstacles = cuda.to_device(obstacle_array)
    device_valid = cuda.device_array(edge_array.shape[0], dtype=np.bool_)

    threads_per_block = 128
    blocks_per_grid = (edge_array.shape[0] + threads_per_block - 1) // threads_per_block

    check_edges_gpu_kernel[blocks_per_grid, threads_per_block](
        device_edges,
        device_obstacles,
        radius,
        spacing,
        device_valid,
    )

    # A synchronous copy ensures the returned array is ready for the caller.
    return device_valid.copy_to_host()


def run_tests():
    """Run deterministic CUDA correctness checks against expected CPU results."""
    from cpu_collision import check_edges_cpu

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

    cpu_result = check_edges_cpu(edges, obstacles, 0.25, 0.1)
    gpu_result = check_edges_gpu(edges, obstacles, 0.25, 0.1)

    if not np.array_equal(cpu_result, gpu_result):
        raise RuntimeError(
            f"CPU/GPU mismatch: CPU={cpu_result}, GPU={gpu_result}."
        )

    print("SUCCESS: CUDA collision checker matches the CPU reference.")


if __name__ == "__main__":
    run_tests()
