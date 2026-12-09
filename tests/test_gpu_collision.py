"""CUDA tests; skipped automatically when the optional CUDA runtime is absent."""

import numpy as np
import pytest

pytest.importorskip("numba_cuda_mlir", reason="Optional CUDA dependency is not installed")

from numba_cuda_mlir import cuda

if not cuda.is_available():
    pytest.skip("No usable CUDA device is available", allow_module_level=True)

from cpu_collision import check_edges_cpu
from gpu_collision import check_edges_gpu


def test_gpu_matches_cpu_for_reference_cases():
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

    np.testing.assert_array_equal(gpu_result, cpu_result)


def test_gpu_handles_empty_batch_without_kernel_launch():
    edges = np.empty((0, 2, 2), dtype=np.float32)
    obstacles = np.empty((0, 3), dtype=np.float32)

    result = check_edges_gpu(edges, obstacles, 0.25, 0.1)

    assert result.shape == (0,)
    assert result.dtype == np.bool_


def test_gpu_and_cpu_agree_for_zero_length_edges():
    edges = np.array(
        [[[0.0, 0.0], [0.0, 0.0]], [[3.0, 0.0], [3.0, 0.0]]],
        dtype=np.float32,
    )
    obstacles = np.array([[0.0, 0.0, 0.5]], dtype=np.float32)

    np.testing.assert_array_equal(
        check_edges_gpu(edges, obstacles, 0.25, 0.1),
        check_edges_cpu(edges, obstacles, 0.25, 0.1),
    )
