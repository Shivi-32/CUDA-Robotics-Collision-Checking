import csv
import time
from pathlib import Path

import numpy as np

from numba_cuda_mlir import cuda
from cpu_collision import _check_edges_cpu_kernel
from input_validation import validate_collision_inputs
from gpu_collision import check_edges_gpu_kernel


# Larger batches to investigate GPU utilization.
BATCH_SIZES = [512, 2048, 8192, 32768]

OBSTACLE_COUNTS = [10, 50, 100]

SAMPLE_SPACINGS = [0.25, 0.10]

REPEATS = 20
RANDOM_SEED = 20261023
ROBOT_RADIUS = 0.25

THREADS_PER_BLOCK = 128

OUTPUT_FILE = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "runs"
    / "benchmark_v2_resident_latest.csv"
)


def generate_data():
    """Generate identical reproducible inputs for CPU and GPU."""

    rng = np.random.default_rng(RANDOM_SEED)

    edges = rng.uniform(
        0.0,
        10.0,
        size=(max(BATCH_SIZES), 2, 2)
    ).astype(np.float32)

    obstacles = np.empty(
        (max(OBSTACLE_COUNTS), 3),
        dtype=np.float32
    )

    obstacles[:, 0] = rng.uniform(
        0.0, 10.0, size=max(OBSTACLE_COUNTS)
    )

    obstacles[:, 1] = rng.uniform(
        0.0, 10.0, size=max(OBSTACLE_COUNTS)
    )

    obstacles[:, 2] = rng.uniform(
        0.12, 0.30, size=max(OBSTACLE_COUNTS)
    )

    return edges, obstacles


def main():
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    all_edges, all_obstacles = generate_data()

    results = []

    total_configs = (
        len(BATCH_SIZES)
        * len(OBSTACLE_COUNTS)
        * len(SAMPLE_SPACINGS)
    )

    config_index = 0

    print("\nCUDA ROBOTICS CASE STUDY")
    print("Benchmark V2: Reused GPU Buffers")
    print("=" * 80)
    print("Timed repetitions:", REPEATS)
    print("Batch sizes:", BATCH_SIZES)
    print("Obstacle counts:", OBSTACLE_COUNTS)
    print("Sampling spacings:", SAMPLE_SPACINGS)
    print("=" * 80)

    for spacing in SAMPLE_SPACINGS:
        for obstacle_count in OBSTACLE_COUNTS:
            for batch_size in BATCH_SIZES:

                config_index += 1

                edges = np.ascontiguousarray(
                    all_edges[:batch_size]
                )

                obstacles = np.ascontiguousarray(
                    all_obstacles[:obstacle_count]
                )
                edges, obstacles, checked_radius, checked_spacing = (
                    validate_collision_inputs(
                        edges, obstacles, ROBOT_RADIUS, spacing
                    )
                )

                blocks = (
                    batch_size + THREADS_PER_BLOCK - 1
                ) // THREADS_PER_BLOCK

                print(
                    f"\n[{config_index}/{total_configs}] "
                    f"Batch={batch_size}, "
                    f"Obstacles={obstacle_count}, "
                    f"Spacing={spacing}"
                )

                # Reference implementation and correctness check.
                cpu_reference = _check_edges_cpu_kernel(
                    edges, obstacles, checked_radius, checked_spacing
                )

                # Upload the fixed obstacle environment once.
                upload_start = time.perf_counter()

                d_obstacles = cuda.to_device(obstacles)

                cuda.synchronize()

                obstacle_upload_ms = (
                    time.perf_counter() - upload_start
                ) * 1000.0

                # Reuse device buffers for all repetitions.
                d_edges = cuda.device_array(
                    edges.shape,
                    dtype=np.float32
                )

                d_valid = cuda.device_array(
                    batch_size,
                    dtype=np.bool_
                )

                host_valid = np.empty(
                    batch_size,
                    dtype=np.bool_
                )

                # Warm up the kernel before timing.
                d_edges.copy_to_device(edges)

                check_edges_gpu_kernel[
                    blocks,
                    THREADS_PER_BLOCK
                ](
                    d_edges,
                    d_obstacles,
                    checked_radius,
                    checked_spacing,
                    d_valid
                )

                warmup_result = d_valid.copy_to_host(
                    host_valid
                ).copy()

                if not np.array_equal(
                    cpu_reference,
                    warmup_result
                ):
                    raise RuntimeError(
                        "CPU/GPU correctness mismatch during warm-up."
                    )

                # CPU timing.
                cpu_times = []

                for _ in range(REPEATS):
                    start = time.perf_counter()

                    cpu_result = _check_edges_cpu_kernel(
                        edges, obstacles, checked_radius, checked_spacing
                    )

                    elapsed = (
                        time.perf_counter() - start
                    ) * 1000.0

                    cpu_times.append(elapsed)

                # GPU steady-state end-to-end batch timing.
                # The obstacle set and GPU buffers are reused.
                gpu_batch_times = []

                for _ in range(REPEATS):
                    start = time.perf_counter()

                    # Transfer this batch to existing GPU memory.
                    d_edges.copy_to_device(edges)

                    # Execute the CUDA kernel.
                    check_edges_gpu_kernel[
                        blocks,
                        THREADS_PER_BLOCK
                    ](
                        d_edges,
                        d_obstacles,
                        checked_radius,
                        checked_spacing,
                        d_valid
                    )

                    # Synchronous copy waits for queued GPU work.
                    d_valid.copy_to_host(host_valid)

                    elapsed = (
                        time.perf_counter() - start
                    ) * 1000.0

                    gpu_batch_times.append(elapsed)

                    if not np.array_equal(
                        cpu_result,
                        host_valid
                    ):
                        raise RuntimeError(
                            "CPU/GPU mismatch during timed execution."
                        )

                # GPU kernel-only timing using CUDA events.
                kernel_times = []

                try:
                    event_start = cuda.event(timing=True)
                    event_end = cuda.event(timing=True)

                    for _ in range(REPEATS):

                        # Input data is already on the GPU.
                        d_edges.copy_to_device(edges)

                        event_start.record()

                        check_edges_gpu_kernel[
                            blocks,
                            THREADS_PER_BLOCK
                        ](
                            d_edges,
                            d_obstacles,
                            checked_radius,
                            checked_spacing,
                            d_valid
                        )

                        event_end.record()
                        event_end.synchronize()

                        kernel_ms = cuda.event_elapsed_time(
                            event_start,
                            event_end
                        )

                        kernel_times.append(kernel_ms)

                except Exception as exc:
                    # Do not lose the complete benchmark if this
                    # package version lacks the event API.
                    print(
                        "Kernel event timing unavailable:",
                        repr(exc)
                    )

                    kernel_times = []

                cpu_median = float(np.median(cpu_times))
                gpu_median = float(np.median(gpu_batch_times))

                cpu_max = float(np.max(cpu_times))
                gpu_max = float(np.max(gpu_batch_times))

                kernel_median = (
                    float(np.median(kernel_times))
                    if kernel_times
                    else float("nan")
                )

                speedup = cpu_median / gpu_median

                time_reduction = (
                    (cpu_median - gpu_median)
                    / cpu_median
                ) * 100.0

                row = {
                    "batch_size": batch_size,
                    "obstacle_count": obstacle_count,
                    "sample_spacing": spacing,
                    "repeats": REPEATS,
                    "obstacle_upload_ms": obstacle_upload_ms,
                    "cpu_median_ms": cpu_median,
                    "cpu_max_ms": cpu_max,
                    "gpu_kernel_median_ms": kernel_median,
                    "gpu_steady_state_median_ms": gpu_median,
                    "gpu_steady_state_max_ms": gpu_max,
                    "speedup": speedup,
                    "time_reduction_percent": time_reduction,
                    "results_match": True,
                }

                results.append(row)

                print(
                    f"CPU median: {cpu_median:.4f} ms"
                )

                print(
                    f"GPU kernel median: {kernel_median:.4f} ms"
                )

                print(
                    f"GPU steady-state batch median: "
                    f"{gpu_median:.4f} ms"
                )

                print(
                    f"Speedup: {speedup:.3f}x | "
                    f"Time reduction: {time_reduction:.2f}%"
                )

                print(
                    f"One-time obstacle upload: "
                    f"{obstacle_upload_ms:.4f} ms"
                )

                print("Correctness: PASS")

    fieldnames = list(results[0].keys())

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    ranked = sorted(
        results,
        key=lambda row: row["speedup"],
        reverse=True
    )

    print("\n" + "=" * 80)
    print("BENCHMARK V2 COMPLETED")
    print("Configurations:", len(results))
    print("Results saved to:", OUTPUT_FILE)
    print("=" * 80)

    print("\nTop five configurations by measured steady-state speedup:")

    for row in ranked[:5]:
        print(
            f"Batch={row['batch_size']:5d}, "
            f"Obstacles={row['obstacle_count']:3d}, "
            f"Spacing={row['sample_spacing']:.2f}, "
            f"Speedup={row['speedup']:.3f}x"
        )


if __name__ == "__main__":
    main()
