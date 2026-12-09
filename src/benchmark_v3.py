import csv
import time
from pathlib import Path

import numpy as np

from numba_cuda_mlir import cuda
from cpu_collision import _check_edges_cpu_kernel
from input_validation import validate_collision_inputs
from gpu_collision import check_edges_gpu_kernel


# Compact experimental design
BATCH_SIZES = [512, 8192, 32768]
OBSTACLE_COUNTS = [10, 50, 100]
SAMPLE_SPACING = 0.10

REPEATS = 10
ROBOT_RADIUS = 0.25
THREADS_PER_BLOCK = 128

OUTPUT_FILE = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "runs"
    / "benchmark_v3_latest.csv"
)


def generate_scenario(kind, seed):
    """Generate reproducible controlled or mixed workloads."""

    rng = np.random.default_rng(seed)

    max_batch = max(BATCH_SIZES)
    max_obstacles = max(OBSTACLE_COUNTS)

    edges = rng.uniform(
        0.0, 10.0, size=(max_batch, 2, 2)
    ).astype(np.float32)

    obstacles = np.empty(
        (max_obstacles, 3), dtype=np.float32
    )

    obstacles[:, 0] = rng.uniform(
        0.0, 10.0, size=max_obstacles
    )

    obstacles[:, 2] = rng.uniform(
        0.12, 0.30, size=max_obstacles
    )

    if kind == "controlled":
        # All edges remain in the lower part of the workspace.
        edges[:, :, 1] = rng.uniform(
            0.5, 2.0, size=(max_batch, 2)
        )

        # Obstacles remain far above every candidate edge.
        obstacles[:, 1] = rng.uniform(
            7.0, 9.0, size=max_obstacles
        )

    elif kind == "mixed":
        # Edge coordinates and obstacle centres span the workspace.
        obstacles[:, 1] = rng.uniform(
            0.0, 10.0, size=max_obstacles
        )

    else:
        raise ValueError("Unknown scenario.")

    return edges, obstacles


def median_ms(values):
    return float(np.median(values))


def main():
    OUTPUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    scenarios = [
        ("controlled", 20261024),
        ("mixed", 20261025),
    ]

    results = []
    total = (
        len(scenarios)
        * len(BATCH_SIZES)
        * len(OBSTACLE_COUNTS)
    )

    index = 0

    print("\nCUDA ROBOTICS CASE STUDY")
    print("Benchmark V3: Controlled vs Mixed Workloads")
    print("=" * 78)
    print("Configurations:", total)
    print("Repetitions:", REPEATS)
    print("Sampling spacing:", SAMPLE_SPACING)
    print("=" * 78)

    for scenario, seed in scenarios:
        all_edges, all_obstacles = generate_scenario(
            scenario, seed
        )

        for obstacle_count in OBSTACLE_COUNTS:
            obstacles = np.ascontiguousarray(
                all_obstacles[:obstacle_count]
            )

            # Validate and normalize the static obstacle set before timing.
            _, obstacles, checked_radius, checked_spacing = (
                validate_collision_inputs(
                    np.empty((0, 2, 2), dtype=np.float32),
                    obstacles, ROBOT_RADIUS, SAMPLE_SPACING
                )
            )

            # Upload the unchanged obstacle set once.
            upload_start = time.perf_counter()

            d_obstacles = cuda.to_device(obstacles)
            cuda.synchronize()

            obstacle_upload_ms = (
                time.perf_counter() - upload_start
            ) * 1000.0

            for batch_size in BATCH_SIZES:
                index += 1

                edges = np.ascontiguousarray(
                    all_edges[:batch_size]
                )
                edges, checked_obstacles, checked_radius, checked_spacing = (
                    validate_collision_inputs(
                        edges, obstacles, checked_radius, checked_spacing
                    )
                )

                blocks = (
                    batch_size + THREADS_PER_BLOCK - 1
                ) // THREADS_PER_BLOCK

                print(
                    f"\n[{index}/{total}] "
                    f"Scenario={scenario}, "
                    f"Batch={batch_size}, "
                    f"Obstacles={obstacle_count}"
                )

                # CPU reference and correctness baseline.
                cpu_reference = _check_edges_cpu_kernel(
                    edges, checked_obstacles, checked_radius, checked_spacing
                )

                collision_fraction = float(
                    np.mean(~cpu_reference)
                )

                # Allocate reusable device and host buffers.
                d_edges = cuda.device_array(
                    edges.shape, dtype=np.float32
                )

                d_valid = cuda.device_array(
                    batch_size, dtype=np.bool_
                )

                host_valid = np.empty(
                    batch_size, dtype=np.bool_
                )

                # Warm-up: initialize and validate the GPU kernel.
                d_edges.copy_to_device(edges)

                check_edges_gpu_kernel[
                    blocks, THREADS_PER_BLOCK
                ](
                    d_edges,
                    d_obstacles,
                    checked_radius,
                    checked_spacing,
                    d_valid
                )

                d_valid.copy_to_host(host_valid)

                if not np.array_equal(
                    cpu_reference, host_valid
                ):
                    raise RuntimeError(
                        "CPU/GPU mismatch during warm-up."
                    )

                # CPU timing
                cpu_times = []

                for _ in range(REPEATS):
                    start = time.perf_counter()

                    cpu_result = _check_edges_cpu_kernel(
                        edges, checked_obstacles, checked_radius, checked_spacing
                    )

                    elapsed = (
                        time.perf_counter() - start
                    ) * 1000.0

                    cpu_times.append(elapsed)

                # GPU steady-state end-to-end timing.
                # Obstacle data and buffers are reused.
                gpu_times = []

                for _ in range(REPEATS):
                    start = time.perf_counter()

                    d_edges.copy_to_device(edges)

                    check_edges_gpu_kernel[
                        blocks, THREADS_PER_BLOCK
                    ](
                        d_edges,
                        d_obstacles,
                        checked_radius,
                        checked_spacing,
                        d_valid
                    )

                    # Copy-back waits for the result.
                    d_valid.copy_to_host(host_valid)

                    elapsed = (
                        time.perf_counter() - start
                    ) * 1000.0

                    gpu_times.append(elapsed)

                    if not np.array_equal(
                        cpu_result, host_valid
                    ):
                        raise RuntimeError(
                            "CPU/GPU mismatch during timing."
                        )

                # Kernel-only timing using CUDA events.
                kernel_times = []

                try:
                    start_event = cuda.event(timing=True)
                    end_event = cuda.event(timing=True)

                    for _ in range(REPEATS):
                        start_event.record()

                        check_edges_gpu_kernel[
                            blocks, THREADS_PER_BLOCK
                        ](
                            d_edges,
                            d_obstacles,
                            checked_radius,
                            checked_spacing,
                            d_valid
                        )

                        end_event.record()
                        end_event.synchronize()

                        elapsed = cuda.event_elapsed_time(
                            start_event, end_event
                        )

                        kernel_times.append(elapsed)

                except Exception as exc:
                    print(
                        "Kernel timing unavailable:",
                        repr(exc)
                    )

                    kernel_times = []

                cpu_median = median_ms(cpu_times)
                gpu_median = median_ms(gpu_times)

                kernel_median = (
                    median_ms(kernel_times)
                    if kernel_times
                    else float("nan")
                )

                speedup = cpu_median / gpu_median

                reduction = (
                    (cpu_median - gpu_median)
                    / cpu_median
                ) * 100.0

                row = {
                    "scenario": scenario,
                    "batch_size": batch_size,
                    "obstacle_count": obstacle_count,
                    "sample_spacing": SAMPLE_SPACING,
                    "repetitions": REPEATS,
                    "collision_fraction": collision_fraction,
                    "obstacle_upload_ms": obstacle_upload_ms,
                    "cpu_median_ms": cpu_median,
                    "gpu_kernel_median_ms": kernel_median,
                    "gpu_end_to_end_median_ms": gpu_median,
                    "speedup": speedup,
                    "time_reduction_percent": reduction,
                    "results_match": True,
                }

                results.append(row)

                print(
                    f"Collision fraction: "
                    f"{collision_fraction:.3f}"
                )

                print(
                    f"CPU median: {cpu_median:.4f} ms"
                )

                print(
                    f"GPU kernel median: {kernel_median:.4f} ms"
                )

                print(
                    f"GPU end-to-end median: "
                    f"{gpu_median:.4f} ms"
                )

                print(
                    f"Speedup: {speedup:.3f}x | "
                    f"Time reduction: {reduction:.2f}%"
                )

                print("Correctness: PASS")

    # Save the experiment without overwriting V1 or V2.
    with OUTPUT_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 78)
    print("BENCHMARK V3 COMPLETED")
    print("Configurations:", len(results))
    print("Results saved to:", OUTPUT_FILE)
    print("=" * 78)

    for scenario in ("controlled", "mixed"):
        subset = [
            row for row in results
            if row["scenario"] == scenario
        ]

        best = max(subset, key=lambda row: row["speedup"])

        print(
            f"\nBest {scenario} result: "
            f"Batch={best['batch_size']}, "
            f"Obstacles={best['obstacle_count']}, "
            f"Speedup={best['speedup']:.3f}x"
        )


if __name__ == "__main__":
    main()
