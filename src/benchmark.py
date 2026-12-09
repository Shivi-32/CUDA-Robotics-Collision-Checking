import csv
import time
from pathlib import Path

import numpy as np

from cpu_collision import check_edges_cpu
from gpu_collision import check_edges_gpu


# Experimental configurations
BATCH_SIZES = [32, 128, 512, 2048]
OBSTACLE_COUNTS = [10, 50, 100]
SAMPLE_SPACINGS = [0.25, 0.10]

REPEATS = 20
RANDOM_SEED = 20261023

ROBOT_RADIUS = 0.25

OUTPUT_FILE = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "runs"
    / "benchmark_v1_latest.csv"
)


def generate_data():
    """Generate reproducible edges and circular obstacles."""

    rng = np.random.default_rng(RANDOM_SEED)

    max_batch = max(BATCH_SIZES)
    max_obstacles = max(OBSTACLE_COUNTS)

    # Generate candidate edges within a 10 x 10 workspace.
    edges = rng.uniform(
        0.0,
        10.0,
        size=(max_batch, 2, 2)
    ).astype(np.float32)

    # Each obstacle is represented by center_x, center_y, radius.
    obstacles = np.empty(
        (max_obstacles, 3),
        dtype=np.float32
    )

    obstacles[:, 0] = rng.uniform(
        0.0, 10.0, size=max_obstacles
    )

    obstacles[:, 1] = rng.uniform(
        0.0, 10.0, size=max_obstacles
    )

    obstacles[:, 2] = rng.uniform(
        0.12, 0.30, size=max_obstacles
    )

    return edges, obstacles


def measure_ms(function, *args):
    """Measure one completed function call in milliseconds."""

    start = time.perf_counter()

    result = function(*args)

    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return result, elapsed_ms


def main():
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    edges_all, obstacles_all = generate_data()

    results = []

    total_configs = (
        len(BATCH_SIZES)
        * len(OBSTACLE_COUNTS)
        * len(SAMPLE_SPACINGS)
    )

    config_number = 0

    print("\nCUDA ROBOTICS CASE STUDY")
    print("CPU vs GPU Collision-Checking Benchmark")
    print("=" * 85)
    print("Timed repetitions per configuration:", REPEATS)
    print("Random seed:", RANDOM_SEED)
    print("GPU timing includes transfers and synchronization.")
    print("=" * 85)

    for spacing in SAMPLE_SPACINGS:
        for obstacle_count in OBSTACLE_COUNTS:
            for batch_size in BATCH_SIZES:

                config_number += 1

                edges = edges_all[:batch_size]
                obstacles = obstacles_all[:obstacle_count]

                print(
                    f"\n[{config_number}/{total_configs}] "
                    f"Batch={batch_size}, "
                    f"Obstacles={obstacle_count}, "
                    f"Spacing={spacing}"
                )

                # Warm-up and correctness verification.
                # This excludes first-call compilation from timing.
                cpu_result = check_edges_cpu(
                    edges,
                    obstacles,
                    ROBOT_RADIUS,
                    spacing
                )

                gpu_result = check_edges_gpu(
                    edges,
                    obstacles,
                    ROBOT_RADIUS,
                    spacing
                )

                if not np.array_equal(cpu_result, gpu_result):
                    raise RuntimeError(
                        "CPU/GPU mismatch detected. "
                        "Benchmark stopped."
                    )

                cpu_times = []
                gpu_times = []

                # Measure the compiled CPU implementation.
                for _ in range(REPEATS):
                    _, elapsed = measure_ms(
                        check_edges_cpu,
                        edges,
                        obstacles,
                        ROBOT_RADIUS,
                        spacing
                    )

                    cpu_times.append(elapsed)

                # Measure the GPU wrapper end to end.
                # The wrapper includes input transfers,
                # kernel execution, synchronization,
                # and copying results back to the CPU.
                for _ in range(REPEATS):
                    gpu_result, elapsed = measure_ms(
                        check_edges_gpu,
                        edges,
                        obstacles,
                        ROBOT_RADIUS,
                        spacing
                    )

                    gpu_times.append(elapsed)

                # Verify outputs after timed execution too.
                if not np.array_equal(cpu_result, gpu_result):
                    raise RuntimeError(
                        "CPU/GPU mismatch after timing."
                    )

                cpu_median = float(np.median(cpu_times))
                cpu_max = float(np.max(cpu_times))

                gpu_median = float(np.median(gpu_times))
                gpu_max = float(np.max(gpu_times))

                speedup = cpu_median / gpu_median

                reduction = (
                    (cpu_median - gpu_median)
                    / cpu_median
                ) * 100.0

                row = {
                    "batch_size": batch_size,
                    "obstacle_count": obstacle_count,
                    "sample_spacing": spacing,
                    "repeats": REPEATS,
                    "cpu_median_ms": cpu_median,
                    "cpu_max_ms": cpu_max,
                    "gpu_end_to_end_median_ms": gpu_median,
                    "gpu_end_to_end_max_ms": gpu_max,
                    "speedup": speedup,
                    "time_reduction_percent": reduction,
                    "results_match": True,
                }

                results.append(row)

                print(
                    f"CPU median: {cpu_median:.4f} ms | "
                    f"GPU end-to-end median: {gpu_median:.4f} ms"
                )

                print(
                    f"Speedup: {speedup:.3f}x | "
                    f"Time reduction: {reduction:.2f}%"
                )

                print("Correctness: PASS")

    # Write all experimental measurements to CSV.
    fieldnames = [
        "batch_size",
        "obstacle_count",
        "sample_spacing",
        "repeats",
        "cpu_median_ms",
        "cpu_max_ms",
        "gpu_end_to_end_median_ms",
        "gpu_end_to_end_max_ms",
        "speedup",
        "time_reduction_percent",
        "results_match",
    ]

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

    print("\n" + "=" * 85)
    print("BENCHMARK COMPLETED")
    print("Configurations:", len(results))
    print("Timed repetitions per configuration:", REPEATS)
    print("Results saved to:", OUTPUT_FILE)
    print("=" * 85)

    # Show the configurations with the highest measured speedup.
    ranked = sorted(
        results,
        key=lambda item: item["speedup"],
        reverse=True
    )

    print("\nTop 5 configurations by measured speedup:")

    for row in ranked[:5]:
        print(
            f"Batch={row['batch_size']:4d}, "
            f"Obstacles={row['obstacle_count']:3d}, "
            f"Spacing={row['sample_spacing']:.2f}, "
            f"Speedup={row['speedup']:.3f}x"
        )


if __name__ == "__main__":
    main()
