import csv
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_DIR / "results" / "benchmarks" / "benchmark_v2_resident.csv"
PLOT_DIR = PROJECT_DIR / "results" / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Read the measurements from Benchmark V2.
with INPUT_FILE.open("r", newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise RuntimeError("Benchmark CSV contains no measurements.")

# Convert numeric columns.
for row in rows:
    for column in [
        "batch_size",
        "obstacle_count",
        "sample_spacing",
        "cpu_median_ms",
        "gpu_kernel_median_ms",
        "gpu_steady_state_median_ms",
        "speedup",
    ]:
        row[column] = float(row[column])

# Use the finer sampling configuration for these two figures.
spacing = 0.10

selected = [
    row for row in rows
    if abs(row["sample_spacing"] - spacing) < 1e-9
]

if not selected:
    raise RuntimeError("No results found for spacing 0.10.")

batches = sorted(set(row["batch_size"] for row in selected))
obstacle_counts = sorted(
    set(row["obstacle_count"] for row in selected)
)

# --------------------------------------------
# Graph 1: CPU vs GPU end-to-end execution time
# --------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

for obstacle_count in obstacle_counts:
    subset = sorted(
        [
            row for row in selected
            if row["obstacle_count"] == obstacle_count
        ],
        key=lambda row: row["batch_size"]
    )

    x = [row["batch_size"] for row in subset]
    cpu = [row["cpu_median_ms"] for row in subset]
    gpu = [
        row["gpu_steady_state_median_ms"]
        for row in subset
    ]

    ax.plot(
        x, cpu,
        marker="o",
        label=f"CPU, obstacles={int(obstacle_count)}"
    )

    ax.plot(
        x, gpu,
        marker="s",
        linestyle="--",
        label=f"GPU end-to-end, obstacles={int(obstacle_count)}"
    )

ax.set_xlabel("Candidate edges per batch")
ax.set_ylabel("Median execution time (ms)")
ax.set_title(
    "CPU vs GPU Collision-Checking Time (Spacing = 0.10)"
)

# A logarithmic scale makes small and large workloads easier to compare.
ax.set_yscale("log")

ax.grid(True, which="both", linestyle="--", alpha=0.4)
ax.legend(fontsize=8)
fig.tight_layout()

graph1 = PLOT_DIR / "v2_cpu_vs_gpu_execution_time.png"
fig.savefig(graph1, dpi=200)
plt.close(fig)

# --------------------------------------------
# Graph 2: Speedup vs batch size
# --------------------------------------------

fig, ax = plt.subplots(figsize=(9, 6))

for obstacle_count in obstacle_counts:
    subset = sorted(
        [
            row for row in selected
            if row["obstacle_count"] == obstacle_count
        ],
        key=lambda row: row["batch_size"]
    )

    x = [row["batch_size"] for row in subset]
    speedups = [row["speedup"] for row in subset]

    ax.plot(
        x, speedups,
        marker="o",
        label=f"Obstacles={int(obstacle_count)}"
    )

# A speedup of 1 means CPU and GPU take equal time.
ax.axhline(
    y=1.0,
    linestyle="--",
    label="Equal CPU/GPU execution time"
)

ax.set_xlabel("Candidate edges per batch")
ax.set_ylabel("GPU speedup (CPU time / GPU end-to-end time)")
ax.set_title("GPU Speedup vs Batch Size (Spacing = 0.10)")

ax.set_xscale("log", base=2)
ax.set_xticks(batches)
ax.set_xticklabels([str(int(value)) for value in batches])

ax.grid(True, which="both", linestyle="--", alpha=0.4)
ax.legend()
fig.tight_layout()

graph2 = PLOT_DIR / "v2_gpu_speedup_vs_batch_size.png"
fig.savefig(graph2, dpi=200)
plt.close(fig)

print("\nGRAPHS GENERATED SUCCESSFULLY")
print("----------------------------------------")
print("Graph 1:", graph1)
print("Graph 2:", graph2)
print("----------------------------------------")
print("Source data:", INPUT_FILE)
