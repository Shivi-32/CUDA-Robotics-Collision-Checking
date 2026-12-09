import csv
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "results" / "benchmarks" / "benchmark_v3_controlled_mixed.csv"
OUT = ROOT / "results" / "plots"
OUT.mkdir(parents=True, exist_ok=True)

with INPUT.open("r", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

if len(rows) != 18:
    raise RuntimeError(
        f"Expected 18 V3 measurements, found {len(rows)}."
    )

batches = [512, 8192, 32768]
obstacle_counts = [10, 50, 100]

for row in rows:
    for key in [
        "batch_size",
        "obstacle_count",
        "speedup",
    ]:
        row[key] = float(row[key])

for scenario in ["controlled", "mixed"]:
    fig, ax = plt.subplots(figsize=(9, 6))

    for obstacle_count in obstacle_counts:
        subset = [
            r for r in rows
            if r["scenario"] == scenario
            and r["obstacle_count"] == obstacle_count
        ]

        subset.sort(key=lambda r: r["batch_size"])

        x = [r["batch_size"] for r in subset]
        y = [r["speedup"] for r in subset]

        ax.plot(
            x, y,
            marker="o",
            label=f"Obstacles = {obstacle_count}"
        )

    ax.axhline(
        y=1.0,
        linestyle="--",
        label="Equal CPU/GPU time"
    )

    ax.set_xscale("log", base=2)
    ax.set_xticks(batches)
    ax.set_xticklabels([str(b) for b in batches])

    ax.set_xlabel("Candidate edges per batch")
    ax.set_ylabel("GPU speedup (CPU time / GPU time)")
    ax.set_ylim(0, 4.5)
    title = (
        "GPU Speedup vs. Batch Size "
        f"({scenario.capitalize()} Workload)"
    )
    ax.set_title(title)

    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    filename = OUT / f"v3_{scenario}_speedup.png"
    fig.savefig(filename, dpi=200)
    plt.close(fig)

    print(f"Created: {filename}")

print("\nBoth V3 graphs generated successfully.")
