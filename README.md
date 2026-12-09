# GPU-Accelerated Collision Checking for Robotics Path Planning

This project is a CUDA experiment I built to find out when moving a repeated collision-checking task from the CPU to the GPU is actually worthwhile. It compares a Numba-compiled CPU checker with a CUDA implementation in a simple 2D environment containing a disc-shaped robot and circular obstacles.

**Scope:** the code checks candidate edges for collisions. It does not implement a complete RRT or RRT-Connect planner, so the speedups reported here apply to the collision-checking component only.

## What the program does

A candidate edge is a straight-line movement between two points. The checker samples points along that edge and tests each point against the obstacles. The CPU and GPU implementations use the same rule and return one Boolean value per edge: `True` if the edge is clear, and `False` if a sampled point collides.

The GPU version uses a straightforward mapping: **one CUDA thread checks one candidate edge**. Threads work on different edges at the same time. Within each thread, the sample points and obstacles are checked in sequence, and checking stops as soon as a collision is found.

The repository includes:

- A Numba-compiled CPU reference implementation.
- A CUDA kernel implemented with `numba-cuda-mlir`.
- Shared input validation and float32 input normalization.
- Smoke tests and automated CPU/GPU consistency tests.
- Three benchmark versions, their CSV results, and generated plots.

## Collision model

The robot is modelled as a disc with radius `robot_radius`. Each obstacle is stored as `(center_x, center_y, obstacle_radius)`. For collision checking, the obstacle radius is expanded by the robot radius. A sampled point `p = (x, y)` is considered in collision when

\[
(x-o_x)^2 + (y-o_y)^2 \leq (r_{robot}+r_{obstacle})^2.
\]

For an edge from `p0` to `p1`, the program calculates its length and selects

```text
m = max(1, ceil(edge_length / sample_spacing))
```

It checks `m + 1` points, including both endpoints. Contact with the expanded obstacle boundary counts as a collision.

This is sampled collision checking, not an exact continuous segment-to-circle test. A sufficiently narrow obstacle could lie between two sample points. Reducing `sample_spacing` makes the sampling denser, but also increases the amount of work.

## How the CUDA kernel is organised

The edge array has shape `(B, 2, 2)`, where `B` is the number of candidate edges. Each edge contains its two 2D endpoints. The obstacle array has shape `(N, 3)`, containing each obstacle's centre and radius.

A CUDA thread uses its global index to select one edge, calculates the sample locations, checks them against the obstacles, and writes one validity flag. The V3 benchmark uses 128 threads per block. This keeps the mapping easy to follow and avoids coordinating several threads on the same edge. The trade-off is that the inner loops are sequential, and different edge lengths or collision locations can make threads in a warp do different amounts of work.

## V3 benchmark

V3 is the main benchmark discussed in the project report. It combines two workload patterns, three batch sizes and three obstacle counts:

| Setting | Values |
|---|---|
| Workload | Controlled and mixed |
| Candidate edges per batch | 512, 8,192 and 32,768 |
| Obstacles | 10, 50 and 100 |
| Timed repetitions | 10 per CPU/GPU configuration |
| Robot radius | 0.25 |
| Sample spacing | 0.10 |

In the **controlled workload**, the candidate edges are placed away from the obstacles. No edge collides, so every sample is checked against the full obstacle list. This gives a repeatable full-scan workload.

In the **mixed workload**, edges and obstacles are distributed through a 10 × 10 workspace. Some edges collide and others do not. When a collision is found, the corresponding check can stop early. The amount of work therefore depends on where the first collision occurs, not just on how many obstacles are present.

### What is included in the GPU timing?

The reported GPU batch time includes:

1. Copying the candidate-edge batch from host memory to device memory.
2. Launching and executing the CUDA kernel.
3. Copying the validity flags back to the host.

The result copy provides the synchronization point. The obstacle array is uploaded once and reused, and device buffers are allocated outside the repeated timing loop. Those one-time setup costs are excluded from the reported batch time. Kernel-only time is recorded separately; it is **not** used as the denominator for the reported speedup.

Speedup is calculated as:

```text
speedup = median CPU time / median GPU batch time
```

### V3 results

All 18 configurations produced matching CPU and GPU validity flags. The measured speedup ranges were:

| Batch size | Controlled workload | Mixed workload | Observation |
|---:|---:|---:|---|
| 512 | 0.339×–0.854× | 0.316×–0.477× | GPU slower in all six cases |
| 8,192 | 2.062×–3.104× | 1.315×–2.895× | GPU faster in all six cases |
| 32,768 | 2.775×–4.123× | 1.637×–3.931× | GPU faster in all six cases |

The best controlled result was **4.123×**, with 32,768 edges and 100 obstacles. The CPU median was 219.4627 ms and the GPU batch median was 53.2338 ms.

The best mixed result was **3.931×**, with 32,768 edges and 10 obstacles. The CPU median was 27.2191 ms and the GPU batch median was 6.9248 ms.

The small-batch results matter as much as the best numbers. At 512 edges, launch and data-transfer costs were larger than the benefit of parallel execution. In the mixed workload, more obstacles did not always mean more work: an edge that collides early can skip many later checks.

These are measurements from the recorded V3 run. Results from a new machine or a different run may vary with hardware, drivers, clock state and system load. The original V1, V2 and V3 CSV files are kept under `results/benchmarks/`; new benchmark runs are written under `results/runs/` so the archived measurements are not overwritten.

### Benchmark graphs

**Controlled workload**

![GPU speedup versus batch size for the controlled workload](results/plots/v3_controlled_speedup.png)

**Mixed workload**

![GPU speedup versus batch size for the mixed workload](results/plots/v3_mixed_speedup.png)

## Repository layout

```text
CUDA-Robotics-Collision-Checking/
├── README.md
├── CHANGELOG.md
├── requirements.txt
├── requirements-gpu.txt
├── pytest.ini
├── .gitignore
├── src/
│   ├── input_validation.py
│   ├── cpu_collision.py
│   ├── gpu_collision.py
│   ├── gpu_smoke_test.py
│   ├── benchmark.py
│   ├── benchmark_resident.py
│   ├── benchmark_v3.py
│   ├── generate_plots.py
│   └── generate_v3_plots.py
├── tests/
│   ├── conftest.py
│   ├── test_input_validation.py
│   ├── test_cpu_collision.py
│   └── test_gpu_collision.py
├── results/
│   ├── benchmarks/  # Preserved V1, V2 and V3 CSV files
│   ├── plots/       # Benchmark figures and archived plots
│   └── runs/        # Output from new benchmark runs
├── docs/
│   ├── architecture.md
│   └── experiment-notes.md
└── research/
    └── references.md
```

## Setup

The CPU checker and CPU tests can run without a CUDA-capable GPU. The GPU checker requires a compatible NVIDIA driver and the CUDA-enabled package used by this project.

### Windows PowerShell: CPU environment

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Install the CUDA package

```powershell
python -m pip install -r requirements-gpu.txt
```

The development machine used for the recorded benchmark had an NVIDIA GeForce RTX 3050 with 6 GB of VRAM, Python 3.13.5, NumPy 2.5.4, Numba 0.68.0 and `numba-cuda-mlir` 0.6.0. The driver reported CUDA Version 13.1. Other systems may need a different compatible driver or package combination.

## Run the tests

From the repository root:

```powershell
# CPU checker smoke test
python src\cpu_collision.py

# Automated test suite
python -m pytest -q

# CUDA smoke test (requires a working CUDA setup)
python src\gpu_smoke_test.py

# Compare the GPU checker with the CPU reference (requires CUDA)
python src\gpu_collision.py
```

If CUDA is unavailable, GPU-specific tests are skipped; the CPU and input-validation tests can still run.

## Run the benchmarks

Run these scripts on a machine with a working CUDA environment:

```powershell
python src\benchmark.py
python src\benchmark_resident.py
python src\benchmark_v3.py
```

New output files are written to `results/runs/`. The CSV files in `results/benchmarks/` are the preserved reference results and are not overwritten by the benchmark scripts.

To regenerate the plots from the archived CSV files:

```powershell
python src\generate_plots.py
python src\generate_v3_plots.py
```

## Validation and test coverage

The shared validation code checks array dimensions, real numeric data types, finite coordinates, float32 representability, non-negative radii and positive sample spacing. Both public checker interfaces convert valid inputs to contiguous float32 arrays. Empty edge batches return an empty Boolean array without launching a CUDA kernel.

The tests cover ordinary collision cases as well as empty batches, empty obstacle sets, zero-length edges, endpoint contact, integer inputs, invalid dimensions, negative radii, invalid spacing, non-finite coordinates and complex-valued input. GPU consistency tests run when a usable CUDA device is available.

## Limitations and possible next steps

The current implementation is a useful starting point, but there are several things it does not answer yet:

- It checks edges supplied to it; it does not build or search an RRT/RRT-Connect tree.
- Point sampling can miss a narrow obstacle between samples.
- Parallelism is across edges. The samples and obstacles for one edge are still processed sequentially.
- V3 reuses obstacle data. A system that frequently updates its map would need to include the extra transfer cost.
- The original run notes do not include the host CPU model or every individual timing sample.
- The benchmarks do not measure path quality, clearance, planning success or end-to-end planner latency.

Useful follow-up work would be to add an exact segment-to-circle test, record every timing repetition and hardware detail, compare block sizes, and eventually integrate the checker into a complete planner.

## References

The papers and technical documentation used for the project are listed in [`research/references.md`](research/references.md).
