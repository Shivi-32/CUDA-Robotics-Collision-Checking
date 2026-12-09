# GPU-Accelerated Collision Checking for Robotics Path Planning

A CUDA case study that compares a compiled CPU reference with a GPU implementation of sampled-point collision checking in a two-dimensional workspace.

> **Scope:** This repository implements and benchmarks the collision-checking component. It does not implement a complete RRT or RRT-Connect planner. The reported speedups must not be interpreted as full-planner speedups.

## Why this project?

Sampling-based motion planners examine many possible connections between configurations. Before a candidate connection can be accepted, the planner needs to determine whether it intersects an obstacle. Separate edge checks can be evaluated independently, making them a useful target for GPU parallelism.

This project uses a simple mapping: **one CUDA thread checks one candidate edge**. The CPU reference and GPU kernel use the same geometric rule so that their validity flags can be compared directly.

## What is implemented

- A Numba-compiled CPU reference checker.
- A CUDA kernel using `numba-cuda-mlir`.
- Shared input validation and float32 normalization for both public checker interfaces.
- Collision checking for a disc-shaped robot and circular obstacles in 2D.
- Controlled and mixed benchmark workloads.
- V1, V2 and V3 historical benchmark CSVs, with the final V3 graphs.
- Automated CPU tests and optional GPU-versus-CPU consistency tests.

## Collision model

The robot is represented by a disc of radius `robot_radius`. Each obstacle is represented by `(center_x, center_y, obstacle_radius)`. The obstacle is expanded by the robot radius. A sampled point `p = (x, y)` collides with an expanded obstacle centred at `(ox, oy)` when:

\[
(x-o_x)^2 + (y-o_y)^2 \leq (r_{robot}+r_{obstacle})^2.
\]

For an edge from `p0` to `p1`, the implementation chooses `m = max(1, ceil(edge_length / sample_spacing))` intervals and checks both endpoints and all intermediate sample points. Touching the expanded obstacle boundary counts as a collision. A check stops at the first detected collision.

This is **sampled collision checking**, not exact continuous segment collision detection. A narrow obstacle can fall between adjacent samples. Reducing `sample_spacing` increases the number of checks but does not change the method into an exact geometric test.

## CUDA mapping

The host provides an edge array with shape `(B, 2, 2)` and an obstacle array with shape `(N, 3)`. Each active CUDA thread calculates its edge index, reads the edge endpoints, samples that edge, loops through the obstacles, and writes one Boolean validity flag. The benchmark launch configuration uses 128 threads per block.

Parallelism is across candidate edges. The sampled-point and obstacle loops remain sequential within each thread. Different edge lengths and collision locations can therefore create unequal work and branch divergence within a warp.

## V3 benchmark design

V3 covers 18 configurations:

| Factor | Values |
|---|---|
| Workload | Controlled, mixed |
| Candidate-edge batch size | 512, 8,192, 32,768 |
| Obstacle count | 10, 50, 100 |
| Timed repetitions | 10 per CPU/GPU configuration |
| Robot radius | 0.25 |
| Sample spacing | 0.10 |

In the **controlled workload**, candidate edges are kept away from the obstacles. Every edge therefore completes its full sample-and-obstacle scan. In the **mixed workload**, edges and obstacles occupy the same 10-by-10 workspace; some edges collide and can stop checking early.

The reported GPU batch time includes copying candidate edges to the device, kernel execution, and copying validity flags back to the host. The obstacle array is uploaded once for reuse, and device buffers are allocated outside the repeated timing loop. Those one-time setup costs are therefore excluded from the reported steady-state GPU batch time. Input validation is also performed before the timed repetitions; the CPU timer covers the compiled numerical loop, while the GPU timer covers the edge copy, kernel and result copy-back. Kernel-only timing is recorded separately.

## Reference V3 findings

The archived V3 data in `results/benchmarks/benchmark_v3_controlled_mixed.csv` contain all 18 configurations. CPU and GPU validity flags matched in every recorded configuration.

| Batch size | Controlled speedup range | Mixed speedup range | Observation |
|---:|---:|---:|---|
| 512 | 0.339×–0.854× | 0.316×–0.477× | GPU slower in all six cases |
| 8,192 | 2.062×–3.104× | 1.315×–2.895× | GPU faster in all six cases |
| 32,768 | 2.775×–4.123× | 1.637×–3.931× | GPU faster in all six cases |

The best controlled result was **4.123×** at 32,768 edges and 100 obstacles. The best mixed result was **3.931×** at 32,768 edges and 10 obstacles. The small-batch results are important: GPU launch and data-transfer overheads outweighed the available parallel work at 512 edges.

The controlled and mixed workloads behave differently because a mixed-workload edge can terminate at its first detected collision. Obstacle count alone therefore does not determine how much work each edge performs.

The numbers above are historical measurements from the supplied project run. New runs may differ with software versions, hardware, clock state and system load. The new scripts save outputs under `results/runs/` so they do not overwrite the archived CSVs.

## Repository layout

```text
CUDA-Robotics-Collision-Checking/
├── README.md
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
│   ├── benchmarks/       # Preserved V1, V2 and V3 CSV baselines
│   ├── plots/            # Curated V2/V3 plots and archived drafts
│   └── runs/             # New benchmark output files
├── docs/
│   ├── architecture.md
│   └── experiment-notes.md
└── research/
    └── references.md
```

## Setup

The CPU checker and CPU tests can be used without a CUDA-enabled GPU. The GPU implementation requires an NVIDIA GPU with a compatible driver and the CUDA-enabled Python package used by this project.

### Windows PowerShell: CPU environment

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Install the CUDA dependency

```powershell
python -m pip install -r requirements-gpu.txt
```

The original development setup used an NVIDIA GeForce RTX 3050 with 6 GB of VRAM, Python 3.13.5, NumPy 2.5.4, Numba 0.68.0, `numba-cuda-mlir` 0.6.0, and a driver reporting CUDA Version 13.1. A different computer may require a compatible driver or package combination.

## Run the checks

From the repository root:

```powershell
# CPU smoke test
python src\cpu_collision.py

# Full automated suite
python -m pytest -q

# CUDA smoke test (requires a working CUDA environment)
python src\gpu_smoke_test.py

# CPU/GPU collision-checker smoke test (requires a working CUDA environment)
python src\gpu_collision.py
```

When CUDA is unavailable, the GPU test module is skipped automatically; CPU and input-validation tests still run.

## Run benchmarks and regenerate plots

Run a benchmark only on a CUDA-capable machine:

```powershell
python src\benchmark.py
python src\benchmark_resident.py
python src\benchmark_v3.py
```

New outputs are written under `results/runs/`. The archived V1/V2/V3 CSVs in `results/benchmarks/` are preserved reference data and are not overwritten by these scripts.

Regenerate the archived V2 and V3 plots with:

```powershell
python src\generate_plots.py
python src\generate_v3_plots.py
```

The plot scripts read the preserved benchmark CSVs in `results/benchmarks/` and write figures to `results/plots/`.

## Validation and test coverage

The shared validation layer checks array shapes, real numeric types, finite coordinates, float32 representability, non-negative robot and obstacle radii, and positive sample spacing. CPU and GPU public functions normalize inputs to contiguous float32 arrays before execution. Empty batches are supported and return an empty Boolean array without launching a CUDA kernel.

The automated tests cover the original collision cases, empty batches, empty obstacle sets, zero-length edges, endpoint contact, integer inputs, invalid dimensions, negative radii, non-positive spacing, non-finite coordinates and complex-valued input. GPU consistency tests run only when the CUDA package and a usable device are available.

## Limitations and next steps

- The prototype checks candidate edges but does not implement a complete RRT/RRT-Connect planner.
- The sampled-point predicate can miss obstacles between samples.
- The current GPU mapping parallelizes across edges, not across samples or obstacles within one edge.
- The V3 timing reuses obstacle data; frequent environment updates would add transfer costs.
- The original run notes do not identify the host CPU model or preserve every individual timing repetition.
- The experiments do not measure path length, clearance, planning success rate or end-to-end planner latency.

Useful extensions include an exact segment-to-circle test, additional block-size experiments, raw per-repetition timing logs, hardware metadata capture and eventual integration with a complete planner.

## Research references

See [`research/references.md`](research/references.md) for the sources used to position the project in GPU-accelerated robotic planning research.

## License and team ownership

No open-source license is included in this initial repository. Before making the repository public, confirm that all team members agree to publish the code and choose a license that matches the team's and institution's requirements.
