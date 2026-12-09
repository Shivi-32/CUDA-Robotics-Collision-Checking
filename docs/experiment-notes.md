# Experiment and reproduction notes

## Archived results

The CSV files in `results/benchmarks/` are the supplied historical measurements:

- `benchmark_v1.csv`: initial CPU/GPU comparison.
- `benchmark_v2_resident.csv`: V2 steady-state benchmark with reusable GPU data.
- `benchmark_v3_controlled_mixed.csv`: V3 controlled and mixed workloads; 18 configurations.

These files are retained as reference data. New benchmark runs are written to `results/runs/`.

## V3 design

- Batch sizes: 512, 8,192 and 32,768 candidate edges.
- Obstacle counts: 10, 50 and 100.
- Workloads: controlled (no collision; full scans) and mixed (colliding and collision-free edges; early exit possible).
- Robot radius: 0.25.
- Sample spacing: 0.10.
- Repetitions: 10 per CPU/GPU configuration; medians are reported.
- CUDA launch: 128 threads per block; one thread per edge.

## Timing boundary

GPU batch time includes the candidate-edge host-to-device copy, kernel launch/execution, and result copy-back. Obstacle upload and buffer allocation are outside the repeated timed loop. Kernel-only time is captured separately where CUDA event timing is available. The one-time obstacle-upload field in the historical CSV can include first-use CUDA initialization costs; it should not be interpreted as a clean isolated transfer benchmark.

## Validation changes in this repository revision

The public CPU and GPU checker interfaces now share input validation and float32 normalization. V2 and V3 benchmark scripts validate inputs before timing and call the compiled CPU numerical loop directly during the timed CPU repetitions. This avoids including Python-side input validation in CPU timings while the GPU benchmark times the device-copy/kernel/copy-back path. The preserved CSV baselines are not rewritten by this maintenance change; future run files are written separately under `results/runs/`.

Because the checker wrapper and benchmark timing boundary have been cleaned up, new reruns should be treated as a new software revision. Do not expect every measurement to match the archived CSV exactly.

## Known reproducibility gaps

The original records do not identify the host CPU model, preserve every individual timing repetition, or document the mapping between the two random seeds and workload labels outside the source script. Hardware, driver, GPU clock state and system load also affect timings.
