# Changelog

## Repository cleanup and reliability pass

- Added a project README, setup instructions, experiment notes, architecture notes and research references.
- Added separate CPU and CUDA dependency files.
- Added a `.gitignore` for virtual environments, Python bytecode, Numba caches and local tooling files.
- Renamed and grouped the historical V1, V2 and V3 CSVs without changing their contents.
- Retained the V2 plots, final V3 plots and intermediate V3 plot drafts in clearly named locations.
- Added shared validation and float32 normalization for the public CPU and GPU collision-checker functions.
- Added tests for the original collision cases, empty batches, empty obstacle sets, zero-length edges, contact at an endpoint, integer inputs and invalid data.
- Added optional CUDA tests that skip when the CUDA package or a usable CUDA device is unavailable.
- Changed benchmark scripts to save new runs under `results/runs/`, protecting the archived benchmark CSVs.
- Updated V2 and V3 benchmark timing to validate inputs before timed repetitions and measure the compiled CPU numerical loop, matching the GPU timing boundary more closely.

The historical benchmark CSVs are retained as supplied reference data. They have not been regenerated or overwritten by this maintenance pass.
