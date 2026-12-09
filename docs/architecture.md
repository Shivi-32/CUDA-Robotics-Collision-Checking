# Component architecture

The implementation measures a collision-checking component, not a complete planner.

```mermaid
flowchart LR
    A[Candidate edge batch] --> B[Shared input validation]
    C[Obstacle array] --> B
    B --> D[CPU reference checker]
    B --> E[Host-to-device edge copy]
    C --> F[Obstacle data uploaded once and reused]
    E --> G[CUDA kernel: one thread per edge]
    F --> G
    G --> H[Device validity flags]
    H --> I[Device-to-host result copy]
    D --> J[CPU/GPU result comparison]
    I --> J
    J --> K[Correctness and timing summary]
```

For each repeated GPU batch, the measured time includes the edge copy, kernel launch/execution and result copy-back. Obstacle upload and device-buffer allocation occur outside the repeated timing loop. The CPU reference is measured separately on the same normalized inputs.

No search tree, nearest-neighbour structure, steering operation, RRT-Connect connection attempt or route extraction is executed by this prototype.
