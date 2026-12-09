import numpy as np
from importlib.metadata import version
from numba_cuda_mlir import cuda


@cuda.jit
def vector_add(a, b, output):
    i = cuda.grid(1)

    if i < output.size:
        output[i] = a[i] + b[i]


def main():
    print("Numba-CUDA-MLIR version:", version("numba-cuda-mlir"))

    # Create two arrays with one million elements each.
    n = 1_000_000

    a = np.arange(n, dtype=np.float32)
    b = np.full(n, 2.0, dtype=np.float32)

    # Copy inputs to GPU memory.
    d_a = cuda.to_device(a)
    d_b = cuda.to_device(b)
    d_output = cuda.device_array(n, dtype=np.float32)

    # Configure the CUDA kernel launch.
    threads_per_block = 256
    blocks = (n + threads_per_block - 1) // threads_per_block

    print("Launching CUDA kernel...")
    print("GPU workload:", n, "elements")
    print("Threads per block:", threads_per_block)
    print("Blocks:", blocks)

    # Execute the kernel on the GPU.
    vector_add[blocks, threads_per_block](d_a, d_b, d_output)

    # Wait for GPU computation to finish.
    cuda.synchronize()

    # Copy the result back to the CPU.
    result = d_output.copy_to_host()

    # Verify against the CPU result.
    expected = a + b

    if np.array_equal(result, expected):
        print("\nSUCCESS: CUDA kernel executed correctly!")
        print("First five results:", result[:5])
        print("Last result:", result[-1])
        print("All GPU results match the CPU reference.")
    else:
        raise RuntimeError("CUDA output does not match the CPU reference.")


if __name__ == "__main__":
    main()
