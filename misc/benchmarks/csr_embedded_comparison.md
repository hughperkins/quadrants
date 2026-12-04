# Embedded sparse multiplication comparison

This benchmark compares the same three-stage workload:

```python
x = 0.5 * p
y = A @ x
residual = p - 0.1 * y
```

- `pr_embedded`: one `@qd.kernel` containing preparation, the PR's `qd.matmul`, and the residual loop.
- `pr_split`: three separate Quadrants kernel calls.
- `cusparse_split`: Quadrants preparation, cached/preprocessed cuSPARSE ALG1, then a Quadrants residual kernel.

This separates the benefit of fewer Python calls from the sparse multiplication implementation.
**One Quadrants kernel invocation need not be one GPU kernel.** Use the profiler to count the generated offloads.
This is a synthetic solver-like operation, not a Genesis solver benchmark or a complete iterative solve.

Batches contain distinct independent matrices packed into one block-diagonal CSR matrix. Each matrix has one
right-hand-side vector. Both implementations use the same CSR and vector buffers. All buffers and cuSPARSE state
are retained. Setup, compilation and preprocessing are outside timing. Both runtimes use the default CUDA stream;
there is no host synchronization between stages. Each timing block ends with synchronization.

Correctness is checked against float64 NumPy before timing and after changing the input. Intermediate buffers are
filled with NaNs before each validation to detect missing stages. Seven shuffled timing blocks are measured.

Use the Python sources of PR #967 with a compatible native runtime, as in `csr_native_comparison.py`:

```bash
python misc/benchmarks/csr_embedded_comparison.py --output embedded.json
nsys profile --trace=cuda --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --output=embedded-profile \
  python misc/benchmarks/csr_embedded_comparison.py --case-id 5 --profile-method pr_embedded
```

Repeat profiling with `pr_split` and `cusparse_split`. The captured region contains 100 warmed operations by default.
Report total GPU kernel duration divided by 100 alongside wall time. Do not interpret the sum of GPU durations as
end-to-end latency: it omits launch gaps. This script does not use CUDA Graph capture or hand-written fused CSR code.
