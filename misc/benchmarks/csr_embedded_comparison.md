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

## Recorded Blackwell run

Measured on an RTX PRO 6000 Blackwell Server Edition, driver 595.112.07, using PR Python sources over the Quadrants
1.4.0 native wheel. Python 3.12.16; NumPy 2.5.5; cuSPARSE version code 12510. Benchmark commit `84ad263f8`.
Cluster s3 job 159290 on rtx-132-037. All eight cases passed reference checks before and after input changes.

Times are microseconds per complete three-stage operation, including host overhead. Smaller is better.

| Batch | Rows per matrix | Entries per row | PR embedded | PR split | Cached cuSPARSE split |
|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 8 | 74.95 | 93.35 | 37.53 |
| 1 | 512 | 16 | 73.65 | 91.57 | 37.44 |
| 32 | 128 | 8 | 73.39 | 91.70 | 36.82 |
| 256 | 128 | 8 | 74.29 | 92.33 | 37.04 |
| 1024 | 128 | 8 | 72.71 | 90.79 | 36.63 |
| 256 | 512 | 16 | 73.65 | 91.72 | 36.79 |
| 32 | 512 | 128 | 73.47 | 91.24 | 36.88 |
| 1 | 131072 | 16 | 73.80 | 91.67 | 61.42 |

For the batch of 256 matrices with 512 rows and 16 entries per row, Nsight Systems recorded 100 operations:

| Method | GPU kernels per operation | Sum of GPU kernel time per operation (µs) |
|---|---:|---:|
| cusparse_split | 6 | 27.62 |
| pr_embedded | 5 | 30.41 |
| pr_split | 6 | 31.20 |

Embedding saves Python calls, but does not fuse this workload into one GPU kernel. The embedded version launches
five kernels: a serial setup, preparation, another serial setup, multiplication, and residual computation.
The split versions each launch six kernels. Cached cuSPARSE still wins this workload.

These GPU totals exclude memory-copy time and launch gaps. The workload has only lightweight preparation and
residual stages. It does not establish the result for a full Genesis solver, CUDA Graph replay, or custom GPU fusion.

[Raw timing samples and correctness errors](results/csr_embedded_blackwell.json) ·
[GPU kernel breakdown](results/csr_embedded_blackwell_profiles.json)
