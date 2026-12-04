# Genesis-derived constraint sequence

This benchmark compares a sequence taken from the rigid constraint solver, rather than an isolated multiplication.
The implementation is self-contained and uses generated CSR matrices. It does **not** run Genesis or reproduce a
particular robot's contact graph. No production compiler or solver code is modified.

## Source and equations

Source checkout: Genesis commit `fd8897f3b621c3133eab760ec577552463d4592e`,
`genesis/engine/solvers/rigid/constraint/solver.py`:

- `_initialize_Jaref_body` and `_initialize_Jaref_parallel` (lines 6530–6576): `Jaref = J @ qacc - aref`.
- `_func_update_efc_force_body` (line 6056): active constraints and `efc_force = -Jaref * efc_D * active`.
- `_func_update_qfrc_constraint_coop` (line 6129): `qfrc_constraint = J.T @ efc_force`.
- `func_update_gradient_no_solve` (line 6293): `grad = Ma - applied_force - qfrc_constraint`.

`J` is the constraint Jacobian: it maps accelerations of the system's degrees of freedom to constraint accelerations.
`aref` is the reference constraint acceleration. `efc_D` supplies a per-constraint weight.
This extraction includes equality constraints and unilateral contact rows. Equality rows remain active; contact rows
are active when `Jaref < 0`. It omits friction-loss rows, elliptic friction cones, cost reductions, mass multiplication,
line search, factorization, convergence tests, sleeping, and island partitioning. `Ma` and applied forces are inputs.
Every environment is treated as needing a gradient update.

The source's cooperative transpose multiplication reads dense Jacobian storage. Here it is replaced with explicit
CSR for both `J` and `J.T`. Thus this is a proposed sparse version of those equations, not a timing of Genesis's
current storage or cooperative implementation. All matrices are generated; none are extracted from a running scene.

## Four implementations

1. `pr_embedded`: one `@qd.kernel` containing two `qd.matmul` calls and the force and gradient loops.
2. `pr_split`: separate Quadrants launches for the same four stages.
3. `cusparse_split`: two cached, preprocessed cuSPARSE ALG1 calls interleaved with the same Quadrants force and
   gradient kernels. This is an available host-orchestrated implementation, **not** cuSPARSE invoked inside a
   Quadrants kernel. Its timing includes the extra Python calls.
4. `csr_row_fused`: one `@qd.kernel` with two top-level row loops. Each loop performs its sparse dot product and
   adjacent arithmetic in the same thread. It accesses the PR's tensors directly, bypassing `qd.matmul`. This is
   hand-written benchmark code, **not a capability automatically supplied by the PR's matmul**. It uses stored
   matrix dimensions as loop bounds and assumes valid buffers, avoiding the PR's runtime shape checks.

The fused version still writes every intermediate, including `J @ qacc` and generalized force. All four methods
produce and validate the same arrays. It saves extra passes over those arrays but does not remove their storage.

All Quadrants kernels use `fastcache=True`, matching the source Genesis kernel. Arguments and shapes stay stable;
input contents may change. One Quadrants invocation can generate several GPU kernels. Nsight profiling counts the actual offloads and sums
their execution time. GPU duration excludes launch gaps and memory copies; report it separately from wall time.
This helps distinguish GPU work from Python overhead, but does not predict the exact cost of future compiler-side
cuSPARSE integration. No CUDA Graph replay is used by any method.

## Data and measurement

Each batch contains independent environments with different sparse patterns and values. `J` has more rows than
columns. Nonzero row lengths vary from 1 to the case's maximum. Each environment has a random number of active
constraint rows between 75% and 100% of its capacity. Unused rows are empty, with zero reference acceleration.
The first eighth of the row capacity represents equality constraints. Other populated rows represent unilateral
contact constraints. Empty rows have zero force.

Independent matrices are packed into a block-diagonal matrix. This is one operation across the batch, not one launch
per environment. Both backends use the same tensors. The transpose is built once outside timing; both backends use
that same explicit transpose. Assembly, transpose construction/update, compilation, allocation, and cuSPARSE
preprocessing are excluded. This measures repeated work while the sparsity pattern is fixed. A simulation with
changing contacts would also pay assembly and plan-update costs, which this benchmark does not estimate.

Correctness is checked against float64 NumPy for all four intermediate/output arrays, before timing and after
changing acceleration. Buffers are poisoned with NaNs before every check. Tolerance is `rtol=3e-5, atol=1e-5` for
the two-stage product. Seven shuffled timing blocks use synchronization at their boundaries, with no synchronization
between stages. Both runtimes use the default CUDA stream. Values use f32; indices use i32.

The cached adapter now sizes its input and output descriptors separately to support these rectangular matrices.

## Reproduce

Use PR #967 Python sources and a compatible native runtime, as for `csr_native_comparison.py`.

```bash
python misc/benchmarks/csr_genesis_constraint.py --output genesis-constraint.json
nsys profile --trace=cuda --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --output=constraint-profile \
  python misc/benchmarks/csr_genesis_constraint.py --case-id 4 --profile-method pr_embedded
```

Repeat profiling with `pr_split`, `cusparse_split`, and `csr_row_fused`. Each captured region contains 100 warmed
complete sequences. All four methods are compiled and validated before capture begins.

## Recorded results

RTX PRO 6000 Blackwell Server Edition, driver 595.112.07, cuSPARSE version code 12510. PR #967 Python sources
(commit `c7756f171`) over the Quadrants 1.4.0 native wheel (native commit `b2f658e5`). Python 3.12.16, NumPy 2.5.5.
Benchmark commit `a27073f57`. Cluster s3 job 159662. The values below are complete sequence times, in microseconds,
including Python overhead. These are medians of seven blocks, not individually synchronized single-call latencies.

| Batch | DOFs / env | Constraint capacity / env | Max entries / row | PR embedded | PR split | Cached cuSPARSE split | Hand-written row fusion |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 96 | 12 | 123.96 | 154.85 | 48.61 | 106.35 |
| 32 | 64 | 96 | 12 | 123.53 | 154.81 | 48.87 | 105.51 |
| 256 | 64 | 96 | 12 | 122.00 | 153.49 | 48.54 | 104.39 |
| 1024 | 64 | 96 | 12 | 121.40 | 153.34 | 48.29 | 103.74 |
| 256 | 128 | 192 | 24 | 121.59 | 153.62 | 48.12 | 103.96 |
| 256 | 256 | 384 | 48 | 122.25 | 152.43 | 48.58 | 104.17 |

GPU profiles use 100 complete warmed sequences. Kernel times are the sum of device kernel durations divided by 100.
Copy duration is listed separately. Neither includes launch gaps. These are measurements of the listed execution
paths, not predictions of performance after adding compiler-side cuSPARSE invocation.

| Case | Method | GPU kernels / sequence | Kernel time (µs) | Copy time (µs) |
|---:|---|---:|---:|---:|
| 2 | csr_row_fused | 4 | 17.68 | 0.49 |
| 2 | cusparse_split | 8 | 24.37 | 0.92 |
| 2 | pr_embedded | 8 | 36.37 | 0.49 |
| 2 | pr_split | 8 | 35.85 | 1.84 |
| 4 | csr_row_fused | 4 | 17.95 | 0.48 |
| 4 | cusparse_split | 8 | 25.75 | 0.94 |
| 4 | pr_embedded | 8 | 36.64 | 0.47 |
| 4 | pr_split | 8 | 36.20 | 1.90 |
| 5 | csr_row_fused | 4 | 25.74 | 0.49 |
| 5 | cusparse_split | 8 | 35.72 | 1.04 |
| 5 | pr_embedded | 8 | 44.48 | 0.47 |
| 5 | pr_split | 8 | 44.32 | 1.91 |

Case numbers are zero-based table rows. All methods passed float64 reference comparisons for all four arrays,
both before timing and after changing acceleration. The force activation and both sparse products therefore
participate in correctness validation. Full errors and every timing sample are retained below.

[Raw samples and validation](results/csr_genesis_constraint_blackwell.json) ·
[GPU kernel breakdown](results/csr_genesis_constraint_blackwell_profiles.json)

### Interpretation

For case 4 (256 environments, 128 degrees of freedom, 192 constraint slots), GPU kernel time is 36.64 µs for the PR
sequence, 25.75 µs for the cuSPARSE sequence, and 17.95 µs for direct CSR row fusion. Row fusion removes two array
passes and their setup offloads: the profiler records four GPU kernels rather than eight. Each of the two fused
parallel loops still has a serial setup offload. Two source loops therefore do not mean two GPU launches.

This demonstrates an advantage of direct sparse access inside row-wise solver code. The current PR does not
provide that fusion automatically through `qd.matmul`. It also does not establish an inherent advantage of
ndarray-owned storage: a native matrix exposing the same CSR arrays could support the same row loops.

Measured complete-call times still favor cuSPARSE: 48.12 µs versus 121.59 µs for the PR and 103.96 µs for row fusion
in case 4. The combined Quadrants kernels take two sparse objects and ten array arguments. Their host launch path
is significant even with `fastcache=True`. These totals are not a measurement of a larger Genesis kernel that is
already being launched. Conversely, the GPU-only sums do not include launch gaps, so they are not full sequence
latencies. Neither number alone answers the performance of future integrated cuSPARSE dispatch.

The practical result is that row-level fusion is worth exploring for Genesis. Keeping tensor-backed storage permits
both that approach and vendor multiplication. The next production decision needs actual scene sparsity, layout,
and contact-update costs; those are deliberately absent from this generated-data experiment.
