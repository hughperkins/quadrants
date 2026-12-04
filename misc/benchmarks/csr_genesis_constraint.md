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
   hand-written benchmark code, **not a capability automatically supplied by the PR's matmul**. It uses compile-time
   matrix dimensions and assumes valid buffers, avoiding the PR's runtime shape checks.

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
