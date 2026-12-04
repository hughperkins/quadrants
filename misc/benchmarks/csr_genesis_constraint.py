"""Genesis-derived constraint force/gradient sequence; synthetic batched CSR inputs.

See csr_genesis_constraint.md for exact source provenance, scope, and commands.
"""

import argparse
import ctypes as C
import hashlib
import json
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import quadrants as qd

from csr_cusparse_cached import CachedSpMV, bind, check
from csr_native_comparison import upload

CASES = [(1, 64, 96, 12), (32, 64, 96, 12), (256, 64, 96, 12),
         (1024, 64, 96, 12), (256, 128, 192, 24), (256, 256, 384, 48)]
METHODS = ['pr_embedded', 'pr_split', 'cusparse_split', 'csr_row_fused']


@qd.kernel(fastcache=True)
def apply_csr(a: qd.linalg.SparseMatrix, x: qd.types.NDArray, y: qd.types.NDArray):
    qd.matmul(a, x, out=y)

@qd.func
def force_value(ja, aref, diagonal, equality):
    residual = ja - aref
    active = (equality != 0) or (residual < 0)
    return -residual * diagonal * active


@qd.func
def force_loop(ja, aref, diagonal, equality, force):
    for i in range(force.shape[0]):
        force[i, 0] = force_value(ja[i, 0], aref[i, 0], diagonal[i, 0], equality[i, 0])


@qd.func
def gradient_loop(ma, applied, generalized_force, gradient):
    for i in range(gradient.shape[0]):
        gradient[i, 0] = ma[i, 0] - applied[i, 0] - generalized_force[i, 0]


@qd.kernel(fastcache=True)
def compute_force(ja: qd.types.NDArray, aref: qd.types.NDArray, diagonal: qd.types.NDArray,
                  equality: qd.types.NDArray, force: qd.types.NDArray):
    force_loop(ja, aref, diagonal, equality, force)


@qd.kernel(fastcache=True)
def compute_gradient(ma: qd.types.NDArray, applied: qd.types.NDArray,
                     generalized_force: qd.types.NDArray, gradient: qd.types.NDArray):
    gradient_loop(ma, applied, generalized_force, gradient)


@qd.kernel(fastcache=True)
def embedded(j: qd.linalg.SparseMatrix, jt: qd.linalg.SparseMatrix,
             qacc: qd.types.NDArray, aref: qd.types.NDArray, diagonal: qd.types.NDArray,
             equality: qd.types.NDArray, ma: qd.types.NDArray, applied: qd.types.NDArray,
             ja: qd.types.NDArray, force: qd.types.NDArray, generalized_force: qd.types.NDArray,
             gradient: qd.types.NDArray):
    qd.matmul(j, qacc, out=ja)
    force_loop(ja, aref, diagonal, equality, force)
    qd.matmul(jt, force, out=generalized_force)
    gradient_loop(ma, applied, generalized_force, gradient)


@qd.kernel(fastcache=True)
def row_fused(j: qd.linalg.SparseMatrix, jt: qd.linalg.SparseMatrix,
              qacc: qd.types.NDArray, aref: qd.types.NDArray, diagonal: qd.types.NDArray,
              equality: qd.types.NDArray, ma: qd.types.NDArray, applied: qd.types.NDArray,
              ja: qd.types.NDArray, force: qd.types.NDArray, generalized_force: qd.types.NDArray,
              gradient: qd.types.NDArray):
    # An explicit alternative, not the PR's qd.matmul implementation. Static dimensions are known at compilation.
    for row in range(j.rows):
        total = qd.f32(0.0)
        for entry in range(j.row_ptr[row], j.row_ptr[row + 1]):
            total += j.values[entry] * qacc[j.col_idx[entry], 0]
        ja[row, 0] = total
        force[row, 0] = force_value(total, aref[row, 0], diagonal[row, 0], equality[row, 0])
    for row in range(jt.rows):
        total = qd.f32(0.0)
        for entry in range(jt.row_ptr[row], jt.row_ptr[row + 1]):
            total += jt.values[entry] * force[jt.col_idx[entry], 0]
        generalized_force[row, 0] = total
        gradient[row, 0] = ma[row, 0] - applied[row, 0] - total


def make_case(batch, dofs, constraints, max_degree):
    rng = np.random.default_rng(967 + batch + dofs)
    lengths, indices = [], []
    equalities = np.zeros((batch * constraints, 1), dtype=np.int32)
    aref = rng.uniform(-1, 1, (batch * constraints, 1)).astype(np.float32)
    for env in range(batch):
        active_rows = int(rng.integers(3 * constraints // 4, constraints + 1))
        for row in range(constraints):
            degree = int(rng.integers(1, max_degree + 1)) if row < active_rows else 0
            lengths.append(degree)
            indices.extend(np.sort(rng.choice(dofs, degree, replace=False)) + env * dofs)
            equalities[env * constraints + row, 0] = int(row < constraints // 8)
            if row >= active_rows:
                aref[env * constraints + row, 0] = 0
    offsets = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
    indices = np.asarray(indices, dtype=np.int32)
    values = rng.uniform(-1, 1, len(indices)).astype(np.float32)
    row_ids = np.repeat(np.arange(batch * constraints, dtype=np.int32), lengths)
    # Explicit transpose gives both implementations identical non-transposed CSR operations.
    order = np.argsort(indices, kind='stable')
    t_offsets = np.concatenate(([0], np.cumsum(np.bincount(indices, minlength=batch * dofs)))).astype(np.int32)
    t_indices, t_values = row_ids[order], values[order]
    qacc, ma, applied = [rng.uniform(-1, 1, (batch * dofs, 1)).astype(np.float32) for _ in range(3)]
    diagonal = rng.uniform(0.1, 2, (batch * constraints, 1)).astype(np.float32)
    return (offsets, indices, values, t_offsets, t_indices, t_values,
            qacc, aref, diagonal, equalities, ma, applied, row_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--samples', type=int, default=7)
    parser.add_argument('--case-id', type=int)
    parser.add_argument('--profile-method', choices=METHODS)
    parser.add_argument('--profile-repeats', type=int, default=100)
    args = parser.parse_args()
    qd.init(arch=qd.cuda, enable_fallback=False, fast_math=False, offline_cache=False)
    report = dict(source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  host=platform.node(), python=platform.python_version(), numpy=np.__version__,
                  gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version',
                                               '--format=csv,noheader'], text=True).strip(), results=[])
    for case_id, (batch, dofs, constraints, max_degree) in enumerate(CASES):
        if args.case_id is not None and args.case_id != case_id:
            continue
        data = make_case(batch, dofs, constraints, max_degree)
        rp, ci, values, trp, tci, tv, q, ref, diag, eq, mass, app, row_ids = data
        j_arrays = [upload(v, qd.i32 if i < 2 else qd.f32) for i, v in enumerate((rp, ci, values))]
        jt_arrays = [upload(v, qd.i32 if i < 2 else qd.f32) for i, v in enumerate((trp, tci, tv))]
        j = qd.linalg.SparseMatrix.from_csr(*j_arrays, shape=(batch * constraints, batch * dofs))
        jt = qd.linalg.SparseMatrix.from_csr(*jt_arrays, shape=(batch * dofs, batch * constraints))
        qacc, aref, diagonal, equality, ma, applied = [upload(v, qd.i32 if i == 3 else qd.f32)
                                                      for i, v in enumerate((q, ref, diag, eq, mass, app))]
        ja, force = [qd.ndarray(qd.f32, shape=(batch * constraints, 1)) for _ in range(2)]
        generalized_force, gradient = [qd.ndarray(qd.f32, shape=(batch * dofs, 1)) for _ in range(2)]
        plans = [CachedSpMV(*j_arrays, qacc, ja, preprocess=True),
                 CachedSpMV(*jt_arrays, force, generalized_force, preprocess=True)]
        kernel_args = (j, jt, qacc, aref, diagonal, equality, ma, applied, ja, force, generalized_force, gradient)

        def split(use_vendor):
            if use_vendor:
                plans[0]()
            else:
                apply_csr(j, qacc, ja)
            compute_force(ja, aref, diagonal, equality, force)
            if use_vendor:
                plans[1]()
            else:
                apply_csr(jt, force, generalized_force)
            compute_gradient(ma, applied, generalized_force, gradient)

        methods = dict(pr_embedded=lambda: embedded(*kernel_args), pr_split=lambda: split(False),
                       cusparse_split=lambda: split(True), csr_row_fused=lambda: row_fused(*kernel_args))

        def validate(q_data):
            expected_ja = np.zeros(batch * constraints, dtype=np.float64)
            np.add.at(expected_ja, row_ids, values.astype(np.float64) * q_data[ci, 0].astype(np.float64))
            residual = expected_ja - ref[:, 0].astype(np.float64)
            expected_force = -residual * diag[:, 0] * ((eq[:, 0] != 0) | (residual < 0))
            expected_generalized = np.zeros(batch * dofs, dtype=np.float64)
            np.add.at(expected_generalized, ci, values.astype(np.float64) * expected_force[row_ids])
            expected_gradient = mass[:, 0].astype(np.float64) - app[:, 0] - expected_generalized
            qacc.from_numpy(q_data)
            errors = {}
            for name, call in methods.items():
                for buffer in (ja, force, generalized_force, gradient):
                    buffer.fill(float('nan'))
                call()
                qd.sync()
                errors[name] = {}
                for label, buffer, expected in zip(('ja', 'force', 'generalized_force', 'gradient'),
                                                  (ja, force, generalized_force, gradient),
                                                  (expected_ja, expected_force, expected_generalized, expected_gradient)):
                    actual = buffer.to_numpy()[:, 0]
                    np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=1e-5, err_msg=f'{name}: {label}')
                    errors[name][label] = float(np.max(np.abs(actual - expected)))
            return errors

        errors = validate(q)
        for call in methods.values():
            for _ in range(20):
                call()
        qd.sync()
        if args.profile_method:
            cuda = C.CDLL('libcuda.so.1')
            check(bind(cuda, 'cuProfilerStart', [])())
            for _ in range(args.profile_repeats):
                methods[args.profile_method]()
            qd.sync()
            check(bind(cuda, 'cuProfilerStop', [])())
            print(json.dumps(dict(case_id=case_id, method=args.profile_method,
                                  repetitions=args.profile_repeats, errors=errors)), flush=True)
        else:
            repeats = {}
            for name, call in methods.items():
                qd.sync()
                start = time.perf_counter()
                for _ in range(10):
                    call()
                qd.sync()
                repeats[name] = max(20, min(20000, int(0.15 / ((time.perf_counter()-start)/10))))
            samples = {name: [] for name in methods}
            order_rng = random.Random(967)
            for _ in range(args.samples):
                order = list(methods)
                order_rng.shuffle(order)
                for name in order:
                    qd.sync()
                    start = time.perf_counter()
                    for _ in range(repeats[name]):
                        methods[name]()
                    qd.sync()
                    samples[name].append((time.perf_counter()-start)*1e6/repeats[name])
            changed_errors = validate(q * np.float32(-0.25))
            result = dict(case_id=case_id, batch=batch, dofs=dofs, constraints=constraints, max_degree=max_degree,
                          nnz=len(ci), empty_rows=int(np.sum(np.diff(rp) == 0)), errors=errors,
                          changed_input_errors=changed_errors, repeats=repeats, samples_us=samples,
                          median_us={k: float(np.median(v)) for k, v in samples.items()},
                          input_sha256=hashlib.sha256(b''.join(v.tobytes() for v in data)).hexdigest(),
                          cusparse_version=plans[0].version)
            report['results'].append(result)
            if args.output:
                args.output.write_text(json.dumps(report, indent=2))
            print(json.dumps(dict(case_id=case_id, median_us=result['median_us'])), flush=True)
        for plan in plans:
            plan.close()
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
