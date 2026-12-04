"""Compare an embedded PR #967 matmul with split Quadrants and cached cuSPARSE.

Synthetic workload: x = 0.5*p; y = A*x; residual = p - 0.1*y.
One Python kernel call does not necessarily mean one GPU kernel; use --profile-method to inspect offloads.
Setup, allocation, compilation and cuSPARSE preprocessing are excluded. All methods reuse their buffers.
"""

import argparse
import ctypes as C
import json
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import quadrants as qd

from csr_cusparse_cached import CASES, CachedSpMV, bind, check
from csr_native_comparison import apply_csr, upload


@qd.kernel
def prepare(p: qd.types.NDArray, x: qd.types.NDArray):
    for i in range(p.shape[0]):
        x[i, 0] = 0.5 * p[i, 0]


@qd.kernel
def finish(p: qd.types.NDArray, y: qd.types.NDArray, residual: qd.types.NDArray):
    for i in range(p.shape[0]):
        residual[i, 0] = p[i, 0] - 0.1 * y[i, 0]


@qd.kernel
def embedded(a: qd.linalg.SparseMatrix, p: qd.types.NDArray, x: qd.types.NDArray,
             y: qd.types.NDArray, residual: qd.types.NDArray):
    for i in range(p.shape[0]):
        x[i, 0] = 0.5 * p[i, 0]
    qd.matmul(a, x, out=y)
    for i in range(p.shape[0]):
        residual[i, 0] = p[i, 0] - 0.1 * y[i, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--samples', type=int, default=7)
    parser.add_argument('--case-id', type=int)
    parser.add_argument('--profile-method', choices=['pr_embedded', 'pr_split', 'cusparse_split'])
    parser.add_argument('--profile-repeats', type=int, default=100)
    args = parser.parse_args()
    qd.init(arch=qd.cuda, enable_fallback=False, fast_math=False, offline_cache=False)
    report = dict(source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  host=platform.node(), python=platform.python_version(), numpy=np.__version__,
                  gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version',
                                               '--format=csv,noheader'], text=True).strip(), results=[])
    for case_id, (batch, n, degree) in enumerate(CASES):
        if args.case_id is not None and args.case_id != case_id:
            continue
        rng = np.random.default_rng(967 + batch + n)
        rows = batch * n
        offsets = np.arange(rows + 1, dtype=np.int32) * degree
        columns = np.empty((rows, degree), dtype=np.int32)
        for row in range(rows):
            columns[row] = np.sort(rng.choice(n, degree, replace=False)) + (row // n) * n
        values = rng.uniform(-1, 1, (rows, degree)).astype(np.float32)
        source = rng.uniform(-1, 1, (rows, 1)).astype(np.float32)
        rp, ci, vv = upload(offsets, qd.i32), upload(columns.ravel(), qd.i32), upload(values.ravel(), qd.f32)
        a = qd.linalg.SparseMatrix.from_csr(rp, ci, vv, shape=(rows, rows))
        p = upload(source, qd.f32)
        x, y, residual = [qd.ndarray(qd.f32, shape=(rows, 1)) for _ in range(3)]
        # Both runtimes use the default CUDA stream. No intermediate host synchronization is required.
        plan = CachedSpMV(rp, ci, vv, x, y, algorithm=2, preprocess=True)

        def split_pr():
            prepare(p, x)
            apply_csr(a, x, y)
            finish(p, y, residual)

        def split_cusparse():
            prepare(p, x)
            plan()
            finish(p, y, residual)

        methods = dict(pr_embedded=lambda: embedded(a, p, x, y, residual),
                       pr_split=split_pr, cusparse_split=split_cusparse)

        def validate(data):
            product = (values.astype(np.float64) * (0.5 * data[:, 0])[columns]).sum(axis=1)
            reference = data[:, 0].astype(np.float64) - 0.1 * product
            errors = {}
            p.from_numpy(data)
            for name, call in methods.items():
                # Poison intermediates to catch missing stages or accidental reuse of another method's result.
                for buffer in (x, y, residual):
                    buffer.fill(float('nan'))
                call()
                qd.sync()
                actual = residual.to_numpy()[:, 0]
                np.testing.assert_allclose(actual, reference, rtol=2e-5, atol=2e-6, err_msg=name)
                errors[name] = float(np.max(np.abs(actual-reference)))
            return errors

        errors = validate(source)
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
                                  repetitions=args.profile_repeats, max_abs_errors=errors)), flush=True)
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
            changed_errors = validate(source * np.float32(-0.25))
            result = dict(case_id=case_id, batch=batch, n=n, degree=degree, max_abs_errors=errors,
                          changed_input_errors=changed_errors, repeats=repeats, samples_us=samples,
                          median_us={k: float(np.median(v)) for k, v in samples.items()},
                          cusparse_version=plan.version, scratch_bytes=plan.scratch_bytes)
            report['results'].append(result)
            if args.output:
                args.output.write_text(json.dumps(report, indent=2))
            print(json.dumps(result), flush=True)
        plan.close()
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
