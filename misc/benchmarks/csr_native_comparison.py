"""Matched native/borrowed CSR SpMV, including independent environments as block-diagonal matrices.

Run from a checkout of PR #967 (c7756f171) using its Python sources and the Quadrants 1.4.0 native wheel:
  python misc/benchmarks/csr_native_comparison.py --arch cpu --threads 8 --output results.json
  python misc/benchmarks/csr_native_comparison.py --arch cuda --output results.json
Compilation, matrix construction, uploads, downloads, and correctness checks are excluded from timed blocks.
Each block ends with qd.sync(). No per-operation sync is added. All inputs remain fixed during timing.
"""

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import quadrants as qd


@qd.kernel
def assemble(builder: qd.types.sparse_matrix_builder(), rp: qd.types.NDArray,
             ci: qd.types.NDArray, values: qd.types.NDArray):
    for row in range(rp.shape[0] - 1):
        for entry in range(rp[row], rp[row + 1]):
            builder[row, ci[entry]] += values[entry]


@qd.kernel
def apply_csr(a: qd.linalg.SparseMatrix, x: qd.types.NDArray, y: qd.types.NDArray):
    qd.matmul(a, x, out=y)


def upload(data, dtype):
    arr = qd.ndarray(dtype, shape=data.shape)
    arr.from_numpy(data)
    return arr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arch', choices=['cpu', 'cuda'], required=True)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=7)
    args = parser.parse_args()
    qd.init(arch=getattr(qd, args.arch), enable_fallback=False, cpu_max_num_threads=args.threads,
            default_fp=qd.f32, fast_math=False, offline_cache=False)
    report = dict(arch=args.arch, threads=args.threads, platform=platform.platform(), host=platform.node(),
                  affinity=sorted(os.sched_getaffinity(0)), python=platform.python_version(),
                  quadrants_file=qd.__file__, quadrants_version=qd.__version__,
                  source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  methodology=__doc__, results=[])
    if args.arch == 'cuda':
        report['gpu'] = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'], text=True).strip()
    else:
        report['cpu'] = subprocess.check_output(['lscpu'], text=True)
    # B distinct matrices of n rows, with degree stored entries per row. K=1 throughout.
    cases = [(1, 128, 8), (1, 512, 16), (32, 128, 8), (256, 128, 8), (1024, 128, 8), (256, 512, 16)]
    for batch, n, degree in cases:
        rng = np.random.default_rng(967 + batch + n)
        rows = batch * n
        rp = np.arange(rows + 1, dtype=np.int32) * degree
        ci = np.empty((rows, degree), dtype=np.int32)
        for row in range(rows):
            ci[row] = np.sort(rng.choice(n, degree, replace=False)) + (row // n) * n
        values = rng.uniform(-1, 1, size=(rows, degree)).astype(np.float32)
        x = rng.uniform(-1, 1, size=rows).astype(np.float32)
        reference = (values.astype(np.float64) * x[ci].astype(np.float64)).sum(axis=1)
        digest = hashlib.sha256(rp.tobytes() + ci.tobytes() + values.tobytes() + x.tobytes()).hexdigest()
        rp_q, ci_q, v_q = upload(rp, qd.i32), upload(ci.ravel(), qd.i32), upload(values.ravel(), qd.f32)
        x1, x2 = upload(x, qd.f32), upload(x.reshape(-1, 1), qd.f32)
        y2 = qd.ndarray(qd.f32, shape=(rows, 1))
        csr = qd.linalg.SparseMatrix.from_csr(rp_q, ci_q, v_q, shape=(rows, rows))
        methods = {
            'csr_kernel_out': lambda: apply_csr(csr, x2, y2),
            'csr_host_out': lambda: qd.matmul(csr, x2, out=y2),
        }
        outputs = {'csr_kernel_out': lambda: y2.to_numpy().ravel(),
                   'csr_host_out': lambda: y2.to_numpy().ravel()}
        keepalive = []
        for fmt in (['row_major', 'col_major'] if args.arch == 'cpu' else ['row_major']):
            builder = qd.linalg.SparseMatrixBuilder(rows, rows, max_num_triplets=rows * degree,
                                                   dtype=qd.f32, storage_format=fmt)
            assemble(builder, rp_q, ci_q, v_q)
            native = builder.build()
            del builder
            yn = qd.ndarray(qd.f32, shape=rows)
            keepalive.extend([native, yn])
            label = 'native_' + fmt
            methods[label + '_out'] = lambda a=native, y=yn: a.matrix.spmv(qd.lang.impl.get_runtime().prog, x1.arr, y.arr)
            outputs[label + '_out'] = lambda y=yn: y.to_numpy()
            # Keep only the latest result, matching normal repeated A @ x assignment.
            box = [None]
            def public(a=native, target=box):
                target[0] = a @ x1
            methods[label + '_alloc'] = public
            outputs[label + '_alloc'] = lambda target=box: target[0].to_numpy()
        errors = {}
        for name, call in methods.items():
            for _ in range(5):
                call()
            qd.sync()
            actual = outputs[name]()
            np.testing.assert_allclose(actual, reference, rtol=2e-5, atol=2e-6)
            errors[name] = float(np.max(np.abs(actual - reference)))
        # Calibrate each method for ~0.15s blocks, capped to bound allocator churn.
        repeats = {}
        for name, call in methods.items():
            qd.sync()
            start = time.perf_counter()
            for _ in range(10):
                call()
            qd.sync()
            seconds = (time.perf_counter() - start) / 10
            repeats[name] = max(10, min(3000, int(0.15 / seconds)))
        samples = {name: [] for name in methods}
        order_rng = random.Random(967)
        for _ in range(args.samples):
            order = list(methods)
            order_rng.shuffle(order)
            for name in order:
                call = methods[name]
                qd.sync()
                start = time.perf_counter()
                for _ in range(repeats[name]):
                    call()
                qd.sync()
                samples[name].append((time.perf_counter() - start) * 1e6 / repeats[name])
        for name in methods:
            np.testing.assert_allclose(outputs[name](), reference, rtol=2e-5, atol=2e-6)
        result = dict(batch=batch, n=n, degree=degree, total_rows=rows, nnz=rows * degree, sha256=digest,
                      max_abs_errors=errors, repeats=repeats, samples_us=samples,
                      median_us={name: float(np.median(s)) for name, s in samples.items()})
        report['results'].append(result)
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps({'batch': batch, 'n': n, 'degree': degree, 'median_us': result['median_us']}), flush=True)
    qd.sync()
    print('DONE ' + str(args.output), flush=True)


if __name__ == '__main__':
    main()
