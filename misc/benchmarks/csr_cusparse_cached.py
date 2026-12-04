"""Compare PR #967 with cached cuSPARSE on identical Quadrants-owned device buffers.

No native Quadrants implementation is changed. ctypes calls cuSPARSE directly, with handles, matrix/vector
objects, scratch allocation, and optional preprocessing retained across multiplications. Run on a CUDA node:
  python misc/benchmarks/csr_cusparse_cached.py --output cached.json
For device-only kernel timing, profile one warmed method (100 operations by default) with Nsight Systems:
  nsys profile --trace=cuda --capture-range=cudaProfilerApi --capture-range-end=stop --output=profile \
    python misc/benchmarks/csr_cusparse_cached.py --profile-method cached_alg1_preprocessed --case-id 5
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

from csr_native_comparison import apply_csr, assemble, upload

P = C.c_void_p
I = C.c_int
U64 = C.c_uint64
SIZE = C.c_size_t
CASES = [(1, 128, 8), (1, 512, 16), (32, 128, 8), (256, 128, 8), (1024, 128, 8), (256, 512, 16),
         (32, 512, 128), (1, 131072, 16)]


def check(code):
    if code != 0:
        raise RuntimeError(f"CUDA/cuSPARSE returned error {code}")


def bind(lib, name, argtypes):
    fn = getattr(lib, name)
    fn.argtypes = argtypes
    fn.restype = I
    return fn


def device_ptr(array):
    return qd.lang.impl.get_runtime().prog.get_ndarray_data_ptr_as_int(array.arr)


class CachedSpMV:
    """Fixed descriptors and workspace; inputs/values may change in place, indices remain fixed."""

    def __init__(self, rp, ci, values, x, y, algorithm=2, preprocess=False):
        self.keepalive = (rp, ci, values, x, y)
        self.cuda = C.CDLL('libcuda.so.1')
        self.lib = C.CDLL('libcusparse.so.12')
        self.handle, self.matrix, self.xdesc, self.ydesc = P(), P(), P(), P()
        self.buffer = U64()
        check(bind(self.lib, 'cusparseCreate', [C.POINTER(P)])(C.byref(self.handle)))
        check(bind(self.lib, 'cusparseSetPointerMode', [P, I])(self.handle, 0))
        check(bind(self.lib, 'cusparseSetStream', [P, P])(self.handle, None))
        rows, columns = y.shape[0], x.shape[0]
        # cuSPARSE enum values: INDEX_32I=2, INDEX_BASE_ZERO=0, CUDA_R_32F=0.
        check(bind(self.lib, 'cusparseCreateCsr', [C.POINTER(P), C.c_int64, C.c_int64, C.c_int64,
                    P, P, P, I, I, I, I])(C.byref(self.matrix), rows, columns, values.shape[0],
                    device_ptr(rp), device_ptr(ci), device_ptr(values), 2, 2, 0, 0))
        create_vec = bind(self.lib, 'cusparseCreateDnVec', [C.POINTER(P), C.c_int64, P, I])
        check(create_vec(C.byref(self.xdesc), columns, device_ptr(x), 0))
        check(create_vec(C.byref(self.ydesc), rows, device_ptr(y), 0))
        self.alpha, self.beta = C.c_float(1), C.c_float(0)
        args = (self.handle, 0, C.byref(self.alpha), self.matrix, self.xdesc,
                C.byref(self.beta), self.ydesc, 0, algorithm)
        common_types = [P, I, P, P, P, P, P, I, I]
        size = SIZE()
        check(bind(self.lib, 'cusparseSpMV_bufferSize', common_types + [C.POINTER(SIZE)])(*args, C.byref(size)))
        self.scratch_bytes = size.value
        if size.value:
            check(bind(self.cuda, 'cuMemAlloc_v2', [C.POINTER(U64), SIZE])(C.byref(self.buffer), size.value))
        self.args = args + (P(self.buffer.value),)
        self.spmv = bind(self.lib, 'cusparseSpMV', common_types + [P])
        if preprocess:
            check(bind(self.lib, 'cusparseSpMV_preprocess', common_types + [P])(*self.args))
        version = I()
        check(bind(self.lib, 'cusparseGetVersion', [P, C.POINTER(I)])(self.handle, C.byref(version)))
        self.version = version.value

    def __call__(self):
        check(self.spmv(*self.args))

    def close(self):
        qd.sync()
        check(bind(self.lib, 'cusparseDestroyDnVec', [P])(self.xdesc))
        check(bind(self.lib, 'cusparseDestroyDnVec', [P])(self.ydesc))
        check(bind(self.lib, 'cusparseDestroySpMat', [P])(self.matrix))
        if self.buffer.value:
            check(bind(self.cuda, 'cuMemFree_v2', [U64])(self.buffer))
        check(bind(self.lib, 'cusparseDestroy', [P])(self.handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--samples', type=int, default=7)
    parser.add_argument('--profile-method')
    parser.add_argument('--case-id', type=int)
    parser.add_argument('--profile-repeats', type=int, default=100)
    args = parser.parse_args()
    qd.init(arch=qd.cuda, enable_fallback=False, fast_math=False, offline_cache=False)
    report = dict(source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  host=platform.node(), python=platform.python_version(), numpy=np.__version__,
                  gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version',
                                               '--format=csv,noheader'], text=True).strip(), results=[])
    for case_id, (batch, n, degree) in enumerate(CASES):
        if args.case_id is not None and case_id != args.case_id:
            continue
        rng = np.random.default_rng(967 + batch + n)
        rows = batch * n
        rp = np.arange(rows + 1, dtype=np.int32) * degree
        ci = np.empty((rows, degree), dtype=np.int32)
        for row in range(rows):
            ci[row] = np.sort(rng.choice(n, degree, replace=False)) + (row // n) * n
        values = rng.uniform(-1, 1, size=(rows, degree)).astype(np.float32)
        x = rng.uniform(-1, 1, size=rows).astype(np.float32)
        reference = (values.astype(np.float64) * x[ci].astype(np.float64)).sum(axis=1)
        rp_q, ci_q, v_q = upload(rp, qd.i32), upload(ci.ravel(), qd.i32), upload(values.ravel(), qd.f32)
        x1, x2 = upload(x, qd.f32), upload(x.reshape(-1, 1), qd.f32)
        y1, y2 = qd.ndarray(qd.f32, shape=rows), qd.ndarray(qd.f32, shape=(rows, 1))
        csr = qd.linalg.SparseMatrix.from_csr(rp_q, ci_q, v_q, shape=(rows, rows))
        methods = {'csr_kernel_out': lambda: apply_csr(csr, x2, y2),
                   'csr_host_out': lambda: qd.matmul(csr, x2, out=y2)}
        plans = {}
        for name, alg, preprocess in [('cached_alg1', 2, False), ('cached_alg1_preprocessed', 2, True),
                                      ('cached_alg2_preprocessed', 3, True)]:
            plan = CachedSpMV(rp_q, ci_q, v_q, x1, y1, algorithm=alg, preprocess=preprocess)
            methods[name] = plan
            plans[name] = plan
        # Keep the current Quadrants wrapper as a control for the previous measurements.
        builder = qd.linalg.SparseMatrixBuilder(rows, rows, max_num_triplets=rows * degree, dtype=qd.f32,
                                               storage_format='row_major')
        assemble(builder, rp_q, ci_q, v_q)
        native = builder.build()
        del builder
        methods['native_current_out'] = lambda: native.matrix.spmv(qd.lang.impl.get_runtime().prog, x1.arr, y1.arr)
        errors = {}
        validation_failures = {}
        for name, method in list(methods.items()):
            for _ in range(20):
                method()
            qd.sync()
            actual = (y2 if name.startswith('csr_') else y1).to_numpy().ravel()
            try:
                np.testing.assert_allclose(actual, reference, rtol=2e-5, atol=2e-6, err_msg=f"case {case_id}: {name}")
            except AssertionError as error:
                if name != 'native_current_out':
                    raise
                # Never report performance for an incorrect control result.
                validation_failures[name] = str(error)
                print(f"VALIDATION FAILURE case {case_id}: {name}: {error}", flush=True)
                del methods[name]
                continue
            errors[name] = float(np.max(np.abs(actual - reference)))
        if args.profile_method:
            call = methods[args.profile_method]
            cuda = C.CDLL('libcuda.so.1')
            check(bind(cuda, 'cuProfilerStart', [])())
            for _ in range(args.profile_repeats):
                call()
            qd.sync()
            check(bind(cuda, 'cuProfilerStop', [])())
            print(json.dumps(dict(case_id=case_id, method=args.profile_method, repetitions=args.profile_repeats,
                                  max_abs_errors=errors)), flush=True)
        else:
            repeats = {}
            for name, call in methods.items():
                qd.sync()
                start = time.perf_counter()
                for _ in range(10):
                    call()
                qd.sync()
                elapsed = (time.perf_counter() - start) / 10
                repeats[name] = max(20, min(20000, int(.15 / elapsed)))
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
                    samples[name].append((time.perf_counter() - start) * 1e6 / repeats[name])
            # Reusing each plan must also observe new input values; test after all timing.
            x1.from_numpy(x * np.float32(.5))
            x2.from_numpy((x * np.float32(.5)).reshape(-1, 1))
            for name, method in methods.items():
                method()
                qd.sync()
                actual = (y2 if name.startswith('csr_') else y1).to_numpy().ravel()
                np.testing.assert_allclose(actual, reference * .5, rtol=2e-5, atol=2e-6)
            result = dict(case_id=case_id, batch=batch, n=n, degree=degree, rows=rows, nnz=rows * degree,
                          sha256=hashlib.sha256(rp.tobytes()+ci.tobytes()+values.tobytes()+x.tobytes()).hexdigest(),
                          scratch_bytes={k:p.scratch_bytes for k,p in plans.items()},
                          cusparse_version=next(iter(plans.values())).version, max_abs_errors=errors,
                          validation_failures=validation_failures,
                          loaded_cusparse_libraries=sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines() if "libcusparse" in line}),
                          repeats=repeats, samples_us=samples,
                          median_us={name:float(np.median(v)) for name,v in samples.items()})
            report['results'].append(result)
            if args.output:
                args.output.write_text(json.dumps(report, indent=2))
            print(json.dumps(dict(case_id=case_id, batch=batch, n=n, degree=degree,
                                  median_us=result['median_us'])), flush=True)
        for plan in plans.values():
            plan.close()
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
