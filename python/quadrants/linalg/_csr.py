# type: ignore
"""Borrowed CSR storage and sparse-dense matrix multiplication into a caller-owned array."""

import math
import numbers
from typing import Any

from quadrants._lib import core as _qd_core
from quadrants.lang._ndarray import ScalarNdarray
from quadrants.lang.any_array import AnyArray
from quadrants.lang.exception import (
    QuadrantsRuntimeError,
    QuadrantsSyntaxError,
    QuadrantsTypeError,
)
from quadrants.lang.impl import (
    current_cfg,
    get_runtime,
    inside_kernel,
    static,
)
from quadrants.lang.kernel_impl import func, kernel, pyfunc
from quadrants.lang.ops import cast
from quadrants.linalg.sparse_matrix import SparseMatrix
from quadrants.types.ndarray_type import NDArray
from quadrants.types.primitive_types import f32, f64, i32

__all__ = ["matmul"]

_MAX_ELEMENTS = (2**31 - 1) // 4


def _max_elements(dtype: Any) -> int:
    return (2**31 - 1) // (8 if dtype == f64 else 4)


def _value_dtype(values: Any) -> Any:
    if isinstance(values, AnyArray):
        dtype = values.get_type().element_type
    elif isinstance(values, ScalarNdarray):
        dtype = values.dtype
    else:
        raise QuadrantsTypeError("CSR values must be a scalar f32 or f64 Quadrants ndarray")
    if dtype not in (f32, f64):
        raise QuadrantsTypeError("CSR values must have dtype f32 or f64")
    if dtype == f64 and not _qd_core.is_extension_supported(current_cfg().arch, _qd_core.Extension.data64):
        raise QuadrantsRuntimeError("CSR f64 values are not supported on this backend")
    return dtype


def _check_array(array: Any, dtype: Any, rank: int, name: str, context: str) -> None:
    if not isinstance(array, ScalarNdarray) or array.dtype != dtype or len(array.shape) != rank:
        raise TypeError(f"{context}: {name} must be a scalar {dtype} Quadrants ndarray of rank {rank}")
    if any(size <= 0 for size in array.shape) or math.prod(array.shape) > _max_elements(dtype):
        raise ValueError(f"{context}: {name} must have positive dimensions and at most 2**31 - 1 bytes")


def _from_csr(
    cls: type[SparseMatrix],
    row_offsets: Any,
    col_idx: Any,
    values: Any,
    *,
    shape: Any,
) -> SparseMatrix:
    if not isinstance(shape, tuple) or len(shape) != 2:
        raise ValueError("SparseMatrix.from_csr: shape must be a tuple of two positive integers")
    for name, dimension in zip(("rows", "columns"), shape):
        if isinstance(dimension, bool) or not isinstance(dimension, numbers.Integral):
            raise TypeError(f"SparseMatrix.from_csr: {name} must be an integer")
        if not 0 < dimension <= _MAX_ELEMENTS:
            raise ValueError(f"SparseMatrix.from_csr: {name} must be positive and fit signed i32 byte addressing")
    rows, columns = int(shape[0]), int(shape[1])
    _check_array(row_offsets, i32, 1, "row_offsets", "SparseMatrix.from_csr")
    _check_array(col_idx, i32, 1, "col_idx", "SparseMatrix.from_csr")
    dtype = _value_dtype(values)
    _check_array(values, dtype, 1, "values", "SparseMatrix.from_csr")
    if row_offsets.shape[0] != rows + 1:
        raise ValueError("SparseMatrix.from_csr: row_offsets must contain rows + 1 entries")
    if col_idx.shape != values.shape:
        raise ValueError("SparseMatrix.from_csr: col_idx and values must have equal capacity")

    return cls(n=rows, m=columns, dtype=dtype, _csr=(row_offsets, col_idx, values))


def _require_csr(matrix: Any) -> None:
    if not isinstance(matrix, SparseMatrix):
        raise QuadrantsTypeError(
            "matmul: first argument must be a SparseMatrix created with SparseMatrix.from_csr(...)"
        )
    if matrix.matrix is not None:
        raise QuadrantsRuntimeError("matmul requires a CSR SparseMatrix created with SparseMatrix.from_csr(...)")


def _check_kernel_array(array: Any, dtype: Any, rank: int, name: str) -> None:
    # Inlined annotations do not validate operands; inspect their actual compiled types.
    if not isinstance(array, AnyArray) or array.get_type().element_type != dtype or array.element_shape():
        raise QuadrantsTypeError(f"matmul: {name} must be a scalar {dtype} ndarray")
    if len(array.shape) != rank:
        raise QuadrantsTypeError(f"matmul: {name} must have rank {rank}")


def _require_forward() -> None:
    context = get_runtime()._current_kernel_compile_context
    assert context is not None and context.current_kernel is not None
    if context.current_kernel.autodiff_mode != _qd_core.AutodiffMode.NONE:
        raise QuadrantsSyntaxError("matmul with CSR SparseMatrix supports forward execution only")


@func(requires_top_level=True)
def _write_csr(
    row_offsets: NDArray[i32, 1],
    col_idx: NDArray[i32, 1],
    values: NDArray[None, 1],
    b: NDArray[None, 2],
    out: NDArray[None, 2],
    rows: i32,
    columns: i32,
) -> None:
    _require_forward()
    _check_kernel_array(row_offsets, i32, 1, "row_offsets")
    _check_kernel_array(col_idx, i32, 1, "col_idx")
    max_values = static(_max_elements(_value_dtype(values)))
    _check_kernel_array(values, _value_dtype(values), 1, "values")
    _check_kernel_array(b, _value_dtype(values), 2, "b")
    _check_kernel_array(out, _value_dtype(values), 2, "out")

    width = out.shape[1]
    # Division keeps validation within i32 even for incompatible runtime dimensions.
    valid = (
        rows > 0
        and columns > 0
        and width > 0
        and width <= max_values
        and rows <= max_values // max(width, 1)
        and columns <= max_values // max(width, 1)
        and row_offsets.shape[0] - 1 == rows
        and row_offsets.shape[0] <= _MAX_ELEMENTS
        and col_idx.shape[0] > 0
        and col_idx.shape[0] <= max_values
        and col_idx.shape[0] == values.shape[0]
        and b.shape[0] == columns
        and b.shape[1] == width
        and out.shape[0] == rows
    )
    extent = 0
    if valid:
        extent = rows * width
    # Keep the range loop top level: an invalid shape launches no multiplication,
    # including in release mode where assertions are disabled.
    for element in range(extent):
        row = element // width
        col = element % width
        acc = cast(0.0, _value_dtype(values))
        for entry in range(row_offsets[row], row_offsets[row + 1]):
            acc += values[entry] * b[col_idx[entry], col]
        out[row, col] = acc

    # A GPU assertion can end its task; publish and consume the safe bound first.
    if static(current_cfg().debug):
        assert valid, "matmul: incompatible array shapes or i32 byte limits"


@kernel
def _launch_csr_matmul(a: SparseMatrix, b: NDArray[None, 2], out: NDArray[None, 2]) -> None:
    _write_csr(a.row_offsets, a.col_idx, a.values, b, out, a.rows, a.columns)


def _host_matmul(a: Any, b: Any, *, out: Any) -> Any:
    _require_csr(a)
    _check_array(b, a.dtype, 2, "b", "matmul")
    _check_array(out, a.dtype, 2, "out", "matmul")
    if b.shape[0] != a.columns:
        raise ValueError("matmul: b must have shape (columns, K)")
    if out.shape != (a.rows, b.shape[1]):
        raise ValueError("matmul: out must have shape (rows, K)")
    for source in (a.row_offsets, a.col_idx, a.values, b):
        if out is source or out.arr is source.arr:
            raise ValueError("matmul: out must not alias an input array")
    _launch_csr_matmul(a, b, out)
    return out


@pyfunc
def matmul(a: SparseMatrix, b: NDArray[None, 2], out: NDArray[None, 2]):
    """Multiply a CSR ``SparseMatrix`` by a dense matrix into an existing output.

    Call ``qd.matmul(A, X, out=Y)`` from Python or at kernel top level. Python calls
    return ``Y``; kernel calls write it without returning a value.
    """
    if static(inside_kernel()):
        _require_csr(a)
        _write_csr(a.row_offsets, a.col_idx, a.values, b, out, a.rows, a.columns)
    else:
        return _host_matmul(a, b, out=out)
    return None
