"""resampler: fast differentiable resizing and warping of arbitrary grids.

.. include:: ../README.md
"""

from __future__ import annotations

# Note that pdoc uses the module docstring in both __init__.py (for section headings) and
# __init__.pyi (for the actual content)!

__docformat__ = 'google'
__version__ = '1.1.9'
__version_info__ = tuple(int(num) for num in __version__.split('.'))

import abc
import dataclasses
import functools
import importlib.util
import itertools
import math
import sys
import types
import typing
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Generic, Literal, TypeAlias, TypeVar

import numpy as np
import numpy.typing as npt
import scipy.interpolate
import scipy.linalg
import scipy.ndimage
import scipy.sparse
import scipy.sparse.linalg


def _noop_decorator(*args: Any, **kwargs: Any) -> Any:
  """Return function decorated with no-operation; invocable with or without args."""
  if len(args) != 1 or not callable(args[0]) or kwargs:
    return _noop_decorator  # Decorator is invoked with arguments; ignore them.
  func: Callable[..., Any] = args[0]
  return func


try:
  import numba
except ModuleNotFoundError:
  numba = sys.modules['numba'] = types.ModuleType('numba')
  numba.njit = _noop_decorator  # type: ignore[attr-defined]
_USING_NUMBA = hasattr(numba, 'jit')

if typing.TYPE_CHECKING:
  import jax.experimental.sparse
  import jax.numpy
  import torch

  _DType: TypeAlias = np.dtype[Any]
  _NDArray: TypeAlias = npt.NDArray[Any]
  _DTypeLike: TypeAlias = npt.DTypeLike
  _ArrayLike: TypeAlias = npt.ArrayLike
  _TorchTensor: TypeAlias = torch.Tensor
  _JaxArray: TypeAlias = jax.numpy.ndarray

else:
  # Typically, create named types for use in the `pdoc` documentation.
  # But here, these are superseded by the declarations in __init__.pyi!
  _DType: TypeAlias = Any
  _NDArray: TypeAlias = Any
  _DTypeLike: TypeAlias = Any
  _ArrayLike: TypeAlias = Any
  _TorchTensor: TypeAlias = Any
  _JaxArray: TypeAlias = Any

_Array = TypeVar('_Array', _NDArray, _TorchTensor, _JaxArray)
_AnyArray = _NDArray | _TorchTensor | _JaxArray


def _check_eq(a: Any, b: Any, /) -> None:
  """If the two values or arrays are not equal, raise an exception with a useful message."""
  are_equal = np.all(a == b) if isinstance(a, np.ndarray) else a == b
  if not are_equal:
    raise AssertionError(f'{a!r} == {b!r}')


def _real_precision(dtype: _DTypeLike, /) -> _DType:
  """Return the type of the real part of a complex number."""
  return np.array([], dtype).real.dtype


def _complex_precision(dtype: _DTypeLike, /) -> _DType:
  """Return a complex type to represent a non-complex type."""
  return np.result_type(dtype, np.complex64)


def _get_precision(
    precision: _DTypeLike | None, dtypes: list[_DType], weight_dtypes: list[_DType], /
) -> _DType:
  """Return dtype based on desired precision or on data and weight types."""
  precision2 = np.dtype(
      precision if precision is not None else np.result_type(np.float32, *dtypes, *weight_dtypes)
  )
  if not np.issubdtype(precision2, np.inexact):
    raise ValueError(f'Precision {precision2} is not floating or complex.')
  check_complex = [precision2, *dtypes]
  is_complex = [np.issubdtype(dtype, np.complexfloating) for dtype in check_complex]
  if len(set(is_complex)) != 1:
    s_types = ','.join(str(dtype) for dtype in check_complex)
    raise ValueError(f'Types {s_types} must be all real or all complex.')
  return precision2


def _sinc(x: _ArrayLike, /) -> _NDArray:
  """Return the value `np.sinc(x)` but improved to:
  (1) ignore underflow that occurs at 0.0 for np.float32, and
  (2) output exact zero for integer input values.

  >>> _sinc(np.array([-3, -2, -1, 0], np.float32))
  array([0., 0., 0., 1.], dtype=float32)

  >>> _sinc(np.array([-3, -2, -1, 0]))
  array([0., 0., 0., 1.])

  >>> _sinc(0)
  1.0
  """
  x = np.asarray(x)
  x_is_scalar = x.ndim == 0
  with np.errstate(under='ignore'):
    result = np.sinc(np.atleast_1d(x))
    result[x == np.floor(x)] = 0.0
    result[x == 0] = 1.0
    return result.item() if x_is_scalar else result


def _is_symmetric(matrix: Any, /, tol: float = 1e-10) -> bool:
  """Return True if the sparse matrix is symmetric."""
  norm = scipy.sparse.linalg.norm(matrix - matrix.transpose(), np.inf)
  return bool(norm <= tol)


def _cache_sampled_1d_function(
    xmin: float,
    xmax: float,
    *,
    num_samples: int = 3_600,
    enable: bool = True,
) -> Callable[[Callable[[_ArrayLike], _NDArray]], Callable[[_ArrayLike], _NDArray]]:
  """Function decorator to linearly interpolate cached function values."""
  # Speed unchanged up to num_samples=12_000, then slow decrease until 100_000.

  def wrap_it(func: Callable[[_ArrayLike], _NDArray]) -> Callable[[_ArrayLike], _NDArray]:
    if not enable:
      return func

    dx = (xmax - xmin) / num_samples
    x = np.linspace(xmin, xmax + dx, num_samples + 2, dtype=np.float32)
    samples_func = func(x)
    assert np.all(samples_func[[0, -1, -2]] == 0.0)

    @functools.wraps(func)
    def interpolate_using_cached_samples(x: _ArrayLike) -> _NDArray:
      x = np.asarray(x)
      index_float = np.clip((x - xmin) / dx, 0.0, num_samples)
      index = index_float.astype(np.int64)
      frac = np.subtract(index_float, index, dtype=np.float32)
      return (1 - frac) * samples_func[index] + frac * samples_func[index + 1]

    return interpolate_using_cached_samples

  return wrap_it


class _DownsampleIn2dUsingBoxFilter:
  """Fast 2D box-filter downsampling using cached numba-jitted functions."""

  def __init__(self) -> None:
    # Downsampling function for params (dtype, block_height, block_width, ch).
    self._jitted_function: dict[tuple[_DType, int, int, int], Callable[[_NDArray], _NDArray]] = {}

  def __call__(self, array: _NDArray, shape: tuple[int, ...]) -> _NDArray:
    assert _USING_NUMBA
    assert array.ndim in (2, 3), array.ndim
    _check_eq(len(shape), 2)
    dtype = array.dtype
    a = array[..., None] if array.ndim == 2 else array
    height, width, ch = a.shape
    new_height, new_width = shape
    if height % new_height != 0 or width % new_width != 0:
      raise ValueError(f'Shape {array.shape} not a multiple of {shape}.')
    block_height, block_width = height // new_height, width // new_width

    def func(array: _NDArray) -> _NDArray:
      new_height = array.shape[0] // block_height
      new_width = array.shape[1] // block_width
      result = np.empty((new_height, new_width, ch), dtype)
      factor = dtype.type(1.0 / (block_height * block_width))
      for y in numba.prange(new_height):  # pylint: disable=not-an-iterable
        totals = np.empty(ch, dtype)  # Private to each thread; no data race across rows.
        for x in range(new_width):
          # Introducing "y2, x2 = y * block_height, x * block_width" is actually slower.
          if ch == 1:  # All the branches involve compile-time constants.
            total = dtype.type(0.0)
            for yy in range(block_height):
              for xx in range(block_width):
                total += array[y * block_height + yy, x * block_width + xx, 0]
            result[y, x, 0] = total * factor
          elif ch == 3:
            total0 = total1 = total2 = dtype.type(0.0)
            for yy in range(block_height):
              for xx in range(block_width):
                total0 += array[y * block_height + yy, x * block_width + xx, 0]
                total1 += array[y * block_height + yy, x * block_width + xx, 1]
                total2 += array[y * block_height + yy, x * block_width + xx, 2]
            result[y, x, 0] = total0 * factor
            result[y, x, 1] = total1 * factor
            result[y, x, 2] = total2 * factor
          elif block_height * block_width >= 9:
            for c in range(ch):
              totals[c] = 0.0
            for yy in range(block_height):
              for xx in range(block_width):
                for c in range(ch):
                  totals[c] += array[y * block_height + yy, x * block_width + xx, c]
            for c in range(ch):
              result[y, x, c] = totals[c] * factor
          else:
            for c in range(ch):
              total = dtype.type(0.0)
              for yy in range(block_height):
                for xx in range(block_width):
                  total += array[y * block_height + yy, x * block_width + xx, c]
              result[y, x, c] = total * factor
      return result

    signature = dtype, block_height, block_width, ch
    jitted_function = self._jitted_function.get(signature)
    if not jitted_function:
      # Numba names the Environment of compiled code after its qualname, argument types, and a
      # per-process counter, and reuses any existing Environment of that name.  Closure variants
      # sharing one qualname could then pair cached code with the Environment of another variant,
      # failing with "In 'NRT_adapt_ndarray_to_python', 'descr' is NULL".  A unique qualname per
      # variant also gives each variant its own cache index file.
      func.__qualname__ += f'_{dtype}_{block_height}_{block_width}_{ch}'
      jitted_function = numba.njit(func, parallel=True, fastmath=True, cache=True)
      self._jitted_function[signature] = jitted_function

    try:
      result = jitted_function(a)
    except RuntimeError:
      message = (
          'resampler: In earlier versions, a cached jitted variant could get the numba Environment '
          'of another variant (failing with descr is NULL); unique qualnames should fix that. '
          'If a runtime error persists, try deleting the resampler_*/ directories in '
          '$NUMBA_CACHE_DIR if it is set, else the *.nbi and *.nbc files in resampler/__pycache__/ .'
      )
      print(message, file=sys.stdout, flush=True)
      print(message, file=sys.stderr, flush=True)
      raise

    return result[..., 0] if array.ndim == 2 else result


_downsample_in_2d_using_box_filter = _DownsampleIn2dUsingBoxFilter()


@numba.njit(nogil=True, fastmath=True, cache=True)  # type: ignore[untyped-decorator]
def _numba_serial_csr_dense_mult(
    indptr: _NDArray,
    indices: _NDArray,
    data: _NDArray,
    src: _NDArray,
    dst: _NDArray,
) -> None:
  """Faster version of scipy.sparse._sparsetools.csr_matvecs().

  The single-threaded numba-jitted code is about 2x faster than the scipy C++.
  """
  assert indptr.ndim == indices.ndim == data.ndim == 1 and src.ndim == dst.ndim == 2
  assert len(indptr) == dst.shape[0] + 1 and src.shape[1] == dst.shape[1]
  acc = data[0] * src[0]  # Dummy initialization value, to infer correct shape and dtype.
  for i in range(dst.shape[0]):
    acc[:] = 0
    for jj in range(indptr[i], indptr[i + 1]):
      j = indices[jj]
      acc += data[jj] * src[j]
    dst[i] = acc


# I tried using the "minimal" "parallel=" config but this did not result in any jit speedup:
#  parallel=dict(comprehension=False, prange=True, numpy=True, reduction=False,
#                setitem=False, stencil=False, fusion=False)
@numba.njit(parallel=True, fastmath=True, cache=True)  # type: ignore[untyped-decorator]
def _numba_parallel_csr_dense_mult(
    indptr: _NDArray,
    indices: _NDArray,
    data: _NDArray,
    src: _NDArray,
    dst: _NDArray,
) -> None:
  """Faster version of scipy.sparse._sparsetools.csr_matvecs().

  The single-threaded numba-jitted code is about 2x faster than the scipy C++.
  The introduction of parallel omp threads provides another 2-4x speedup.
  However, "parallel=True" leads to slow jitting (~3 s), so we cache the jitted code on disk.
  """
  assert indptr.ndim == indices.ndim == data.ndim == 1 and src.ndim == dst.ndim == 2
  assert len(indptr) == dst.shape[0] + 1 and src.shape[1] == dst.shape[1]
  acc0 = data[0] * src[0]  # Dummy initialization value, to infer correct shape and dtype.
  # Default is static scheduling, which is fine.
  for i in numba.prange(dst.shape[0]):  # pylint: disable=not-an-iterable
    acc = np.zeros_like(acc0)  # Numba automatically hoists the allocation outside the loop.
    for jj in range(indptr[i], indptr[i + 1]):
      j = indices[jj]
      acc += data[jj] * src[j]
    dst[i] = acc


@dataclasses.dataclass
class _Arraylib(abc.ABC, Generic[_Array]):
  """Abstract base class for abstraction of array libraries."""

  arraylib: str
  """Name of array library (e.g., `'numpy'`, `'torch'`, `'jax'`)."""

  array: _Array

  @staticmethod
  @abc.abstractmethod
  def recognize(array: Any) -> bool:
    """Return True if `array` is recognized by this _Arraylib."""

  @abc.abstractmethod
  def numpy(self) -> _NDArray:
    """Return a `numpy` version of `self.array`."""

  @abc.abstractmethod
  def dtype(self) -> _DType:
    """Return the equivalent of `self.array.dtype` as a `numpy` `dtype`."""

  @abc.abstractmethod
  def astype(self, dtype: _DTypeLike) -> _Array:
    """Return the equivalent of `self.array.astype(dtype, copy=False)` with `numpy` `dtype`."""

  def reshape(self, shape: tuple[int, ...]) -> _Array:
    """Return the equivalent of `self.array.reshape(shape)`."""
    array: Any = self.array
    return array.reshape(shape)

  def possibly_make_contiguous(self) -> _Array:
    """Return a contiguous copy of `self.array` or just `self.array` if already contiguous."""
    return self.array

  @abc.abstractmethod
  def clip(self, low: Any, high: Any, dtype: _DTypeLike | None = None) -> _Array:
    """Return the equivalent of `self.array.clip(low, high, dtype=dtype)` with `numpy` `dtype`."""

  @abc.abstractmethod
  def square(self) -> _Array:
    """Return the equivalent of `np.square(self.array)`."""

  @abc.abstractmethod
  def sqrt(self) -> _Array:
    """Return the equivalent of `np.sqrt(self.array)`."""

  def getitem(self, indices: Any) -> _Array:
    """Return the equivalent of `self.array[indices]` (a "gather" operation)."""
    array: Any = self.array
    return array[indices]

  @abc.abstractmethod
  def where(self, if_true: Any, if_false: Any) -> _Array:
    """Return the equivalent of `np.where(self.array, if_true, if_false)`."""

  @abc.abstractmethod
  def transpose(self, axes: Sequence[int]) -> _Array:
    """Return the equivalent of `np.transpose(self.array, axes)`."""

  @abc.abstractmethod
  def best_dims_order_for_resize(self, dst_shape: tuple[int, ...]) -> list[int]:
    """Return the best order in which to process dims for resizing `self.array` to `dst_shape`."""

  @abc.abstractmethod
  def premult_with_sparse(self, sparse: Any, num_threads: int | Literal['auto']) -> _Array:
    """Return the multiplication of the `sparse` matrix and `self.array`."""

  @staticmethod
  @abc.abstractmethod
  def concatenate(arrays: Sequence[_Array], axis: int) -> _Array:
    """Return the equivalent of `np.concatenate(arrays, axis)`."""

  @staticmethod
  @abc.abstractmethod
  def einsum(subscripts: str, *operands: _Array) -> _Array:
    """Return the equivalent of `np.einsum(subscripts, *operands, optimize=True)`."""

  @staticmethod
  @abc.abstractmethod
  def make_sparse_matrix(
      data: _NDArray, row_ind: _NDArray, col_ind: _NDArray, shape: tuple[int, int]
  ) -> Any:
    """Return the equivalent of `scipy.sparse.csr_matrix(data, (row_ind, col_ind), shape=shape)`.
    However, the indices must be ordered and unique."""


class _NumpyArraylib(_Arraylib[_NDArray]):
  """Numpy implementation of the array abstraction."""

  def __init__(self, array: _NDArray) -> None:
    super().__init__(arraylib='numpy', array=np.asarray(array))

  @staticmethod
  def recognize(array: Any) -> bool:
    return isinstance(array, (np.ndarray, np.number, np.bool_))

  def numpy(self) -> _NDArray:
    return self.array

  def dtype(self) -> _DType:
    dtype: _DType = self.array.dtype
    return dtype

  def astype(self, dtype: _DTypeLike) -> _NDArray:
    return self.array.astype(dtype, copy=False)

  def clip(self, low: Any, high: Any, dtype: _DTypeLike | None = None) -> _NDArray:
    return self.array.clip(low, high, dtype=dtype)

  def square(self) -> _NDArray:
    return np.square(self.array)

  def sqrt(self) -> _NDArray:
    return np.sqrt(self.array)

  def getitem(self, indices: Any) -> _NDArray:
    # Advanced indexing with several index arrays (e.g., `array[iy, ix]` gathering 3-channel
    # pixels) is slow, and became 1.8x slower in numpy 2.4.  Gathering rows of the array
    # flattened over the indexed dims with a single linearized index is 3-6x faster.
    array = self.array
    if (
        isinstance(indices, tuple)
        and 2 <= len(indices) <= array.ndim
        and array.flags.c_contiguous
        and all(
            isinstance(index, np.ndarray) and np.issubdtype(index.dtype, np.integer)
            for index in indices
        )
        and all(
            index.size == 0 or (index.min() >= 0 and index.max() < size)
            for index, size in zip(indices, array.shape, strict=False)
        )
    ):
      flat_index = indices[0].astype(np.intp)
      for index, size in zip(indices[1:], array.shape[1 : len(indices)], strict=True):
        flat_index = flat_index * size + index
      flat_array = array.reshape(-1, *array.shape[len(indices) :])
      return np.take(flat_array, flat_index, axis=0)
    return array[indices]

  def where(self, if_true: Any, if_false: Any) -> _NDArray:
    condition = self.array
    return np.where(condition, if_true, if_false)

  def transpose(self, axes: Sequence[int]) -> _NDArray:
    return np.transpose(self.array, tuple(axes))

  def best_dims_order_for_resize(self, dst_shape: tuple[int, ...]) -> list[int]:
    # Our heuristics: (1) a dimension with small scaling (especially minification) gets priority,
    # and (2) timings show preference to resizing dimensions with larger strides first.
    # The optimal ordering might be related to the logic in np.einsum_path().  (Unfortunately,
    # np.einsum() does not support the sparse multiplications that we require here.)
    src_shape: tuple[int, ...] = self.array.shape[: len(dst_shape)]
    strides: Sequence[int] = self.array.strides
    largest_stride_dim = max(range(len(src_shape)), key=lambda dim: strides[dim])

    def priority(dim: int) -> float:
      scaling = dst_shape[dim] / src_shape[dim]
      return scaling * ((0.49 if scaling < 1.0 else 0.65) if dim == largest_stride_dim else 1.0)

    return sorted(range(len(src_shape)), key=priority)

  def premult_with_sparse(
      self, sparse: scipy.sparse.csr_matrix, num_threads: int | Literal['auto']
  ) -> _NDArray:
    assert self.array.ndim == sparse.ndim == 2 and sparse.shape[1] == self.array.shape[0]
    if _USING_NUMBA:
      # For 'auto', 6 threads are empirically faster than all of numba.config.NUMBA_NUM_THREADS
      # (e.g., 24), which is also an upper limit for numba.set_num_threads().
      max_threads = numba.config.NUMBA_NUM_THREADS
      num_threads2 = min(6, max_threads) if num_threads == 'auto' else num_threads
      src = np.ascontiguousarray(self.array)  # Like .ravel() in _mul_multivector().
      dtype = np.result_type(sparse.dtype, src.dtype)
      dst = np.empty((sparse.shape[0], src.shape[1]), dtype)
      num_scalar_multiplies = len(sparse.data) * src.shape[1]
      is_small_size = num_scalar_multiplies < 200_000
      if is_small_size or num_threads2 == 1:
        _numba_serial_csr_dense_mult(sparse.indptr, sparse.indices, sparse.data, src, dst)
      else:
        numba.set_num_threads(num_threads2)
        _numba_parallel_csr_dense_mult(sparse.indptr, sparse.indices, sparse.data, src, dst)
      return dst

    # Note that scipy.sparse does not use multithreading.  The "@" operation
    # calls _spbase.__matmul__() -> _spbase._mul_dispatch() -> _cs_matrix._mul_multivector() ->
    # scipy.sparse._sparsetools.csr_matvecs() in
    # https://github.com/scipy/scipy/blob/main/scipy/sparse/sparsetools/csr.h
    # which iteratively calls the (in theory, LEVEL 1 BLAS) function axpy() in
    # https://github.com/scipy/scipy/blob/main/scipy/sparse/sparsetools/dense.h
    return sparse @ self.array

  @staticmethod
  def concatenate(arrays: Sequence[_NDArray], axis: int) -> _NDArray:
    return np.concatenate(arrays, axis)

  @staticmethod
  def einsum(subscripts: str, *operands: _NDArray) -> _NDArray:
    return np.einsum(subscripts, *operands, optimize=True)

  @staticmethod
  def make_sparse_matrix(
      data: _NDArray, row_ind: _NDArray, col_ind: _NDArray, shape: tuple[int, int]
  ) -> scipy.sparse.csr_matrix:
    return scipy.sparse.csr_matrix((data, (row_ind, col_ind)), shape=shape)


class _TorchArraylib(_Arraylib[_TorchTensor]):
  """Torch implementation of the array abstraction."""

  # pylint: disable=missing-function-docstring

  def __init__(self, array: _NDArray) -> None:
    import torch

    self.torch = torch
    super().__init__(arraylib='torch', array=self.torch.as_tensor(array))

  @staticmethod
  def recognize(array: Any) -> bool:
    torch = sys.modules.get('torch')  # If torch is not yet imported, `array` is not a tensor.
    return torch is not None and isinstance(array, torch.Tensor)

  def numpy(self) -> _NDArray:
    return self.array.numpy()

  def dtype(self) -> _DType:
    numpy_type = {
        self.torch.float32: np.float32,
        self.torch.float64: np.float64,
        self.torch.complex64: np.complex64,
        self.torch.complex128: np.complex128,
        self.torch.uint8: np.uint8,  # (The torch uint16, uint32, uint64 have limited support.)
        self.torch.int16: np.int16,
        self.torch.int32: np.int32,
        self.torch.int64: np.int64,
    }.get(self.array.dtype)
    if numpy_type is None:
      raise ValueError(f'Torch dtype {self.array.dtype} is unsupported.')
    return np.dtype(numpy_type)

  def astype(self, dtype: _DTypeLike) -> _TorchTensor:
    torch_types: dict[Any, Any] = {
        np.float32: self.torch.float32,
        np.float64: self.torch.float64,
        np.complex64: self.torch.complex64,
        np.complex128: self.torch.complex128,
        np.uint8: self.torch.uint8,
        np.int16: self.torch.int16,
        np.int32: self.torch.int32,
        np.int64: self.torch.int64,
    }
    return self.array.type(torch_types[np.dtype(dtype).type])

  def possibly_make_contiguous(self) -> _TorchTensor:
    return self.array.contiguous()

  def clip(self, low: Any, high: Any, dtype: _DTypeLike | None = None) -> _TorchTensor:
    array = self.array
    array = _arr_astype(array, dtype) if dtype is not None else array
    return array.clip(low, high)

  def square(self) -> _TorchTensor:
    return self.array.square()

  def sqrt(self) -> _TorchTensor:
    return self.array.sqrt()

  def getitem(self, indices: Any) -> _TorchTensor:
    if not isinstance(indices, tuple):
      indices = indices.type(self.torch.int64)
    return self.array[indices]  # pylint: disable=unsubscriptable-object

  def where(self, if_true: Any, if_false: Any) -> _TorchTensor:
    condition = self.array
    return if_true.where(condition, if_false)

  def transpose(self, axes: Sequence[int]) -> _TorchTensor:
    return self.torch.permute(self.array, tuple(axes))

  def best_dims_order_for_resize(self, dst_shape: tuple[int, ...]) -> list[int]:
    # Similar to `_NumpyArraylib`.  We access `array.stride()` instead of `array.strides`.
    src_shape: tuple[int, ...] = self.array.shape[: len(dst_shape)]
    strides: Sequence[int] = self.array.stride()
    largest_stride_dim = max(range(len(src_shape)), key=lambda dim: strides[dim])

    def priority(dim: int) -> float:
      scaling = dst_shape[dim] / src_shape[dim]
      return scaling * ((0.49 if scaling < 1.0 else 0.65) if dim == largest_stride_dim else 1.0)

    return sorted(range(len(src_shape)), key=priority)

  def premult_with_sparse(self, sparse: Any, num_threads: int | Literal['auto']) -> _TorchTensor:
    del num_threads
    if np.issubdtype(_arr_dtype(self.array), np.complexfloating):
      sparse = _arr_astype(sparse, _arr_dtype(self.array))
    return sparse @ self.array  # Calls torch.sparse.mm().

  @staticmethod
  def concatenate(arrays: Sequence[_TorchTensor], axis: int) -> _TorchTensor:
    import torch

    return torch.cat(tuple(arrays), axis)

  @staticmethod
  def einsum(subscripts: str, *operands: _TorchTensor) -> _TorchTensor:
    import torch

    operands = tuple(torch.as_tensor(operand) for operand in operands)
    if any(np.issubdtype(_arr_dtype(array), np.complexfloating) for array in operands):
      operands = tuple(
          _arr_astype(array, _complex_precision(_arr_dtype(array))) for array in operands
      )
    return torch.einsum(subscripts, *operands)

  @staticmethod
  def make_sparse_matrix(
      data: _NDArray, row_ind: _NDArray, col_ind: _NDArray, shape: tuple[int, int]
  ) -> _TorchTensor:
    import torch

    indices = np.vstack((row_ind, col_ind))
    # .coalesce() is unnecessary because indices/data are already merged.
    with torch.sparse.check_sparse_tensor_invariants(enable=False):
      return torch.sparse_coo_tensor(torch.as_tensor(indices), torch.as_tensor(data), shape)


class _JaxArraylib(_Arraylib[_JaxArray]):
  """Jax implementation of the array abstraction."""

  def __init__(self, array: _NDArray) -> None:
    import jax.numpy

    self.jnp = jax.numpy
    super().__init__(arraylib='jax', array=self.jnp.asarray(array))

  @staticmethod
  def recognize(array: Any) -> bool:
    # E.g., jaxlib._jax.ArrayImpl, jax._src.interpreters.ad.JVPTracer.
    return type(array).__module__.startswith(('jaxlib.', 'jax.'))

  def numpy(self) -> _NDArray:
    # Whereas np.asarray(array) may return a non-writable np.ndarray, np.array(array) always
    # returns a writable array but the copy may be more costly.
    return np.asarray(self.array)

  def dtype(self) -> _DType:
    return np.dtype(self.array.dtype)

  def astype(self, dtype: _DTypeLike) -> _JaxArray:
    return self.array.astype(np.dtype(dtype))  # (copy=False is unavailable)

  def possibly_make_contiguous(self) -> _JaxArray:
    return self.array.copy()

  def clip(self, low: Any, high: Any, dtype: _DTypeLike | None = None) -> _JaxArray:
    array = self.array
    if dtype is not None:
      array = array.astype(np.dtype(dtype))  # (copy=False is unavailable)
    return self.jnp.clip(array, low, high)

  def square(self) -> _JaxArray:
    return self.jnp.square(self.array)

  def sqrt(self) -> _JaxArray:
    return self.jnp.sqrt(self.array)

  def where(self, if_true: Any, if_false: Any) -> _JaxArray:
    condition = self.array
    return typing.cast(Any, self.jnp.where(condition, if_true, if_false))

  def transpose(self, axes: Sequence[int]) -> _JaxArray:
    return self.jnp.transpose(self.array, tuple(axes))

  def best_dims_order_for_resize(self, dst_shape: tuple[int, ...]) -> list[int]:
    # Jax/XLA does not have strides.  Arrays are contiguous, almost always in C order; see
    # https://github.com/jax-ml/jax/discussions/7544#discussioncomment-1197038.
    src_shape: tuple[int, ...] = self.array.shape[: len(dst_shape)]
    dims = list(range(len(src_shape)))
    if len(dims) > 1 and dst_shape[0] / src_shape[0] > 1.0:
      dims[:2] = [1, 0]
    return dims

  def premult_with_sparse(
      self, sparse: jax.experimental.sparse.BCOO, num_threads: int | Literal['auto']
  ) -> _JaxArray:
    del num_threads
    return sparse @ self.array  # Calls jax.experimental.sparse.bcoo_dot_general().

  @staticmethod
  def concatenate(arrays: Sequence[_JaxArray], axis: int) -> _JaxArray:
    import jax.numpy as jnp

    return jnp.concatenate(arrays, axis)

  @staticmethod
  def einsum(subscripts: str, *operands: _JaxArray) -> _JaxArray:
    import jax.numpy as jnp

    return jnp.einsum(subscripts, *operands, optimize='greedy')

  @staticmethod
  def make_sparse_matrix(
      data: _NDArray, row_ind: _NDArray, col_ind: _NDArray, shape: tuple[int, int]
  ) -> Any:
    # https://docs.jax.dev/en/latest/jax.experimental.sparse.html
    import jax.experimental.sparse
    import jax.numpy as jnp

    indices = jnp.asarray(np.vstack((row_ind, col_ind)).T)
    return jax.experimental.sparse.BCOO(
        (jnp.asarray(data), indices), shape=shape, indices_sorted=True, unique_indices=True
    )


_CANDIDATE_ARRAYLIBS = {
    'numpy': _NumpyArraylib,
    'torch': _TorchArraylib,
    'jax': _JaxArraylib,
}


def _is_available(arraylib: str) -> bool:
  """Return whether the array library (e.g. 'torch') is available as an installed package."""
  # Faster than trying to import it.
  return importlib.util.find_spec(arraylib) is not None


_DICT_ARRAYLIBS: dict[str, Any] = {
    arraylib: cls for arraylib, cls in _CANDIDATE_ARRAYLIBS.items() if _is_available(arraylib)
}

ARRAYLIBS = list(_DICT_ARRAYLIBS)
"""Array libraries supported automatically in the resize and resampling operations.

- The library is selected automatically based on the type of the `array` function parameter.

- The class `_Arraylib` provides library-specific implementations of needed basic functions.

- The `_arr_*()` functions dispatch the `_Arraylib` methods based on the array type.
"""


def _as_arr(array: _AnyArray, /) -> _Arraylib[Any]:
  """Return `array` wrapped as an `_Arraylib` for dispatch of functions."""
  if isinstance(array, (tuple, list)):
    raise ValueError(f'{array} not recognized.  Perhaps convert it using np.asarray().')
  for cls in _DICT_ARRAYLIBS.values():
    if cls.recognize(array):
      return cls(array)
  raise ValueError(f'Array type {type(array)} is not recognized by {ARRAYLIBS}.')


def _arr_arraylib(array: _AnyArray, /) -> str:
  """Return the name of the `Arraylib` representing `array`."""
  return _as_arr(array).arraylib


def _arr_numpy(array: _AnyArray, /) -> _NDArray:
  """Return a `numpy` version of `array`."""
  return _as_arr(array).numpy()


def _arr_dtype(array: _AnyArray, /) -> _DType:
  """Return the equivalent of `array.dtype` as a `numpy` `dtype`."""
  return _as_arr(array).dtype()


def _arr_shape(array: _AnyArray, /) -> tuple[int, ...]:
  """Return `array.shape` as a `tuple` of `int`."""
  array2: Any = array
  return tuple(array2.shape)


def _arr_astype(array: _Array, dtype: _DTypeLike, /) -> _Array:
  """Return the equivalent of `array.astype(dtype)` with `numpy` `dtype`."""
  return _as_arr(array).astype(dtype)


def _arr_reshape(array: _Array, shape: tuple[int, ...], /) -> _Array:
  """Return the equivalent of `array.reshape(shape)`."""
  return _as_arr(array).reshape(shape)


def _arr_possibly_make_contiguous(array: _Array, /) -> _Array:
  """Return a contiguous copy of `array` or just `array` if already contiguous."""
  return _as_arr(array).possibly_make_contiguous()


def _arr_clip(array: _Array, low: Any, high: Any, /, dtype: _DTypeLike | None = None) -> _Array:
  """Return the equivalent of `array.clip(low, high, dtype)` with `numpy` `dtype`."""
  return _as_arr(array).clip(low, high, dtype)


def _arr_square(array: _Array, /) -> _Array:
  """Return the equivalent of `np.square(array)`."""
  return _as_arr(array).square()


def _arr_sqrt(array: _Array, /) -> _Array:
  """Return the equivalent of `np.sqrt(array)`."""
  return _as_arr(array).sqrt()


def _arr_getitem(array: _Array, indices: Any, /) -> _Array:
  """Return the equivalent of `array[indices]`."""
  return _as_arr(array).getitem(indices)


def _arr_where(condition: _Array, if_true: Any, if_false: Any, /) -> _Array:
  """Return the equivalent of `np.where(condition, if_true, if_false)`."""
  return _as_arr(condition).where(if_true, if_false)


def _arr_transpose(array: _Array, axes: Sequence[int], /) -> _Array:
  """Return the equivalent of `np.transpose(array, axes)`."""
  return _as_arr(array).transpose(axes)


def _arr_best_dims_order_for_resize(array: _AnyArray, dst_shape: tuple[int, ...], /) -> list[int]:
  """Return the best order in which to process dims for resizing `array` to `dst_shape`."""
  return _as_arr(array).best_dims_order_for_resize(dst_shape)


def _arr_matmul_sparse_dense(
    sparse: Any, dense: _Array, /, *, num_threads: int | Literal['auto'] = 'auto'
) -> _Array:
  """Return the multiplication of the `sparse` and `dense` matrices."""
  assert num_threads == 'auto' or num_threads >= 1
  return _as_arr(dense).premult_with_sparse(sparse, num_threads)


def _arr_concatenate(arrays: Sequence[_Array], axis: int, /) -> _Array:
  """Return the equivalent of `np.concatenate(arrays, axis)`."""
  arraylib = _arr_arraylib(arrays[0])
  return _DICT_ARRAYLIBS[arraylib].concatenate(arrays, axis)


def _arr_einsum(subscripts: str, /, *operands: _Array) -> _Array:
  """Return the equivalent of `np.einsum(subscripts, *operands, optimize=True)`."""
  arraylib = _arr_arraylib(operands[0])
  return _DICT_ARRAYLIBS[arraylib].einsum(subscripts, *operands)


def _arr_swapaxes(array: _Array, axis1: int, axis2: int, /) -> _Array:
  """Return the equivalent of `np.swapaxes(array, axis1, axis2)`."""
  ndim = len(_arr_shape(array))
  assert 0 <= axis1 < ndim and 0 <= axis2 < ndim, (axis1, axis2, ndim)
  axes = list(range(ndim))
  axes[axis1] = axis2
  axes[axis2] = axis1
  return _arr_transpose(array, axes)


def _arr_moveaxis(array: _Array, source: int, destination: int, /) -> _Array:
  """Return the equivalent of `np.moveaxis(array, source, destination)`."""
  ndim = len(_arr_shape(array))
  assert 0 <= source < ndim and 0 <= destination < ndim, (source, destination, ndim)
  axes = [n for n in range(ndim) if n != source]
  axes.insert(destination, source)
  return _arr_transpose(array, axes)


def _make_sparse_matrix(
    data: _NDArray, row_ind: _NDArray, col_ind: _NDArray, shape: tuple[int, int], arraylib: str, /
) -> Any:
  """Return the equivalent of `scipy.sparse.csr_matrix(data, (row_ind, col_ind), shape=shape)`.
  However, indices must be ordered and unique."""
  return _DICT_ARRAYLIBS[arraylib].make_sparse_matrix(data, row_ind, col_ind, shape)


def _make_array(array: _ArrayLike, arraylib: str, /) -> Any:
  """Return an array from the library `arraylib` initialized with the `numpy` `array`."""
  return _DICT_ARRAYLIBS[arraylib](np.asarray(array)).array


# Because np.ndarray supports strides, np.moveaxis() and np.transpose() are constant-time.
# However, ndarray.reshape() creates a copy whenever the new shape cannot be expressed using
# strides, e.g. dim=1 in an RGB image.
#
# torch.Tensor also supports strides, so torch.movedim() is constant-time and
# Tensor.reshape() has the same copy-when-necessary behavior as numpy.
#
# For jax.Array, both operations lower to XLA ops; under jit the compiler often fuses away
# the transpose and turns the reshape into a bitcast, so neither has a fixed cost.


def _block_shape_with_min_size(
    shape: tuple[int, ...], min_size: int, compact: bool = True
) -> tuple[int, ...]:
  """Return shape of block (of size at least `min_size`) to subdivide shape."""
  if math.prod(shape) < min_size:
    raise ValueError(f'Shape {shape} smaller than min_size {min_size}.')
  if compact:
    root = math.ceil(min_size ** (1 / len(shape)))
    block_shape = np.minimum(shape, root)
    for dim in range(len(shape)):
      if block_shape[dim] == 2 and block_shape.prod() >= min_size * 2:
        block_shape[dim] = 1
    for dim in range(len(shape) - 1, -1, -1):
      if block_shape.prod() < min_size:
        block_shape[dim] = shape[dim]
  else:
    block_shape = np.ones_like(shape)
    for dim in range(len(shape) - 1, -1, -1):
      if block_shape.prod() < min_size:
        block_shape[dim] = min(shape[dim], math.ceil(min_size / block_shape.prod()))
  return tuple(int(n) for n in block_shape)


def _array_split(array: _Array, axis: int, num_sections: int) -> list[_Array]:
  """Split `array` into `num_sections` along `axis`."""
  assert 0 <= axis < len(_arr_shape(array))
  assert 1 <= num_sections <= _arr_shape(array)[axis]

  # Adapted from np.array_split() (which is specific to numpy) in
  # https://github.com/numpy/numpy/blob/main/numpy/lib/_shape_base_impl.py.
  num_total = _arr_shape(array)[axis]
  num_each, num_extra = divmod(num_total, num_sections)
  section_sizes = [0] + num_extra * [num_each + 1] + (num_sections - num_extra) * [num_each]
  div_points = np.array(section_sizes).cumsum()
  tmp: Any = _arr_swapaxes(array, axis, 0)
  return [
      _arr_swapaxes(tmp[div_points[i] : div_points[i + 1]], axis, 0) for i in range(num_sections)
  ]


def _split_array_into_blocks(array: Any, block_shape: Sequence[int], start_axis: int = 0) -> Any:
  """Split `array` into nested lists of blocks of size at most `block_shape`."""
  # See https://stackoverflow.com/a/50305924.  (If the block_shape is known to
  # exactly partition the array, see https://stackoverflow.com/a/16858283.)
  if len(block_shape) > len(_arr_shape(array)):
    raise ValueError(f'Block ndim {len(block_shape)} > array ndim {len(_arr_shape(array))}.')
  if start_axis == len(block_shape):
    return array

  num_sections = math.ceil(_arr_shape(array)[start_axis] / block_shape[start_axis])
  split = _array_split(array, start_axis, num_sections)
  return [_split_array_into_blocks(split_a, block_shape, start_axis + 1) for split_a in split]


def _map_function_over_blocks(blocks: Any, func: Callable[[Any], Any]) -> Any:
  """Apply `func` to each block in the nested lists of `blocks`."""
  if isinstance(blocks, list):
    return [_map_function_over_blocks(block, func) for block in blocks]
  return func(blocks)


def _merge_array_from_blocks(blocks: Any, axis: int = 0) -> Any:
  """Merge an array from the nested lists of array blocks in `blocks`."""
  # More general than np.block() because the blocks can have additional dims.
  if isinstance(blocks, list):
    new_blocks = [_merge_array_from_blocks(block, axis + 1) for block in blocks]
    return _arr_concatenate(new_blocks, axis)
  return blocks


@dataclasses.dataclass(frozen=True)
class Gridtype(abc.ABC):
  """Abstract base class for grid-types such as `'dual'` and `'primal'`.

  In resampling operations, the grid-type may be specified separately as `src_gridtype` for the
  source domain and `dst_gridtype` for the destination domain.  Moreover, the grid-type may be
  specified per domain dimension.

  Examples:
    `resize(source, shape, gridtype='primal')`  # Sets both src and dst to be `'primal'` grids.

    `resize(source, shape, src_gridtype=['dual', 'primal'],
            dst_gridtype='dual')`  # Source is `'dual'` in dim0 and `'primal'` in dim1.
  """

  name: str
  """Gridtype name."""

  @abc.abstractmethod
  def min_size(self) -> int:
    """Return the necessary minimum number of grid samples."""

  @abc.abstractmethod
  def size_in_samples(self, size: int, /) -> int:
    """Return the domain size in units of inter-sample spacing."""

  @abc.abstractmethod
  def point_from_index(self, index: _NDArray, size: int, /) -> _NDArray:
    """Return [0.0, 1.0] coordinates given [0, size - 1] indices."""

  @abc.abstractmethod
  def index_from_point(self, point: _NDArray, size: int, /) -> _NDArray:
    """Return location x given coordinates [0.0, 1.0], where x == 0.0 is the first grid sample
    and x == size - 1.0 is the last grid sample."""

  @abc.abstractmethod
  def reflect(self, index: _NDArray, size: int, /) -> _NDArray:
    """Map integer sample indices to interior ones using boundary reflection."""

  @abc.abstractmethod
  def wrap(self, index: _NDArray, size: int, /) -> _NDArray:
    """Map integer sample indices to interior ones using wrapping."""

  @abc.abstractmethod
  def reflect_clamp(self, index: _NDArray, size: int, /) -> _NDArray:
    """Map integer sample indices to interior ones using reflect-clamp."""


class DualGridtype(Gridtype):
  """Samples are at the center of cells in a uniform partition of the domain.

  For a unit-domain dimension with N samples, each sample 0 <= i < N has position (i + 0.5) / N,
  e.g., [0.125, 0.375, 0.625, 0.875] for N = 4.
  """

  def __init__(self) -> None:
    super().__init__(name='dual')

  def min_size(self) -> int:
    return 1

  def size_in_samples(self, size: int, /) -> int:
    return size

  def point_from_index(self, index: _NDArray, size: int, /) -> _NDArray:
    return (index + 0.5) / size

  def index_from_point(self, point: _NDArray, size: int, /) -> _NDArray:
    return point * size - 0.5

  def reflect(self, index: _NDArray, size: int, /) -> _NDArray:
    index = np.mod(index, size * 2)
    return np.where(index < size, index, 2 * size - 1 - index)

  def wrap(self, index: _NDArray, size: int, /) -> _NDArray:
    return np.mod(index, size)

  def reflect_clamp(self, index: _NDArray, size: int, /) -> _NDArray:
    return np.minimum(np.where(index < 0, -1 - index, index), size - 1)


class PrimalGridtype(Gridtype):
  """Samples are at the vertices of cells in a uniform partition of the domain.

  For a unit-domain dimension with N samples, each sample 0 <= i < N has position i / (N - 1),
  e.g., [0, 1/3, 2/3, 1] for N = 4.
  """

  def __init__(self) -> None:
    super().__init__(name='primal')

  def min_size(self) -> int:
    return 2

  def size_in_samples(self, size: int, /) -> int:
    return size - 1

  def point_from_index(self, index: _NDArray, size: int, /) -> _NDArray:
    return index / (size - 1)

  def index_from_point(self, point: _NDArray, size: int, /) -> _NDArray:
    return point * (size - 1)

  def reflect(self, index: _NDArray, size: int, /) -> _NDArray:
    index = np.mod(index, size * 2 - 2)
    return np.where(index < size, index, 2 * size - 2 - index)

  def wrap(self, index: _NDArray, size: int, /) -> _NDArray:
    return np.mod(index, size - 1)

  def reflect_clamp(self, index: _NDArray, size: int, /) -> _NDArray:
    return np.minimum(np.abs(index), size - 1)


_DICT_GRIDTYPES = {
    'dual': DualGridtype(),
    'primal': PrimalGridtype(),
}

GRIDTYPES = list(_DICT_GRIDTYPES)
r"""Shortcut names for the two predefined grid types (specified per dimension):

| `gridtype` | `'dual'`<br/>`DualGridtype()`<br/>(default) | `'primal'`<br/>`PrimalGridtype()`<br/>&nbsp; |
| --- |:---:|:---:|
| Sample positions in 2D<br/>and in 1D at different resolutions | ![Dual](https://github.com/hhoppe/resampler/raw/main/media/dual_grid_small.png) | ![Primal](https://github.com/hhoppe/resampler/raw/main/media/primal_grid_small.png) |
| Nesting of samples across resolutions | The samples positions do *not* nest. | The *even* samples remain at coarser scale. |
| Number $N_\ell$ of samples (per-dimension) at resolution level $\ell$ | $N_\ell=2^\ell$ | $N_\ell=2^\ell+1$ |
| Position of sample index $i$ within domain $[0, 1]$ | $\frac{i + 0.5}{N}$ ("half-integer" coordinates) | $\frac{i}{N-1}$ |
| Image resolutions ($N_\ell\times N_\ell$) for dyadic scales | $1\times1, ~~2\times2, ~~4\times4, ~~8\times8, ~\ldots$ | $2\times2, ~~3\times3, ~~5\times5, ~~9\times9, ~\ldots$ |

See the source code for extensibility.
"""


def _get_gridtype(gridtype: str | Gridtype) -> Gridtype:
  """Return a `Gridtype`, which can be specified as a name in `GRIDTYPES`."""
  return gridtype if isinstance(gridtype, Gridtype) else _DICT_GRIDTYPES[gridtype]


def _get_gridtypes(
    gridtype: str | Gridtype | None,
    src_gridtype: str | Gridtype | Iterable[str | Gridtype] | None,
    dst_gridtype: str | Gridtype | Iterable[str | Gridtype] | None,
    src_ndim: int,
    dst_ndim: int,
) -> tuple[list[Gridtype], list[Gridtype]]:
  """Return per-dim source and destination grid types given all parameters."""
  if gridtype is None and src_gridtype is None and dst_gridtype is None:
    gridtype = 'dual'
  if gridtype is not None:
    if src_gridtype is not None:
      raise ValueError('Cannot have both gridtype and src_gridtype.')
    if dst_gridtype is not None:
      raise ValueError('Cannot have both gridtype and dst_gridtype.')
    src_gridtype = dst_gridtype = gridtype
  src_gridtype2 = [_get_gridtype(g) for g in np.broadcast_to(np.array(src_gridtype), src_ndim)]
  dst_gridtype2 = [_get_gridtype(g) for g in np.broadcast_to(np.array(dst_gridtype), dst_ndim)]
  return src_gridtype2, dst_gridtype2


@dataclasses.dataclass(frozen=True)
class RemapCoordinates(abc.ABC):
  """Abstract base class for modifying the specified coordinates prior to evaluating the
  reconstruction kernels."""

  @abc.abstractmethod
  def __call__(self, point: _NDArray, /) -> _NDArray:
    ...


@dataclasses.dataclass(frozen=True)
class NoRemapCoordinates(RemapCoordinates):
  """The coordinates are not remapped."""

  def __call__(self, point: _NDArray, /) -> _NDArray:
    return point


@dataclasses.dataclass(frozen=True)
class MirrorRemapCoordinates(RemapCoordinates):
  """The coordinates are reflected across the domain boundaries so that they lie in the unit
  interval.  The resulting function is continuous but not smooth across the boundaries."""

  def __call__(self, point: _NDArray, /) -> _NDArray:
    point = np.mod(point, 2.0)
    return np.where(point >= 1.0, 2.0 - point, point)


@dataclasses.dataclass(frozen=True)
class TileRemapCoordinates(RemapCoordinates):
  """The coordinates are mapped to the unit interval using a "modulo 1.0" operation.  The resulting
  function is generally discontinuous across the domain boundaries."""

  def __call__(self, point: _NDArray, /) -> _NDArray:
    return np.mod(point, 1.0)


@dataclasses.dataclass(frozen=True)
class ExtendSamples(abc.ABC):
  """Abstract base class for replacing references to grid samples exterior to the unit domain by
  affine combinations of interior sample(s) and possibly the constant value (`cval`)."""

  uses_cval: bool = False
  """True if some exterior samples are defined in terms of `cval`, i.e., if the computed weight
  is non-affine."""

  @abc.abstractmethod
  def __call__(
      self, index: _NDArray, weight: _NDArray, size: int, gridtype: Gridtype, /
  ) -> tuple[_NDArray, _NDArray]:
    """Detect references to exterior samples, i.e., entries of `index` that lie outside the
    interval [0, size), and update these indices (and possibly their associated weights) to
    reference only interior samples.  Return `new_index, new_weight`."""


@dataclasses.dataclass(frozen=True)
class ReflectExtendSamples(ExtendSamples):
  """Find the interior sample by reflecting across domain boundaries."""

  def __call__(
      self, index: _NDArray, weight: _NDArray, size: int, gridtype: Gridtype, /
  ) -> tuple[_NDArray, _NDArray]:
    index = gridtype.reflect(index, size)
    return index, weight


@dataclasses.dataclass(frozen=True)
class WrapExtendSamples(ExtendSamples):
  """Wrap the interior samples periodically.  For a `'primal'` grid, the last
  sample is ignored as its value is replaced by the first sample."""

  def __call__(
      self, index: _NDArray, weight: _NDArray, size: int, gridtype: Gridtype, /
  ) -> tuple[_NDArray, _NDArray]:
    index = gridtype.wrap(index, size)
    return index, weight


@dataclasses.dataclass(frozen=True)
class ClampExtendSamples(ExtendSamples):
  """Use the nearest interior sample."""

  def __call__(
      self, index: _NDArray, weight: _NDArray, size: int, gridtype: Gridtype, /
  ) -> tuple[_NDArray, _NDArray]:
    index = index.clip(0, size - 1)
    return index, weight


@dataclasses.dataclass(frozen=True)
class ReflectClampExtendSamples(ExtendSamples):
  """Extend the grid samples from [0, 1] into [-1, 0] using reflection and then define grid
  samples outside [-1, 1] as that of the nearest sample."""

  def __call__(
      self, index: _NDArray, weight: _NDArray, size: int, gridtype: Gridtype, /
  ) -> tuple[_NDArray, _NDArray]:
    index = gridtype.reflect_clamp(index, size)
    return index, weight


@dataclasses.dataclass(frozen=True)
class BorderExtendSamples(ExtendSamples):
  """Let all exterior samples have the constant value (`cval`)."""

  def __init__(self) -> None:
    super().__init__(uses_cval=True)

  def __call__(
      self, index: _NDArray, weight: _NDArray, size: int, gridtype: Gridtype, /
  ) -> tuple[_NDArray, _NDArray]:
    low = index < 0
    weight[low] = 0.0
    index[low] = 0
    high = index >= size
    weight[high] = 0.0
    index[high] = size - 1
    return index, weight


@dataclasses.dataclass(frozen=True)
class ValidExtendSamples(ExtendSamples):
  """Assign all domain samples weight 1 and all outside samples weight 0.
  Compute a weighted reconstruction and divide by the reconstructed weight.
  (A row without exterior samples keeps its weights unchanged.)"""

  def __init__(self) -> None:
    super().__init__(uses_cval=True)

  def __call__(
      self, index: _NDArray, weight: _NDArray, size: int, gridtype: Gridtype, /
  ) -> tuple[_NDArray, _NDArray]:
    low = index < 0
    weight[low] = 0.0
    index[low] = 0
    high = index >= size
    weight[high] = 0.0
    index[high] = size - 1
    sum_weight = weight.sum(axis=-1)
    renormalize = (low | high).any(axis=-1) & (sum_weight != 0.0)
    np.divide(weight, sum_weight[..., None], out=weight, where=renormalize[..., None])
    return index, weight


@dataclasses.dataclass(frozen=True)
class LinearExtendSamples(ExtendSamples):
  """Linearly extrapolate beyond boundary samples."""

  def __call__(
      self, index: _NDArray, weight: _NDArray, size: int, gridtype: Gridtype, /
  ) -> tuple[_NDArray, _NDArray]:
    if size < 2:
      index = gridtype.reflect(index, size)
      return index, weight
    # For each boundary, define new columns in index and weight arrays to represent the last and
    # next-to-last samples.  When we later construct the sparse resize matrix, we will sum the
    # duplicate index entries.
    low = index < 0
    high = index >= size
    w = np.empty((*weight.shape[:-1], weight.shape[-1] + 4), weight.dtype)
    x = index
    w[..., -4] = ((1 - x) * weight).sum(where=low, axis=-1)
    w[..., -3] = (x * weight).sum(where=low, axis=-1)
    x = (size - 1) - index
    w[..., -2] = (x * weight).sum(where=high, axis=-1)
    w[..., -1] = ((1 - x) * weight).sum(where=high, axis=-1)
    weight[low] = 0.0
    index[low] = 0
    weight[high] = 0.0
    index[high] = size - 1
    w[..., :-4] = weight
    weight = w
    new_index = np.empty(w.shape, index.dtype)
    new_index[..., :-4] = index
    # Let matrix (including zero values) be banded.
    new_index[..., -4:] = np.where(w[..., -4:] != 0.0, [0, 1, size - 2, size - 1], index[..., :1])
    index = new_index
    return index, weight


@dataclasses.dataclass(frozen=True)
class QuadraticExtendSamples(ExtendSamples):
  """Quadratically extrapolate beyond boundary samples."""

  def __call__(
      self, index: _NDArray, weight: _NDArray, size: int, gridtype: Gridtype, /
  ) -> tuple[_NDArray, _NDArray]:
    # [Keys 1981] suggests this as x[-1] = 3*x[0] - 3*x[1] + x[2], calling it "cubic precision",
    # but it seems just quadratic.
    if size < 3:
      index = gridtype.reflect(index, size)
      return index, weight
    low = index < 0
    high = index >= size
    w = np.empty((*weight.shape[:-1], weight.shape[-1] + 6), weight.dtype)
    x = index
    w[..., -6] = (((0.5 * x - 1.5) * x + 1) * weight).sum(where=low, axis=-1)
    w[..., -5] = (((-x + 2) * x) * weight).sum(where=low, axis=-1)
    w[..., -4] = (((0.5 * x - 0.5) * x) * weight).sum(where=low, axis=-1)
    x = (size - 1) - index
    w[..., -3] = (((0.5 * x - 0.5) * x) * weight).sum(where=high, axis=-1)
    w[..., -2] = (((-x + 2) * x) * weight).sum(where=high, axis=-1)
    w[..., -1] = (((0.5 * x - 1.5) * x + 1) * weight).sum(where=high, axis=-1)
    weight[low] = 0.0
    index[low] = 0
    weight[high] = 0.0
    index[high] = size - 1
    w[..., :-6] = weight
    weight = w
    new_index = np.empty(w.shape, index.dtype)
    new_index[..., :-6] = index
    # Let matrix (including zero values) be banded.
    new_index[..., -6:] = np.where(
        w[..., -6:] != 0.0, [0, 1, 2, size - 3, size - 2, size - 1], index[..., :1]
    )
    index = new_index
    return index, weight


@dataclasses.dataclass(frozen=True)
class OverrideExteriorValue:
  """Base class to set the value outside some domain extent to a constant value (`cval`)."""

  boundary_antialiasing: bool = True
  """Antialias the pixel values adjacent to the boundary of the extent."""

  uses_cval: bool = False
  """Modify some weights to introduce references to the `cval` constant value."""

  def __call__(self, weight: _NDArray, point: _NDArray, /) -> None:
    """For all `point` outside some extent, modify the weight to be zero."""

  def override_using_signed_distance(
      self, weight: _NDArray, point: _NDArray, signed_distance: _NDArray, /
  ) -> None:
    """Reduce sample weights for "outside" values based on the signed distance function,
    to effectively assign the constant value `cval`."""
    all_points_inside_domain = np.all(signed_distance <= 0.0)
    if all_points_inside_domain:
      return
    if self.boundary_antialiasing and min(point.shape, default=0) >= 2:
      # For discontinuous coordinate mappings, we may need to somehow ignore
      # the large finite differences computed across the map discontinuities.
      gradient = np.gradient(point)
      gradient_norm = np.linalg.norm(np.atleast_2d(gradient), axis=0)
      signed_distance_in_samples = signed_distance / (gradient_norm + 1e-20)
      # Opacity is in linear space, which is correct if Gamma is set.
      opacity = (0.5 - signed_distance_in_samples).clip(0.0, 1.0)
      weight *= opacity[..., None]
    else:
      is_outside = signed_distance > 0.0
      weight[is_outside, :] = 0.0


@dataclasses.dataclass(frozen=True)
class NoOverrideExteriorValue(OverrideExteriorValue):
  """The function value is not overridden."""

  def __call__(self, weight: _NDArray, point: _NDArray, /) -> None:
    pass


@dataclasses.dataclass(frozen=True)
class UnitDomainOverrideExteriorValue(OverrideExteriorValue):
  """Values outside the unit interval [0, 1] are replaced by the constant `cval`."""

  def __init__(self, **kwargs: Any) -> None:
    super().__init__(uses_cval=True, **kwargs)

  def __call__(self, weight: _NDArray, point: _NDArray, /) -> None:
    signed_distance = abs(point - 0.5) - 0.5  # Boundaries at 0.0 and 1.0.
    self.override_using_signed_distance(weight, point, signed_distance)


@dataclasses.dataclass(frozen=True)
class PlusMinusOneOverrideExteriorValue(OverrideExteriorValue):
  """Values outside the interval [-1, 1] are replaced by the constant `cval`."""

  def __init__(self, **kwargs: Any) -> None:
    super().__init__(uses_cval=True, **kwargs)

  def __call__(self, weight: _NDArray, point: _NDArray, /) -> None:
    signed_distance = abs(point) - 1.0  # Boundaries at -1.0 and 1.0.
    self.override_using_signed_distance(weight, point, signed_distance)


@dataclasses.dataclass(frozen=True)
class Boundary:
  """Domain boundary rules.  These define the reconstruction over the source domain near and beyond
  the domain boundaries.  The rules may be specified separately for each domain dimension."""

  name: str = ''
  """Boundary rule name."""

  coord_remap: RemapCoordinates = NoRemapCoordinates()
  """Modify specified coordinates prior to evaluating the reconstruction kernels."""

  extend_samples: ExtendSamples = ReflectExtendSamples()
  """Define the value of each grid sample outside the unit domain as an affine combination of
  interior sample(s) and possibly the constant value (`cval`)."""

  override_value: OverrideExteriorValue = NoOverrideExteriorValue()
  """Set the value outside some extent to a constant value (`cval`)."""

  @property
  def uses_cval(self) -> bool:
    """True if weights may be non-affine, involving the constant value (`cval`)."""
    return self.extend_samples.uses_cval or self.override_value.uses_cval

  def preprocess_coordinates(self, point: _NDArray, /) -> _NDArray:
    """Modify coordinates prior to evaluating the filter kernels."""
    # Antialiasing across the tile boundaries may be feasible but seems hard.
    point = self.coord_remap(point)
    return point

  def fold(
      self, index: _NDArray, weight: _NDArray, point: _NDArray, size: int, gridtype: Gridtype, /
  ) -> tuple[_NDArray, _NDArray]:
    """Fold the kernel taps that reference exterior samples onto interior samples (and `cval`)."""
    index, weight = self.extend_samples(index, weight, size, gridtype)
    self.override_reconstruction(weight, point)
    return index, weight

  def override_reconstruction(self, weight: _NDArray, point: _NDArray, /) -> None:
    """For points outside an extent, modify weight to zero to assign `cval`."""
    self.override_value(weight, point)


_DICT_BOUNDARIES = {
    'reflect': Boundary('reflect', extend_samples=ReflectExtendSamples()),
    'wrap': Boundary('wrap', extend_samples=WrapExtendSamples()),
    'tile': Boundary(
        'tile', coord_remap=TileRemapCoordinates(), extend_samples=ReflectExtendSamples()
    ),
    'clamp': Boundary('clamp', extend_samples=ClampExtendSamples()),
    'border': Boundary('border', extend_samples=BorderExtendSamples()),
    'natural': Boundary(
        'natural',
        extend_samples=ValidExtendSamples(),
        override_value=UnitDomainOverrideExteriorValue(),
    ),
    'linear_constant': Boundary(
        'linear_constant',
        extend_samples=LinearExtendSamples(),
        override_value=UnitDomainOverrideExteriorValue(),
    ),
    'quadratic_constant': Boundary(
        'quadratic_constant',
        extend_samples=QuadraticExtendSamples(),
        override_value=UnitDomainOverrideExteriorValue(),
    ),
    'reflect_clamp': Boundary('reflect_clamp', extend_samples=ReflectClampExtendSamples()),
    'constant': Boundary(
        'constant',
        extend_samples=ReflectExtendSamples(),
        override_value=UnitDomainOverrideExteriorValue(),
    ),
    'linear': Boundary('linear', extend_samples=LinearExtendSamples()),
    'quadratic': Boundary('quadratic', extend_samples=QuadraticExtendSamples()),
}

BOUNDARIES = list(_DICT_BOUNDARIES)
"""Shortcut names for some predefined boundary rules (as defined by `_DICT_BOUNDARIES`):

| name                   | a.k.a. / comments |
|------------------------|-------------------|
| `'reflect'`            | *reflected*, *symm*, *symmetric*, *mirror*, *grid-mirror* |
| `'wrap'`               | *periodic*, *repeat*, *grid-wrap* |
| `'tile'`               | like `'reflect'` within unit domain, then tile discontinuously |
| `'clamp'`              | *clamped*, *nearest*, *edge*, *clamp-to-edge*, repeat last sample |
| `'border'`             | *grid-constant*, use `cval` for samples outside unit domain |
| `'natural'`            | *renormalize* using only interior samples, use `cval` outside domain |
| `'reflect_clamp'`      | *mirror-clamp-to-edge* |
| `'constant'`           | like `'reflect'` but replace by `cval` outside unit domain |
| `'linear'`             | extrapolate from 2 last samples |
| `'quadratic'`          | extrapolate from 3 last samples |
| `'linear_constant'`    | like `'linear'` but replace by `cval` outside unit domain |
| `'quadratic_constant'` | like `'quadratic'` but replace by `cval` outside unit domain |

These boundary rules may be specified per dimension.  See the source code for extensibility
using the classes `RemapCoordinates`, `ExtendSamples`, and `OverrideExteriorValue`.

**Boundary rules illustrated in 1D:**

<center>
<img src="https://github.com/hhoppe/resampler/raw/main/media/boundary_rules_in_1D.png" width="100%"/>
</center>

**Boundary rules illustrated in 2D:**

<center>
<img src="https://github.com/hhoppe/resampler/raw/main/media/boundary_rules_in_2D.png" width="100%"/>
</center>
"""

_OFTUSED_BOUNDARIES = (
    'reflect wrap tile clamp border natural linear_constant quadratic_constant'.split()
)
"""A useful subset of `BOUNDARIES` for visualization in figures."""


def _get_boundary(boundary: str | Boundary, /) -> Boundary:
  """Return a `Boundary`, which can be specified as a name in `BOUNDARIES`."""
  return boundary if isinstance(boundary, Boundary) else _DICT_BOUNDARIES[boundary]


@dataclasses.dataclass(frozen=True)
class Filter(abc.ABC):
  """Abstract base class for filter kernel functions.

  Each kernel is assumed to be a zero-phase filter, i.e., to be symmetric in a support
  interval [-radius, radius].  (Some sites instead define kernels over the interval [0, N]
  where N = 2 * radius.)

  Portions of this code are adapted from the C++ library in
  https://github.com/hhoppe/Mesh-processing-library/blob/main/libHh/Filter.cpp

  See also https://hhoppe.com/proj/filtering/.
  """

  name: str
  """Filter kernel name."""

  radius: float
  """Max absolute value of x for which self(x) is nonzero."""

  interpolating: bool = True
  """True if self(0) == 1.0 and self(i) == 0.0 for all nonzero integers i."""

  continuous: bool = True
  """True if the kernel function has $C^0$ continuity."""

  partition_of_unity: bool = True
  """True if the convolution of the kernel with a Dirac comb reproduces the
  unity function."""

  unit_integral: bool = True
  """True if the integral of the kernel function is 1."""

  requires_digital_filter: bool = False
  """True if the filter needs a pre/post digital filter for interpolation."""

  @abc.abstractmethod
  def __call__(self, x: _ArrayLike, /) -> _NDArray:
    """Return evaluation of filter kernel at locations x."""


class ImpulseFilter(Filter):
  """See https://en.wikipedia.org/wiki/Dirac_delta_function."""

  def __init__(self) -> None:
    super().__init__(name='impulse', radius=1e-20, continuous=False, partition_of_unity=False)

  def __call__(self, x: _ArrayLike, /) -> _NDArray:
    raise AssertionError('The Impulse is infinitely narrow, so cannot be directly evaluated.')


class BoxFilter(Filter):
  """See https://en.wikipedia.org/wiki/Box_function.

  The kernel function has value 1.0 over the half-open interval [-.5, .5).
  """

  def __init__(self) -> None:
    super().__init__(name='box', radius=0.5, continuous=False)

  def __call__(self, x: _ArrayLike, /) -> _NDArray:
    use_asymmetric = True
    if use_asymmetric:
      x = np.asarray(x)
      return np.where((-0.5 <= x) & (x < 0.5), 1.0, 0.0)
    x = np.abs(x)
    return np.where(x < 0.5, 1.0, np.where(x == 0.5, 0.5, 0.0))


class TrapezoidFilter(Filter):
  """Filter for antialiased "area-based" filtering.

  Args:
    radius: Specifies the support [-radius, radius] of the filter, where 0.5 < radius <= 1.0.
      The special case `radius = None` is a placeholder that indicates that the filter will be
      replaced by a trapezoid of the appropriate radius (based on scaling) for correct
      antialiasing in both minification and magnification.

  This filter is similar to the BoxFilter but with linearly sloped sides.  It has value 1.0
  in the interval abs(x) <= 1.0 - radius and decreases linearly to value 0.0 in the interval
  1.0 - radius <= abs(x) <= radius, always with value 0.5 at x = 0.5.
  """

  def __init__(self, *, radius: float | None = None) -> None:
    if radius is None:
      super().__init__(name='trapezoid', radius=0.0)
      return
    if not 0.5 < radius <= 1.0:
      raise ValueError(f'Radius {radius} is outside the range (0.5, 1.0].')
    super().__init__(name=f'trapezoid_{radius}', radius=radius)

  def __call__(self, x: _ArrayLike, /) -> _NDArray:
    x = np.abs(x)
    assert 0.5 < self.radius <= 1.0
    return ((0.5 + 0.25 / (self.radius - 0.5)) - (0.5 / (self.radius - 0.5)) * x).clip(0.0, 1.0)


class TriangleFilter(Filter):
  """See https://en.wikipedia.org/wiki/Triangle_function.

  Also known as the hat or tent function.  It is used for piecewise-linear
  (or bilinear, or trilinear, ...) interpolation.
  """

  def __init__(self) -> None:
    super().__init__(name='triangle', radius=1.0)

  def __call__(self, x: _ArrayLike, /) -> _NDArray:
    return (1.0 - np.abs(x)).clip(0.0, 1.0)


class CubicFilter(Filter):
  """Family of cubic filters parameterized by two scalar parameters.

  Args:
    b: first scalar parameter.
    c: second scalar parameter.

  See https://en.wikipedia.org/wiki/Mitchell%E2%80%93Netravali_filters and
  https://doi.org/10.1145/378456.378514.

  [D. P. Mitchell and A. N. Netravali. Reconstruction filters in computer graphics.
  Computer Graphics (Proceedings of ACM SIGGRAPH 1988), 22(4):221-228, 1988.]

  - The filter has quadratic precision iff b + 2 * c == 1.
  - The filter is interpolating iff b == 0.
  - (b=1, c=0) is the (non-interpolating) cubic B-spline basis;
  - (b=1/3, c=1/3) is the Mitchell filter;
  - (b=0, c=0.5) is the Catmull-Rom spline (which has cubic precision);
  - (b=0, c=0.75) is the "sharper cubic" used in Photoshop and OpenCV.
  """

  def __init__(self, *, b: float, c: float, name: str | None = None) -> None:
    name = f'cubic_b{b}_c{c}' if name is None else name
    interpolating = b == 0
    super().__init__(name=name, radius=2.0, interpolating=interpolating)
    self.b, self.c = b, c

  def __call__(self, x: _ArrayLike, /) -> _NDArray:
    x = np.abs(x)
    b, c = self.b, self.c
    f3, f2, f0 = 2 - 9 / 6 * b - c, -3 + 2 * b + c, 1 - 1 / 3 * b
    g3, g2, g1, g0 = -b / 6 - c, b + 5 * c, -2 * b - 8 * c, 8 / 6 * b + 4 * c
    # (np.polynomial.polynomial.polyval(x, [f0, 0, f2, f3]) is almost
    # twice as slow; see also https://stackoverflow.com/questions/24065904)
    v01 = ((f3 * x + f2) * x) * x + f0
    v12 = ((g3 * x + g2) * x + g1) * x + g0
    return np.where(x < 1.0, v01, np.where(x < 2.0, v12, 0.0))


class CatmullRomFilter(CubicFilter):
  """Cubic filter with cubic precision.  Also known as Keys filter.

  [E. Catmull, R. Rom.  A class of local interpolating splines.  Computer aided geometric
  design, 1974]
  [Wikipedia](https://en.wikipedia.org/wiki/Cubic_Hermite_spline#Catmull%E2%80%93Rom_spline)

  [R. G. Keys.  Cubic convolution interpolation for digital image processing.
  IEEE Trans. on Acoustics, Speech, and Signal Processing, 29(6), 1981.]
  https://ieeexplore.ieee.org/document/1163711/.
  """

  def __init__(self) -> None:
    super().__init__(b=0, c=0.5, name='cubic')


class MitchellFilter(CubicFilter):
  """See https://doi.org/10.1145/378456.378514.

  [D. P. Mitchell and A. N. Netravali.  Reconstruction filters in computer graphics.  Computer
  Graphics (Proceedings of ACM SIGGRAPH 1988), 22(4):221-228, 1988.]
  """

  def __init__(self) -> None:
    super().__init__(b=1 / 3, c=1 / 3, name='mitchell')


class SharpCubicFilter(CubicFilter):
  """Cubic filter that is sharper than Catmull-Rom filter.

  Used by some tools including OpenCV and Photoshop.

  See https://en.wikipedia.org/wiki/Mitchell%E2%80%93Netravali_filters and
  https://entropymine.com/resamplescope/notes/photoshop/.
  """

  def __init__(self) -> None:
    super().__init__(b=0, c=0.75, name='sharpcubic')


class LanczosFilter(Filter):
  """High-quality filter: sinc function modulated by a sinc window.

  Args:
    radius: Specifies the support window [-radius, radius] over which the filter is nonzero.
    sampled: If True, use a discretized approximation for improved speed.

  See https://en.wikipedia.org/wiki/Lanczos_kernel.
  """

  def __init__(self, *, radius: int, sampled: bool = True) -> None:
    super().__init__(
        name=f'lanczos_{radius}', radius=radius, partition_of_unity=False, unit_integral=False
    )

    @_cache_sampled_1d_function(xmin=-radius, xmax=radius, enable=sampled)
    def _eval(x: _ArrayLike) -> _NDArray:
      x = np.abs(x)
      # Note that window[n] = sinc(2*n/N - 1), with 0 <= n <= N.
      # But, x = n - N/2, or equivalently, n = x + N/2, with -N/2 <= x <= N/2.
      window = _sinc(x / radius)  # Zero-phase function w_0(x).
      return np.where(x < radius, _sinc(x) * window, 0.0)

    self._function = _eval

  def __call__(self, x: _ArrayLike, /) -> _NDArray:
    return self._function(x)


class GeneralizedHammingFilter(Filter):
  """Sinc function modulated by a Hamming window.

  Args:
    radius: Specifies the support window [-radius, radius] over which the filter is nonzero.
    a0: Scalar parameter, where 0.0 < a0 < 1.0.  The case of a0=0.5 is the Hann filter.

  See https://en.wikipedia.org/wiki/Window_function#Hann_and_Hamming_windows,
  and hamming() in https://github.com/scipy/scipy/blob/main/scipy/signal/windows/_windows.py.

  Note that `'hamming3'` is `(radius=3, a0=25/46)`, which is close to but different from `a0=0.54`.

  See also np.hamming() and np.hanning().
  """

  def __init__(self, *, radius: int, a0: float) -> None:
    super().__init__(
        name=f'hamming_{radius}_{a0}',
        radius=radius,
        partition_of_unity=False,  # 1:1.00242  av=1.00188  sd=0.00052909
        unit_integral=False,  # 1.00188
    )
    assert 0.0 < a0 < 1.0
    self.a0 = a0

  def __call__(self, x: _ArrayLike, /) -> _NDArray:
    x = np.abs(x)
    # Note that window[n] = a0 - (1 - a0) * cos(2 * pi * n / N), 0 <= n <= N.
    # With n = x + N/2, we get the zero-phase function w_0(x):
    window = self.a0 + (1.0 - self.a0) * np.cos(np.pi / self.radius * x)
    return np.where(x < self.radius, _sinc(x) * window, 0.0)


class KaiserFilter(Filter):
  """Sinc function modulated by a Kaiser-Bessel window.

  See https://en.wikipedia.org/wiki/Kaiser_window, and example use in:
  [Karras et al. 2021.  Alias-free generative adversarial networks.
  https://arxiv.org/pdf/2106.12423.pdf].

  See also np.kaiser().

  Args:
    radius: Value L/2 in the definition.  It may be fractional for a (digital) resizing filter
      (sample spacing s != 1) with an even number of samples (dual grid), e.g., Eq. (6)
      in [Karras et al. 2021] --- this affects the precise shape of the window function.
    beta: Determines the trade-off between main-lobe width and side-lobe level.
    sampled: If True, use a discretized approximation for improved speed.
  """

  def __init__(self, *, radius: float, beta: float, sampled: bool = True) -> None:
    assert beta >= 0.0
    super().__init__(
        name=f'kaiser_{radius}_{beta}', radius=radius, partition_of_unity=False, unit_integral=False
    )

    @_cache_sampled_1d_function(xmin=-math.ceil(radius), xmax=math.ceil(radius), enable=sampled)
    def _eval(x: _ArrayLike) -> _NDArray:
      x = np.abs(x)
      window = np.i0(beta * np.sqrt((1.0 - np.square(x / radius)).clip(0.0, 1.0))) / np.i0(beta)
      return np.where(x <= radius + 1e-6, _sinc(x) * window, 0.0)

    self._function = _eval

  def __call__(self, x: _ArrayLike, /) -> _NDArray:
    return self._function(x)


class BsplineFilter(Filter):
  """B-spline of a non-negative degree.

  Args:
    degree: The polynomial degree of the B-spline segments.
      With `degree=0`, it is like `BoxFilter` except with f(0.5) = f(-0.5) = 0.
      With `degree=1`, it is identical to `TriangleFilter`.
      With `degree >= 2`, it is no longer interpolating.

  See [Carl de Boor.  A practical guide to splines.  Springer, 2001.]
  https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BSpline.html
  """

  def __init__(self, *, degree: int) -> None:
    if degree < 0:
      raise ValueError(f'Bspline of degree {degree} is invalid.')
    radius = (degree + 1) / 2
    interpolating = degree <= 1
    super().__init__(
        name=f'bspline{degree}',
        radius=radius,
        interpolating=interpolating,
        continuous=degree >= 1,
    )
    t = list(range(degree + 2))
    self._bspline = scipy.interpolate.BSpline.basis_element(t)

  def __call__(self, x: _ArrayLike, /) -> _NDArray:
    x = np.abs(x)
    return np.where(x < self.radius, self._bspline(x + self.radius), 0.0)


class CardinalBsplineFilter(Filter):
  """Interpolating B-spline, achieved with aid of digital pre or post filter.

  Args:
    degree: The polynomial degree of the B-spline segments.
    sampled: If True, use a discretized approximation for improved speed.

  See [Hou and Andrews.  Cubic splines for image interpolation and digital filtering, 1978] and
  [Unser et al.  Fast B-spline transforms for continuous image representation and interpolation,
  1991].
  """

  def __init__(self, *, degree: int, sampled: bool = True) -> None:
    if degree < 0:
      raise ValueError(f'Bspline of degree {degree} is invalid.')
    self.degree = degree
    radius = (degree + 1) / 2
    super().__init__(
        name=f'cardinal{degree}',
        radius=radius,
        requires_digital_filter=degree >= 2,
        continuous=degree >= 1,
    )
    t = list(range(degree + 2))
    bspline = scipy.interpolate.BSpline.basis_element(t)

    @_cache_sampled_1d_function(xmin=-radius, xmax=radius, enable=sampled)
    def _eval(x: _ArrayLike) -> _NDArray:
      x = np.abs(x)
      return np.where(x < radius, bspline(x + radius), 0.0)

    self._function = _eval

  def __call__(self, x: _ArrayLike, /) -> _NDArray:
    return self._function(x)


class OmomsFilter(Filter):
  """OMOMS interpolating filter, with aid of digital pre or post filter.

  Args:
    degree: The polynomial degree of the filter segments.

  Optimal MOMS (maximal-order-minimal-support) function; see [Blu and Thevenaz, MOMS: Maximal-order
  interpolation of minimal support, 2001].
  https://infoscience.epfl.ch/record/63074/files/blu0101.pdf
  """

  def __init__(self, *, degree: int) -> None:
    if degree not in (3, 5):
      raise ValueError(f'Degree {degree} not supported.')
    super().__init__(name=f'omoms{degree}', radius=(degree + 1) / 2, requires_digital_filter=True)
    self.degree = degree

  def __call__(self, x: _ArrayLike, /) -> _NDArray:
    x = np.abs(x)
    match self.degree:
      case 3:
        v01 = ((0.5 * x - 1.0) * x + 3 / 42) * x + 26 / 42
        v12 = ((-7 / 42 * x + 1.0) * x - 85 / 42) * x + 58 / 42
        return np.where(x < 1.0, v01, np.where(x < 2.0, v12, 0.0))
      case 5:
        v01 = ((((-1 / 12 * x + 1 / 4) * x - 5 / 99) * x - 9 / 22) * x - 1 / 792) * x + 229 / 440
        v12 = (
            (((1 / 24 * x - 3 / 8) * x + 505 / 396) * x - 83 / 44) * x + 1351 / 1584
        ) * x + 839 / 2640
        v23 = (
            (((-1 / 120 * x + 1 / 8) * x - 299 / 396) * x + 101 / 44) * x - 27811 / 7920
        ) * x + 5707 / 2640
        return np.where(x < 1.0, v01, np.where(x < 2.0, v12, np.where(x < 3.0, v23, 0.0)))
      case _:
        raise ValueError(self.degree)


class GaussianFilter(Filter):
  r"""See https://en.wikipedia.org/wiki/Gaussian_function.

  Args:
    standard_deviation: Sets the Gaussian $\sigma$.  The default value is 1.25/3.0, which
      creates a kernel that is as-close-as-possible to a partition of unity.
  """

  DEFAULT_STANDARD_DEVIATION = 1.25 / 3.0
  """This value creates a kernel that is as-close-as-possible to a partition of unity; see
  mesh_processing/test/GridOp_test.cpp: `0.93503:1.06497     av=1           sd=0.0459424`.
  Another possibility is 0.5, as suggested on p. 4 of [Ken Turkowski.  Filters for common
  resampling tasks, 1990] for kernels with a support of 3 pixels.
  https://cadxfem.org/inf/ResamplingFilters.pdf
  """

  def __init__(self, *, standard_deviation: float = DEFAULT_STANDARD_DEVIATION) -> None:
    super().__init__(
        name=f'gaussian_{standard_deviation:.3f}',
        radius=np.ceil(8.0 * standard_deviation),  # Sufficiently large.
        interpolating=False,
        partition_of_unity=False,
    )
    self.standard_deviation = standard_deviation

  def __call__(self, x: _ArrayLike, /) -> _NDArray:
    x = np.abs(x)
    sdv = self.standard_deviation
    v0r = np.exp(np.square(x / sdv) / -2.0) / (np.sqrt(math.tau) * sdv)
    return np.where(x < self.radius, v0r, 0.0)


class NarrowBoxFilter(Filter):
  """Compact footprint, used for visualization of grid sample location.

  Args:
    radius: Specifies the support [-radius, radius] of the narrow box function.  (The default
      value 0.199 is an inexact 0.2 to avoid numerical ambiguities.)
  """

  def __init__(self, *, radius: float = 0.199) -> None:
    super().__init__(
        name='narrowbox',
        radius=radius,
        continuous=False,
        unit_integral=False,
        partition_of_unity=False,
    )

  def __call__(self, x: _ArrayLike, /) -> _NDArray:
    radius = self.radius
    magnitude = 1.0
    x = np.asarray(x)
    return np.where((-radius <= x) & (x < radius), magnitude, 0.0)


_DEFAULT_FILTER = 'lanczos3'

_DICT_FILTERS = {
    'impulse': ImpulseFilter(),
    'box': BoxFilter(),
    'trapezoid': TrapezoidFilter(),
    'triangle': TriangleFilter(),
    'cubic': CatmullRomFilter(),
    'sharpcubic': SharpCubicFilter(),
    'lanczos3': LanczosFilter(radius=3),
    'lanczos5': LanczosFilter(radius=5),
    'lanczos10': LanczosFilter(radius=10),
    'cardinal3': CardinalBsplineFilter(degree=3),
    'cardinal5': CardinalBsplineFilter(degree=5),
    'omoms3': OmomsFilter(degree=3),
    'omoms5': OmomsFilter(degree=5),
    'hamming3': GeneralizedHammingFilter(radius=3, a0=25 / 46),
    'kaiser3': KaiserFilter(radius=3.0, beta=7.12),
    'gaussian': GaussianFilter(),
    'bspline3': BsplineFilter(degree=3),
    'mitchell': MitchellFilter(),
    'narrowbox': NarrowBoxFilter(),
    # Not in FILTERS:
    'hamming1': GeneralizedHammingFilter(radius=1, a0=0.54),
    'hann3': GeneralizedHammingFilter(radius=3, a0=0.5),
    'lanczos4': LanczosFilter(radius=4),
}

FILTERS = list(itertools.takewhile(lambda x: x != 'hamming1', _DICT_FILTERS))
r"""Shortcut names for some predefined filter kernels (specified per dimension).
The names expand to:

| name           | `Filter`                      | a.k.a. / comments |
|----------------|-------------------------------|-------------------|
| `'impulse'`    | `ImpulseFilter()`             | *nearest* |
| `'box'`        | `BoxFilter()`                 | non-antialiased box, e.g. ImageMagick |
| `'trapezoid'`  | `TrapezoidFilter()`           | *area* antialiasing, e.g. `cv.INTER_AREA` |
| `'triangle'`   | `TriangleFilter()`            | *linear*  (*bilinear* in 2D), spline `order=1` |
| `'cubic'`      | `CatmullRomFilter()`          | *catmullrom*, *keys*, *bicubic* |
| `'sharpcubic'` | `SharpCubicFilter()`          | `cv.INTER_CUBIC`, `torch 'bicubic'` |
| `'lanczos3'`   | `LanczosFilter`(radius=3)     | support window [-3, 3] |
| `'lanczos5'`   | `LanczosFilter`(radius=5)     | [-5, 5] |
| `'lanczos10'`  | `LanczosFilter`(radius=10)    | [-10, 10] |
| `'cardinal3'`  | `CardinalBsplineFilter`(degree=3) | *spline interpolation*, `order=3`, *GF* |
| `'cardinal5'`  | `CardinalBsplineFilter`(degree=5) | *spline interpolation*, `order=5`, *GF* |
| `'omoms3'`     | `OmomsFilter`(degree=3)       | non-$C^1$, [-2, 2], *GF* |
| `'omoms5'`     | `OmomsFilter`(degree=5)       | non-$C^1$, [-3, 3], *GF* |
| `'hamming3'`   | `GeneralizedHammingFilter`(...) | (radius=3, a0=25/46) |
| `'kaiser3'`    | `KaiserFilter`(radius=3.0, beta=7.12) | |
| `'gaussian'`   | `GaussianFilter()`            | non-interpolating, default $\sigma=1.25/3$ |
| `'bspline3'`   | `BsplineFilter`(degree=3)     | non-interpolating |
| `'mitchell'`   | `MitchellFilter()`            | *mitchellcubic* |
| `'narrowbox'`  | `NarrowBoxFilter()`           | for visualization of sample positions |

The comment label *GF* denotes a [generalized filter](https://hhoppe.com/proj/filtering/), formed
as the composition of a finitely supported kernel and a discrete inverse convolution.

**Some example filter kernels:**

<center>
<img src="https://github.com/hhoppe/resampler/raw/main/media/filter_summary.png" width="100%"/>
</center>

<br/>A more extensive set of filters is presented [here](#plots_of_filters) in the
[notebook](https://colab.research.google.com/github/hhoppe/resampler/blob/main/resampler_notebook.ipynb),
together with visualizations and analyses of the filter properties.
See the source code for extensibility.
"""


def _get_filter(filter: str | Filter, /) -> Filter:
  """Return a `Filter`, which can be specified as a name string key in `FILTERS`."""
  return filter if isinstance(filter, Filter) else _DICT_FILTERS[filter]


def _to_float_01(array: _Array, /, dtype: _DTypeLike) -> _Array:
  """Scale uint to the range [0.0, 1.0], and clip float to [0.0, 1.0]."""
  array_dtype = _arr_dtype(array)
  dtype = np.dtype(dtype)
  assert np.issubdtype(dtype, np.floating)
  match array_dtype.type:
    case np.uint8 | np.uint16 | np.uint32:
      if _arr_arraylib(array) == 'numpy':
        result: Any = np.multiply(array, 1 / np.iinfo(array_dtype).max, dtype=dtype)
        return result
      return typing.cast(_Array, _arr_astype(array, dtype) / np.iinfo(array_dtype).max)
    case _:
      assert np.issubdtype(array_dtype, np.floating)
      return _arr_clip(array, 0.0, 1.0, dtype)


def _from_float(array: _Array, /, dtype: _DTypeLike) -> _Array:
  """Convert a float in range [0.0, 1.0] to uint or float type."""
  assert np.issubdtype(_arr_dtype(array), np.floating)
  dtype = np.dtype(dtype)
  match dtype.type:
    case np.uint8 | np.uint16:
      scale32 = typing.cast(float, np.float32(np.iinfo(dtype.name).max))
      return _arr_astype(typing.cast(_Array, array * scale32 + 0.5), dtype)
    case np.uint32:
      scale64 = typing.cast(float, np.float64(np.iinfo(dtype.name).max))
      return _arr_astype(typing.cast(_Array, array * scale64 + 0.5), dtype)
    case _:
      assert np.issubdtype(dtype, np.floating)
      return _arr_astype(array, dtype)


@dataclasses.dataclass(frozen=True)
class Gamma(abc.ABC):
  """Abstract base class for transfer functions on sample values.

  Image/video content is often stored using a color component transfer function.
  See https://en.wikipedia.org/wiki/Gamma_correction.

  Converts between integer types and [0.0, 1.0] internal value range.
  """

  name: str
  """Name of component transfer function."""

  @abc.abstractmethod
  def decode(self, array: _Array, /, dtype: _DTypeLike = np.float32) -> _Array:
    """Decode source sample values into floating-point, possibly nonlinearly.

    Uint source values are mapped to the range [0.0, 1.0].
    """

  @abc.abstractmethod
  def encode(self, array: _Array, /, dtype: _DTypeLike) -> _Array:
    """Encode float signal into destination samples, possibly nonlinearly.

    Uint destination values are mapped from the range [0.0, 1.0].

    Note that `IdentityGamma` does not clip non-integer destination types to the range [0.0, 1.0].
    If that is desired, it can be performed as a postprocess using `output.clip(0.0, 1.0)`.
    """


class IdentityGamma(Gamma):
  """Identity component transfer function."""

  def __init__(self) -> None:
    super().__init__('identity')

  def decode(self, array: _Array, /, dtype: _DTypeLike = np.float32) -> _Array:
    dtype = np.dtype(dtype)
    assert np.issubdtype(dtype, np.inexact)
    if np.issubdtype(_arr_dtype(array), np.unsignedinteger):
      return _to_float_01(array, dtype)
    return _arr_astype(array, dtype)

  def encode(self, array: _Array, /, dtype: _DTypeLike) -> _Array:
    dtype = np.dtype(dtype)
    assert np.issubdtype(dtype, np.number)
    if np.issubdtype(dtype, np.unsignedinteger):
      return _from_float(_arr_clip(array, 0.0, 1.0), dtype)
    if np.issubdtype(dtype, np.integer):
      # The conversion to int truncates toward zero, so shift by 0.5 away from zero to round.
      shifted = _arr_where(typing.cast(_Array, array < 0.0), array - 0.5, array + 0.5)
      return _arr_astype(shifted, dtype)
    return _arr_astype(array, dtype)


@functools.lru_cache(maxsize=16)
def _decode_table(gamma: Gamma, dtype: _DType, num: int, arraylib: str, /) -> Any:
  """Return the decoded values of the `num` unsigned-integer sample values, as a lookup table."""
  return _make_array(gamma.decode(np.arange(num, dtype=dtype) / (num - 1), dtype), arraylib)


def _decode_using_table(gamma: Gamma, array: _Array, dtype: _DType, /) -> _Array | None:
  """Decode 8- or 16-bit unsigned samples through a lookup table, or return None for other types."""
  num = {np.dtype(np.uint8): 256, np.dtype(np.uint16): 65536}.get(_arr_dtype(array))
  if num is None:
    return None
  return _arr_getitem(_decode_table(gamma, dtype, num, _arr_arraylib(array)), array)


class PowerGamma(Gamma):
  """Gamma correction using a power function."""

  def __init__(self, power: float) -> None:
    super().__init__(name=f'power_{power}')
    self.power = power

  def decode(self, array: _Array, /, dtype: _DTypeLike = np.float32) -> _Array:
    dtype = np.dtype(dtype)
    assert np.issubdtype(dtype, np.floating)
    if self.power != 2 and (decoded := _decode_using_table(self, array, dtype)) is not None:
      return decoded

    array = _to_float_01(array, dtype)
    return _arr_square(array) if self.power == 2 else typing.cast(_Array, array**self.power)

  def encode(self, array: _Array, /, dtype: _DTypeLike) -> _Array:
    array = _arr_clip(array, 0.0, 1.0)
    if self.power == 2:
      array = _arr_sqrt(array)
    else:
      array = typing.cast(_Array, array ** (1.0 / self.power))
    return _from_float(array, dtype)


class SrgbGamma(Gamma):
  """Gamma correction using sRGB; see https://en.wikipedia.org/wiki/SRGB."""

  def __init__(self) -> None:
    super().__init__(name='srgb')

  def decode(self, array: _Array, /, dtype: _DTypeLike = np.float32) -> _Array:
    dtype = np.dtype(dtype)
    assert np.issubdtype(dtype, np.floating)
    if (decoded := _decode_using_table(self, array, dtype)) is not None:
      return decoded

    x = _to_float_01(array, dtype)
    return _arr_where(typing.cast(_Array, x > 0.04045), ((x + 0.055) / 1.055) ** 2.4, x / 12.92)

  def encode(self, array: _Array, /, dtype: _DTypeLike) -> _Array:
    x = _arr_clip(array, 0.0, 1.0)
    # Unfortunately, exponentiation is slow, and np.digitize() is even slower.
    x = _arr_where(
        typing.cast(_Array, x > 0.0031308), x ** (1.0 / 2.4) * 1.055 - (0.055 - 1e-17), x * 12.92
    )
    return _from_float(x, dtype)


_DICT_GAMMAS = {
    'identity': IdentityGamma(),
    'power2': PowerGamma(2.0),
    'power22': PowerGamma(2.2),
    'srgb': SrgbGamma(),
}

GAMMAS = list(_DICT_GAMMAS)
r"""Shortcut names for some predefined gamma-correction schemes:

| name | `Gamma` | Decoding function<br/> (linear space from stored value) | Encoding function<br/> (stored value from linear space) |
|---|---|:---:|:---:|
| `'identity'` | `IdentityGamma()` | $l = e$ | $e = l$ |
| `'power2'` | `PowerGamma`(2.0) | $l = e^{2.0}$ | $e = l^{1/2.0}$ |
| `'power22'` | `PowerGamma`(2.2) | $l = e^{2.2}$ | $e = l^{1/2.2}$ |
| `'srgb'` | `SrgbGamma()` | $l = \left(\left(e + 0.055\right) / 1.055\right)^{2.4}$ | $e = l^{1/2.4} * 1.055 - 0.055$ |

See the source code for extensibility.
"""


def _get_gamma(gamma: str | Gamma, /) -> Gamma:
  """Return a `Gamma`, which can be specified as a name in `GAMMAS`."""
  return gamma if isinstance(gamma, Gamma) else _DICT_GAMMAS[gamma]


def _get_src_dst_gamma(
    gamma: str | Gamma | None,
    src_gamma: str | Gamma | None,
    dst_gamma: str | Gamma | None,
    src_dtype: _DType,
    dst_dtype: _DType,
) -> tuple[Gamma, Gamma]:
  if gamma is None and src_gamma is None and dst_gamma is None:
    src_uint = np.issubdtype(src_dtype, np.unsignedinteger)
    dst_uint = np.issubdtype(dst_dtype, np.unsignedinteger)
    if src_uint and dst_uint:
      # The default might ideally be 'srgb' but that conversion is costlier.
      gamma = 'power2'
    elif not src_uint and not dst_uint:
      gamma = 'identity'
    else:
      raise ValueError(f'Gamma must be specified because {src_dtype=} and {dst_dtype=}.')
  if gamma is not None:
    if src_gamma is not None:
      raise ValueError('Cannot specify both gamma and src_gamma.')
    if dst_gamma is not None:
      raise ValueError('Cannot specify both gamma and dst_gamma.')
    src_gamma = dst_gamma = gamma
  if src_gamma is None or dst_gamma is None:
    raise ValueError('If gamma is not set, both src_gamma and dst_gamma must be set.')
  src_gamma = _get_gamma(src_gamma)
  dst_gamma = _get_gamma(dst_gamma)
  return src_gamma, dst_gamma


def _create_resize_matrix(
    src_size: int,
    dst_size: int,
    src_gridtype: Gridtype,
    dst_gridtype: Gridtype,
    boundary: Boundary,
    filter: Filter,
    prefilter: Filter | None = None,
    scale: float = 1.0,
    translate: float = 0.0,
    dtype: _DTypeLike = np.float64,
    arraylib: str = 'numpy',
) -> tuple[Any, _AnyArray | None]:
  """Cached version of `_create_resize_matrix_uncached()`; do not modify the returned objects."""
  args = (
      src_size,
      dst_size,
      src_gridtype,
      dst_gridtype,
      boundary,
      filter,
      prefilter,
      scale,
      translate,
      np.dtype(dtype),
      arraylib,
  )
  try:
    hash(args)
  except TypeError:  # E.g., a user-defined Boundary or Filter holding an unhashable attribute.
    return _create_resize_matrix_uncached(*args)
  return _create_resize_matrix_cached(*args)


@functools.lru_cache(maxsize=64)
def _create_resize_matrix_cached(*args: Any) -> tuple[Any, _AnyArray | None]:
  return _create_resize_matrix_uncached(*args)


def _create_resize_matrix_uncached(
    src_size: int,
    dst_size: int,
    src_gridtype: Gridtype,
    dst_gridtype: Gridtype,
    boundary: Boundary,
    filter: Filter,
    prefilter: Filter | None = None,
    scale: float = 1.0,
    translate: float = 0.0,
    dtype: _DTypeLike = np.float64,
    arraylib: str = 'numpy',
) -> tuple[Any, _AnyArray | None]:
  """Compute affine weights for 1D resampling from `src_size` to `dst_size`.

  Compute a sparse matrix in which each row expresses a destination sample value as a combination
  of source sample values depending on the boundary rule.  If the combination is non-affine,
  the remainder (returned as `cval_weight`) is the contribution of the special constant value
  (cval) defined outside the domain.

  Args:
    src_size: The number of samples within the source 1D domain.
    dst_size: The number of samples within the destination 1D domain.
    src_gridtype: Placement of the samples in the source domain grid.
    dst_gridtype: Placement of the output samples in the destination domain grid.
    boundary: The reconstruction boundary rule.
    filter: The reconstruction kernel (used for upsampling/magnification).
    prefilter: The prefilter kernel (used for downsampling/minification).  If it is `None`,
      `filter` is used.
    scale: Scaling factor applied when mapping the source domain onto the destination domain.
    translate: Offset applied when mapping the scaled source domain onto the destination domain.
    dtype: Precision of computed resize matrix entries.
    arraylib: Representation of output.  Must be an element of `ARRAYLIBS`.

  Returns:
    sparse_matrix: Matrix whose rows express output sample values as affine combinations of the
      source sample values.
    cval_weight: Optional vector expressing the additional contribution of the constant value
      (`cval`) to the combination in each row of `sparse_matrix`.  It equals one minus the sum of
      the weights in each matrix row.
  """
  if src_size < src_gridtype.min_size():
    raise ValueError(f'Source size {src_size} is too small for resize.')
  if dst_size < dst_gridtype.min_size():
    raise ValueError(f'Destination size {dst_size} is too small for resize.')
  prefilter = filter if prefilter is None else prefilter
  dtype = np.dtype(dtype)
  assert np.issubdtype(dtype, np.floating)

  scaling = dst_gridtype.size_in_samples(dst_size) / src_gridtype.size_in_samples(src_size) * scale
  is_minification = scaling < 1.0
  filter = prefilter if is_minification else filter
  if filter.name == 'trapezoid':
    radius = 0.5 + 0.5 * min(scaling, 1.0 / scaling)
    filter = TrapezoidFilter(radius=radius)
  radius = filter.radius
  num_samples = int(np.ceil(radius * 2 / scaling) if is_minification else np.ceil(radius * 2))

  dst_index = np.arange(dst_size, dtype=dtype)
  # Destination sample locations in unit domain [0, 1].
  dst_position = dst_gridtype.point_from_index(dst_index, dst_size)

  src_position = (dst_position - translate) / scale
  src_position = boundary.preprocess_coordinates(src_position)

  # Sample positions mapped back to source unit domain [0, 1].
  src_float_index = src_gridtype.index_from_point(src_position, src_size)
  src_first_index = (
      np.floor(src_float_index + (0.5 if num_samples % 2 == 1 else 0.0)).astype(np.int32)
      - (num_samples - 1) // 2
  )

  sample_index = np.arange(num_samples, dtype=np.int32)
  src_index = src_first_index[:, None] + sample_index  # (dst_size, num_samples)

  def get_weight_matrix() -> _NDArray:
    if filter.name == 'impulse':
      return np.ones(src_index.shape, dtype)
    if is_minification:
      x = (src_float_index[:, None] - src_index.astype(dtype)) * scaling
      return filter(x) * scaling
    # Either same size or magnification.
    x = src_float_index[:, None] - src_index.astype(dtype)
    return filter(x)

  weight: _NDArray = get_weight_matrix().astype(dtype, copy=False)

  if filter.name != 'narrowbox' and (is_minification or not filter.partition_of_unity):
    weight = weight / weight.sum(axis=-1)[..., None]

  src_index, weight = boundary.fold(src_index, weight, src_position, src_size, src_gridtype)
  shape = dst_size, src_size

  def prepare_sparse_resize_matrix() -> tuple[_NDArray, _NDArray, _NDArray]:
    linearized = (src_index + np.indices(src_index.shape)[0] * src_size).ravel()
    values = weight.ravel()
    # Remove the zero weights.
    nonzero = values != 0.0
    linearized, values = linearized[nonzero], values[nonzero]
    # Sort and merge the duplicate indices.
    unique, unique_inverse = np.unique(linearized, return_inverse=True)
    data2 = np.ones(len(linearized), np.float32)
    row_ind2 = unique_inverse
    col_ind2 = np.arange(len(linearized))
    shape2 = len(unique), len(linearized)
    csr = scipy.sparse.csr_matrix((data2, (row_ind2, col_ind2)), shape=shape2)
    data = csr * values  # Merged values.
    row_ind, col_ind = unique // src_size, unique % src_size  # Merged indices.
    return data, row_ind, col_ind

  data, row_ind, col_ind = prepare_sparse_resize_matrix()
  resize_matrix = _make_sparse_matrix(data, row_ind, col_ind, shape, arraylib)

  uses_cval = boundary.uses_cval or filter.name == 'narrowbox'
  cval_weight = _make_array(1.0 - weight.sum(axis=-1), arraylib) if uses_cval else None

  return resize_matrix, cval_weight


def _apply_digital_filter_1d(
    array: _Array,
    gridtype: Gridtype,
    boundary: Boundary,
    cval: _ArrayLike,
    filter: Filter,
    /,
    *,
    axis: int = 0,
) -> _Array:
  """Apply inverse convolution to the specified dimension of the array.

  Find the array coefficients such that convolution with the (continuous) filter (given
  gridtype and boundary) interpolates the original array values.
  """
  assert filter.requires_digital_filter
  arraylib = _arr_arraylib(array)

  if arraylib == 'torch':
    import torch.autograd

    class InverseConvolution(torch.autograd.Function):  # type: ignore[misc] # pylint: disable=abstract-method
      """Differentiable wrapper for _apply_digital_filter_1d."""

      @staticmethod
      # pylint: disable-next=arguments-differ
      def forward(ctx: Any, *args: _TorchTensor, **kwargs: Any) -> _TorchTensor:
        del ctx
        assert not kwargs
        (x,) = args
        a = _apply_digital_filter_1d_numpy(
            x.detach().numpy(), gridtype, boundary, cval, filter, axis, False
        )
        return torch.as_tensor(a)

      @staticmethod
      def backward(ctx: Any, *grad_outputs: _TorchTensor) -> _TorchTensor:
        del ctx
        (grad_output,) = grad_outputs
        a = _apply_digital_filter_1d_numpy(
            grad_output.detach().numpy(), gridtype, boundary, cval, filter, axis, True
        )
        return torch.as_tensor(a)

    return InverseConvolution.apply(array)

  if arraylib == 'jax':
    import jax
    import jax.numpy as jnp
    # It seems rather difficult to implement this digital filter (inverse convolution) in Jax.
    # https://docs.jax.dev/en/latest/jax.scipy.html sadly omits scipy.signal.filtfilt().
    # To include a (non-traceable) numpy function in Jax requires jax.experimental.host_callback
    # and/or defining a new jax.core.Primitive (which allows differentiability).  See
    # https://github.com/jax-ml/jax/issues/1142#issuecomment-544286585
    # https://github.com/jax-ml/jax/blob/main/docs/notebooks/How_JAX_primitives_work.ipynb  :-(
    # https://github.com/jax-ml/jax/issues/5934

    @jax.custom_gradient  # type: ignore[untyped-decorator]
    def jax_inverse_convolution(x: _JaxArray) -> Any:
      # This function is not jax-traceable due to the conversion to numpy, so jit and grad fail.
      x_py = np.asarray(x)
      a = _apply_digital_filter_1d_numpy(x_py, gridtype, boundary, cval, filter, axis, False)
      y = jnp.asarray(a)

      def grad(grad_output: _JaxArray) -> _JaxArray:
        grad_output_py = np.asarray(grad_output)
        a = _apply_digital_filter_1d_numpy(
            grad_output_py, gridtype, boundary, cval, filter, axis, True
        )
        return jnp.asarray(a)

      return y, grad

    return typing.cast(Any, jax_inverse_convolution(array))

  assert arraylib == 'numpy'
  array_np: Any = array
  result: Any = _apply_digital_filter_1d_numpy(
      array_np, gridtype, boundary, cval, filter, axis, False
  )
  return result


def _apply_digital_filter_1d_numpy(
    array: _NDArray,
    gridtype: Gridtype,
    boundary: Boundary,
    cval: _ArrayLike,
    filter: Filter,
    axis: int,
    compute_backward: bool,
    /,
) -> _NDArray:
  """Version of `_apply_digital_filter_1d` specialized to numpy array."""
  assert np.issubdtype(array.dtype, np.inexact)
  cval = np.asarray(cval).astype(array.dtype, copy=False)

  # Use fast spline_filter1d() if we have a compatible gridtype, boundary, and filter.
  # (Its mode='wrap' does not match the 'wrap' boundary on a 'primal' grid.)
  mode = {
      ('reflect', 'dual'): 'reflect',
      ('reflect', 'primal'): 'mirror',
      ('wrap', 'dual'): 'grid-wrap',
  }.get((boundary.name, gridtype.name))
  filter_is_compatible = isinstance(filter, CardinalBsplineFilter)
  # For a 'primal' grid, the matrix is not symmetric, so compute_backward requires its transpose.
  is_symmetric = gridtype.name == 'dual'
  use_spline_filter1d = filter_is_compatible and mode and (is_symmetric or not compute_backward)
  if use_spline_filter1d:
    assert isinstance(filter, CardinalBsplineFilter)  # Help mypy.
    assert filter.degree >= 2
    # For a 'dual' grid, compute_backward=True is the same: the matrix is symmetric and cval is
    # unused.
    return scipy.ndimage.spline_filter1d(
        array, axis=axis, order=filter.degree, mode=mode, output=array.dtype
    )

  array_dim = np.moveaxis(array, axis, 0)
  size = array_dim.shape[0]
  system = _digital_filter_system(gridtype, boundary, filter, size, array.dtype, compute_backward)

  if system.cval_weight is not None:
    if array_dim.ndim == 2:  # Handle the case that we have array_flat.
      cval = np.tile(cval.reshape(-1), array_dim[0].size // cval.size)
    array_dim = array_dim - system.cval_weight.reshape(-1, *(1,) * array_dim[0].ndim) * cval

  array_flat = array_dim.reshape(array_dim.shape[0], -1)

  if system.banded is not None:
    l, u, ab = system.banded
    options = dict(check_finite=False, overwrite_ab=False, overwrite_b=False)  # `ab` is shared.
    if system.is_symmetric:
      array_flat = scipy.linalg.solveh_banded(ab, array_flat, **options)
    else:
      array_flat = scipy.linalg.solve_banded((l, u), ab, array_flat, **options)
  else:
    array_flat = system.lu.solve(array_flat)

  array_dim = np.asarray(array_flat).reshape(array_dim.shape)
  return np.moveaxis(array_dim, 0, axis)


@dataclasses.dataclass(frozen=True)
class _DigitalFilterSystem:
  """The linear system of a digital filter along one grid dimension, shared by all calls with the
  same gridtype, boundary, filter, size, dtype, and direction; its arrays must not be modified."""

  cval_weight: _NDArray | None
  """The weight of `cval` in each row, or None if the boundary does not reference `cval`."""

  banded: tuple[int, int, _NDArray] | None
  """The lower bandwidth, upper bandwidth, and band storage `ab` of a banded matrix (in the layout
  of `scipy.linalg.solve_banded`, or of `scipy.linalg.solveh_banded` if `is_symmetric`), else
  None."""

  is_symmetric: bool
  """Whether the banded matrix is symmetric, so that `solveh_banded` applies."""

  lu: Any
  """The `scipy.sparse.linalg.SuperLU` factorization of a non-banded matrix (e.g. for 'wrap'), else
  None."""


def _digital_filter_system(
    gridtype: Gridtype,
    boundary: Boundary,
    filter: Filter,
    size: int,
    dtype: _DTypeLike,
    compute_backward: bool,
    /,
) -> _DigitalFilterSystem:
  """Return the (cached) linear system that `_apply_digital_filter_1d_numpy()` solves."""
  args = (gridtype, boundary, filter, size, np.dtype(dtype), compute_backward)
  try:
    hash(args)
  except TypeError:  # E.g., a user-defined Boundary or Filter holding an unhashable attribute.
    return _digital_filter_system_uncached(*args)
  return _digital_filter_system_cached(*args)


@functools.lru_cache(maxsize=64)
def _digital_filter_system_cached(*args: Any) -> _DigitalFilterSystem:
  return _digital_filter_system_uncached(*args)


def _digital_filter_system_uncached(
    gridtype: Gridtype,
    boundary: Boundary,
    filter: Filter,
    size: int,
    dtype: _DType,
    compute_backward: bool,
    /,
) -> _DigitalFilterSystem:
  l = original_l = math.ceil(filter.radius) - 1
  x = np.arange(-l, l + 1, dtype=np.empty(0, dtype).real.dtype)
  values = filter(x)
  src_index = np.arange(size)[:, None] + np.arange(len(values)) - l
  weight: _NDArray = np.full((size, len(values)), values)
  src_position = np.broadcast_to(0.5, len(values))
  src_index, weight = boundary.fold(src_index, weight, src_position, size, gridtype)
  if gridtype.name == 'primal' and boundary.name == 'wrap':
    # Overwrite redundant last row to preserve unreferenced last sample and thereby make the
    # matrix non-singular.
    src_index[-1] = [size - 1] + [0] * (src_index.shape[1] - 1)
    weight[-1] = [1.0] + [0.0] * (weight.shape[1] - 1)
  bandwidth = abs(src_index - np.arange(size)[:, None]).max()
  is_banded = bandwidth <= l + 1  # Add one for quadratic boundary and l == 1.
  # Currently, matrix is always banded unless boundary.name == 'wrap'.

  data = weight.reshape(-1).astype(dtype, copy=False)
  row_ind = np.arange(size).repeat(src_index.shape[1])
  col_ind = src_index.reshape(-1)
  matrix = scipy.sparse.csr_matrix((data, (row_ind, col_ind)), shape=(size, size))
  if compute_backward:
    matrix = matrix.transpose()

  cval_weight = None
  if boundary.uses_cval and not compute_backward:
    cval_weight = 1.0 - np.asarray(matrix.sum(axis=-1))[:, 0]

  if is_banded:
    matrix = matrix.todia()
    assert np.all(np.diff(matrix.offsets) == 1)  # Consecutive, often [-l, l].
    l, u = -matrix.offsets[0], matrix.offsets[-1]
    assert l <= original_l + 1 and u <= original_l + 1, (l, u, original_l)
    is_symmetric = _is_symmetric(matrix)
    ab = matrix.data[l:][::-1] if is_symmetric else matrix.data[::-1]
    return _DigitalFilterSystem(cval_weight, (l, u, ab), is_symmetric, None)

  lu = scipy.sparse.linalg.splu(matrix.tocsc(), permc_spec='NATURAL')
  assert all(s <= size * len(values) for s in (lu.L.nnz, lu.U.nnz))  # Sparse.
  return _DigitalFilterSystem(cval_weight, None, False, lu)


def resize(
    array: _Array,
    /,
    shape: Iterable[int],
    *,
    gridtype: str | Gridtype | None = None,
    src_gridtype: str | Gridtype | Iterable[str | Gridtype] | None = None,
    dst_gridtype: str | Gridtype | Iterable[str | Gridtype] | None = None,
    boundary: str | Boundary | Iterable[str | Boundary] = 'auto',
    cval: _ArrayLike = 0.0,
    filter: str | Filter | Iterable[str | Filter] = _DEFAULT_FILTER,
    prefilter: str | Filter | Iterable[str | Filter] | None = None,
    gamma: str | Gamma | None = None,
    src_gamma: str | Gamma | None = None,
    dst_gamma: str | Gamma | None = None,
    scale: float | Iterable[float] = 1.0,
    translate: float | Iterable[float] = 0.0,
    precision: _DTypeLike | None = None,
    dtype: _DTypeLike | None = None,
    dim_order: Iterable[int] | None = None,
    num_threads: int | Literal['auto'] = 'auto',
) -> _Array:
  """Resample `array` (a grid of sample values) onto a grid with resolution `shape`.

  The source `array` is any object recognized by `ARRAYLIBS`.  It is interpreted as a grid
  with `len(shape)` domain coordinate dimensions, where each grid sample value has shape
  `array.shape[len(shape):]`.

  Some examples:

  - A grayscale image has `array.shape = height, width` and resizing it with `len(shape) == 2`
    produces a new image of scalar values.
  - An RGB image has `array.shape = height, width, 3` and resizing it with `len(shape) == 2`
    produces a new image of RGB values.
  - A 3D grid of 3x3 Jacobians has `array.shape = Z, Y, X, 3, 3` and resizing it with
    `len(shape) == 3` produces a new 3D grid of Jacobians.

  This function also allows scaling and translation from the source domain to the output domain
  through the parameters `scale` and `translate`.  For more general transforms, see `resample`.

  Args:
    array: Regular grid of source sample values, as an array object recognized by `ARRAYLIBS`.
      The array must have numeric type.  Its first `len(shape)` dimensions are the domain
      coordinate dimensions.  Each grid dimension must be at least 1 for a `'dual'` grid or
      at least 2 for a `'primal'` grid.
    shape: The number of grid samples in each coordinate dimension of the output array.  The source
      `array` must have at least as many dimensions as `len(shape)`.
    gridtype: Placement of samples on all dimensions of both the source and output domain grids,
      specified as either a name in `GRIDTYPES` or a `Gridtype` instance.  It defaults to `'dual'`
      if `gridtype`, `src_gridtype`, and `dst_gridtype` are all kept `None`.
    src_gridtype: Placement of the samples in the source domain grid for each dimension.
      Parameters `gridtype` and `src_gridtype` cannot both be set.
    dst_gridtype: Placement of the samples in the output domain grid for each dimension.
      Parameters `gridtype` and `dst_gridtype` cannot both be set.
    boundary: The reconstruction boundary rule for each dimension in `shape`, specified as either
      a name in `BOUNDARIES` or a `Boundary` instance.  The special value `'auto'` uses `'reflect'`
      for upsampling and `'clamp'` for downsampling.
    cval: Constant value used beyond the samples by some boundary rules.  It must be broadcastable
      onto `array.shape[len(shape):]`.  It is subject to `src_gamma`.
    filter: The reconstruction kernel for each dimension in `shape`, specified as either a filter
      name in `FILTERS` or a `Filter` instance.  It is used during upsampling (i.e., magnification).
    prefilter: The prefilter kernel for each dimension in `shape`, specified as either a filter
      name in `FILTERS` or a `Filter` instance.  It is used during downsampling
      (i.e., minification).  If `None`, it inherits the value of `filter`.  The default
      `'lanczos3'` is good for natural images.  For vector graphics images, `'trapezoid'` is better
      because it avoids ringing artifacts.
    gamma: Component transfer functions (e.g., gamma correction) applied when reading samples from
      `array` and when creating output grid samples.  It is specified as either a name in `GAMMAS`
      or a `Gamma` instance.  If both `array.dtype` and `dtype` are `uint`, the default is
      `'power2'`.  If both are non-`uint`, the default is `'identity'`.  Otherwise, `gamma` or
      `src_gamma`/`dst_gamma` must be set.  Gamma correction assumes that float values are in the
      range [0.0, 1.0].
    src_gamma: Component transfer function used to "decode" `array` samples.
      Parameters `gamma` and `src_gamma` cannot both be set.
    dst_gamma: Component transfer function used to "encode" the output samples.
      Parameters `gamma` and `dst_gamma` cannot both be set.
    scale: Scaling factor applied to each dimension of the source domain when it is mapped onto
      the destination domain.
    translate: Offset applied to each dimension of the scaled source domain when it is mapped onto
      the destination domain.
    precision: Inexact precision of intermediate computations.  If `None`, it is determined based
      on `array.dtype` and `dtype`.
    dtype: Desired data type of the output array.  If `None`, it is taken to be `array.dtype`.
      If it is a uint type, the intermediate float values are rescaled from the [0.0, 1.0] range
      to the uint range.
    dim_order: Override the automatically selected order in which the grid dimensions are resized.
      Must contain a permutation of `range(len(shape))`.
    num_threads: Used to determine multithread parallelism if `array` is from `numpy`.  If set to
      `'auto'`, it is selected automatically.  Otherwise, it must be a positive integer.

  Returns:
    An array of the same class as the source `array`, with shape `shape + array.shape[len(shape):]`
      and data type `dtype`.

  **Example of image upsampling:**

  >>> array = np.random.default_rng(1).random((4, 6, 3))  # 4x6 RGB image.
  >>> upsampled = resize(array, (128, 192))  # To 128x192 resolution.

  <center>
  <img src="https://github.com/hhoppe/resampler/raw/main/media/example_array_upsampled.png"/>
  </center>

  **Example of image downsampling:**

  >>> yx = (np.moveaxis(np.indices((96, 192)), 0, -1) + (0.5, 0.5)) / 96
  >>> radius = np.linalg.norm(yx - (0.75, 0.5), axis=-1)
  >>> array = np.cos((radius + 0.1) ** 0.5 * 70.0) * 0.5 + 0.5
  >>> downsampled = resize(array, (24, 48))

  <center>
  <img src="https://github.com/hhoppe/resampler/raw/main/media/example_array_downsampled2.png"/>
  </center>

  **Unit test:**

  >>> result = resize(np.array([1.0, 4.0, 5.0]), shape=(4,))
  >>> assert np.allclose(result, [0.74240461, 2.88088827, 4.68647155, 5.02641199])
  """
  arraylib = _arr_arraylib(array)
  array_dtype = _arr_dtype(array)
  if not np.issubdtype(array_dtype, np.number):
    raise ValueError(f'Type {array_dtype} is not numeric.')
  shape2 = tuple(shape)
  array_ndim = len(_arr_shape(array))
  if not 0 < len(shape2) <= array_ndim:
    raise ValueError(f'Shape {_arr_shape(array)} cannot be resized to {shape2}.')
  src_shape = _arr_shape(array)[: len(shape2)]
  src_gridtype2, dst_gridtype2 = _get_gridtypes(
      gridtype, src_gridtype, dst_gridtype, len(shape2), len(shape2)
  )
  boundary2 = np.broadcast_to(np.array(boundary), len(shape2))
  cval = np.broadcast_to(cval, _arr_shape(array)[len(shape2) :])
  prefilter = filter if prefilter is None else prefilter
  filter2 = [_get_filter(f) for f in np.broadcast_to(np.array(filter), len(shape2))]
  prefilter2 = [_get_filter(f) for f in np.broadcast_to(np.array(prefilter), len(shape2))]
  dtype = array_dtype if dtype is None else np.dtype(dtype)
  src_gamma2, dst_gamma2 = _get_src_dst_gamma(gamma, src_gamma, dst_gamma, array_dtype, dtype)
  scale2 = np.broadcast_to(np.array(scale), len(shape2))
  translate2 = np.broadcast_to(np.array(translate), len(shape2))
  del shape, src_gridtype, dst_gridtype, boundary, filter, prefilter
  del src_gamma, dst_gamma, scale, translate
  precision = _get_precision(precision, [array_dtype, dtype], [])
  weight_precision = _real_precision(precision)

  is_noop = (
      all(src == dst for src, dst in zip(src_shape, shape2, strict=True))
      and all(gt1 == gt2 for gt1, gt2 in zip(src_gridtype2, dst_gridtype2, strict=True))
      and all(f.interpolating for f in filter2)
      and np.all(scale2 == 1.0)
      and np.all(translate2 == 0.0)
      and src_gamma2 == dst_gamma2
      and dtype == array_dtype
  )
  if is_noop:
    return array

  if dim_order is None:
    dim_order = _arr_best_dims_order_for_resize(array, shape2)
  else:
    dim_order = tuple(dim_order)
    if sorted(dim_order) != list(range(len(shape2))):
      raise ValueError(f'{dim_order} is not a permutation of {list(range(len(shape2)))}.')

  array = src_gamma2.decode(array, precision)
  cval = _arr_numpy(src_gamma2.decode(cval, precision))

  can_use_fast_box_downsampling = (
      _USING_NUMBA
      and arraylib == 'numpy'
      and len(shape2) == 2
      and array_ndim in (2, 3)
      and all(src > dst for src, dst in zip(src_shape, shape2, strict=True))
      and all(src % dst == 0 for src, dst in zip(src_shape, shape2, strict=True))
      and all(gridtype.name == 'dual' for gridtype in src_gridtype2)
      and all(gridtype.name == 'dual' for gridtype in dst_gridtype2)
      and all(f.name in ('box', 'trapezoid') for f in prefilter2)
      and np.all(scale2 == 1.0)
      and np.all(translate2 == 0.0)
  )
  if can_use_fast_box_downsampling:
    # Casting to _NDArray is needed by pyrefly but is redundant for mypy, so cast to Any.
    array2 = _downsample_in_2d_using_box_filter(typing.cast(Any, array), shape2)
    return typing.cast(_Array, dst_gamma2.encode(array2, dtype))

  # Multidimensional resize can be expressed using einsum() with multiple per-dim resize matrices,
  # e.g., as in jax.image.resize().  A benefit is to seek the optimal order of multiplications.
  # However, efficiency often requires sparse resize matrices, which are unsupported in einsum().
  # https://github.com/tensor-compiler/taco: C++ library that computes tensor algebra expressions
  # on sparse and dense tensors; however it does not interoperate with torch or jax.

  for dim in dim_order:
    skip_resize_on_this_dim = (
        shape2[dim] == _arr_shape(array)[dim]
        and scale2[dim] == 1.0
        and translate2[dim] == 0.0
        and filter2[dim].interpolating
    )
    if skip_resize_on_this_dim:
      continue

    src_in_samples = src_gridtype2[dim].size_in_samples(_arr_shape(array)[dim])
    dst_in_samples = dst_gridtype2[dim].size_in_samples(shape2[dim])
    is_minification = dst_in_samples / src_in_samples * scale2[dim] < 1.0
    boundary_dim = boundary2[dim]
    if boundary_dim == 'auto':
      boundary_dim = 'clamp' if is_minification else 'reflect'
    boundary_dim = _get_boundary(boundary_dim)
    resize_matrix, cval_weight = _create_resize_matrix(
        _arr_shape(array)[dim],
        shape2[dim],
        src_gridtype=src_gridtype2[dim],
        dst_gridtype=dst_gridtype2[dim],
        boundary=boundary_dim,
        filter=filter2[dim],
        prefilter=prefilter2[dim],
        scale=scale2[dim],
        translate=translate2[dim],
        dtype=weight_precision,
        arraylib=arraylib,
    )

    array_dim: _Array = _arr_moveaxis(array, dim, 0)
    array_flat: Any = _arr_reshape(array_dim, (_arr_shape(array_dim)[0], -1))
    array_flat = _arr_possibly_make_contiguous(array_flat)
    if not is_minification and filter2[dim].requires_digital_filter:
      array_flat = _apply_digital_filter_1d(
          array_flat, src_gridtype2[dim], boundary_dim, cval, filter2[dim]
      )

    array_flat = _arr_matmul_sparse_dense(resize_matrix, array_flat, num_threads=num_threads)
    if cval_weight is not None:
      cval_flat = np.broadcast_to(cval, _arr_shape(array_dim)[1:]).reshape(-1)
      cval_weight2: Any = cval_weight
      if np.issubdtype(array_dtype, np.complexfloating):
        cval_weight2 = _arr_astype(cval_weight2, array_dtype)  # (Only necessary for 'tensorflow'.)
      array_flat += cval_weight2[:, None] * cval_flat

    if is_minification and prefilter2[dim].requires_digital_filter:
      array_flat = _apply_digital_filter_1d(
          array_flat, dst_gridtype2[dim], boundary_dim, cval, prefilter2[dim]
      )
    array_dim = typing.cast(
        _Array, _arr_reshape(array_flat, (_arr_shape(array_flat)[0], *_arr_shape(array_dim)[1:]))
    )
    array = _arr_moveaxis(array_dim, 0, dim)

  array = dst_gamma2.encode(array, dtype)
  return array


_original_resize = resize


def resize_in_arraylib(array: _NDArray, /, *args: Any, arraylib: str, **kwargs: Any) -> _NDArray:
  """Evaluate the `resize()` operation using the specified array library from `ARRAYLIBS`."""
  _check_eq(_arr_arraylib(array), 'numpy')
  return _arr_numpy(_original_resize(_make_array(array, arraylib), *args, **kwargs))


def resize_in_numpy(array: _NDArray, /, *args: Any, **kwargs: Any) -> _NDArray:
  """Evaluate the `resize()` operation using the `numpy` library."""
  return resize_in_arraylib(array, *args, arraylib='numpy', **kwargs)


def resize_in_torch(array: _NDArray, /, *args: Any, **kwargs: Any) -> _NDArray:
  """Evaluate the `resize()` operation using the `torch` library."""
  return resize_in_arraylib(array, *args, arraylib='torch', **kwargs)


def resize_in_jax(array: _NDArray, /, *args: Any, **kwargs: Any) -> _NDArray:
  """Evaluate the `resize()` operation using the `jax` library."""
  return resize_in_arraylib(array, *args, arraylib='jax', **kwargs)


def _resize_possibly_in_arraylib(
    array: _AnyArray, /, *args: Any, arraylib: str, **kwargs: Any
) -> _AnyArray:
  """If `array` is from numpy, evaluate `resize()` using the array library from `ARRAYLIBS`."""
  if _arr_arraylib(array) == 'numpy':
    return _arr_numpy(
        _original_resize(_make_array(typing.cast(_NDArray, array), arraylib), *args, **kwargs)
    )
  return _original_resize(typing.cast(Any, array), *args, **kwargs)


@functools.cache
def _create_jaxjit_resize() -> Callable[..., Any]:
  """Lazily invoke `jax.jit` on `resize`."""
  import jax

  jitted: Any = jax.jit(
      _original_resize,
      static_argnums=(1,),
      static_argnames=list(_original_resize.__kwdefaults__ or []),
  )
  return jitted


def jaxjit_resize(array: _Array, /, *args: Any, **kwargs: Any) -> _Array:
  """Compute `resize` but with resize function jitted using Jax."""
  return _create_jaxjit_resize()(array, *args, **kwargs)  # pylint: disable=not-callable


def uniform_resize(
    array: _Array,
    /,
    shape: Iterable[int],
    *,
    object_fit: Literal['contain', 'cover'] = 'contain',
    gridtype: str | Gridtype | None = None,
    src_gridtype: str | Gridtype | Iterable[str | Gridtype] | None = None,
    dst_gridtype: str | Gridtype | Iterable[str | Gridtype] | None = None,
    boundary: str | Boundary | Iterable[str | Boundary] = 'natural',  # Instead of 'auto' default.
    scale: float | Iterable[float] = 1.0,
    translate: float | Iterable[float] = 0.0,
    **kwargs: Any,
) -> _Array:
  """Resample `array` onto a grid with resolution `shape` but with uniform scaling.

  Calls function `resize` with `scale` and `translate` set such that the aspect ratio of `array`
  is preserved.  The effect is similar to CSS `object-fit: contain` (or `object-fit: cover` if
  `object_fit='cover'`).
  The parameter `boundary` (whose default is changed to `'natural'`) determines the values assigned
  outside the source domain.

  Args:
    array: Regular grid of source sample values.
    shape: The number of grid samples in each coordinate dimension of the output array.  The source
      `array` must have at least as many dimensions as `len(shape)`.
    object_fit: Like CSS `object-fit`.  If `'contain'`, `array` is resized uniformly to fit within
      `shape`.  If `'cover'`, `array` is resized to fully cover `shape`.
    gridtype: Placement of samples on all dimensions of both the source and output domain grids.
    src_gridtype: Placement of the samples in the source domain grid for each dimension.
    dst_gridtype: Placement of the samples in the output domain grid for each dimension.
    boundary: The reconstruction boundary rule for each dimension in `shape`, specified as either
      a name in `BOUNDARIES` or a `Boundary` instance.  The default is `'natural'`, which assigns
      `cval` to output points that map outside the source unit domain.
    scale: Parameter may not be specified.
    translate: Parameter may not be specified.
    **kwargs: Additional parameters for `resize` function (including `cval`).

  Returns:
    An array with shape `shape + array.shape[len(shape):]`.

  >>> uniform_resize(np.ones((2, 2)), (2, 4), filter='trapezoid')
  array([[0., 1., 1., 0.],
         [0., 1., 1., 0.]])

  >>> uniform_resize(np.ones((4, 8)), (2, 7), filter='trapezoid')
  array([[0. , 0.5, 1. , 1. , 1. , 0.5, 0. ],
         [0. , 0.5, 1. , 1. , 1. , 0.5, 0. ]])

  >>> a = np.arange(6.0).reshape(2, 3)
  >>> uniform_resize(a, (2, 2), filter='trapezoid', object_fit='cover')
  array([[0.5, 1.5],
         [3.5, 4.5]])
  """
  if scale != 1.0 or translate != 0.0:
    raise ValueError('`uniform_resize()` does not accept `scale` or `translate` parameters.')
  shape = tuple(shape)
  array_ndim = len(_arr_shape(array))
  if not 0 < len(shape) <= array_ndim:
    raise ValueError(f'Shape {_arr_shape(array)} cannot be resized to {shape}.')
  src_gridtype2, dst_gridtype2 = _get_gridtypes(
      gridtype, src_gridtype, dst_gridtype, len(shape), len(shape)
  )
  raw_scales = [
      dst_gridtype2[dim].size_in_samples(shape[dim])
      / src_gridtype2[dim].size_in_samples(_arr_shape(array)[dim])
      for dim in range(len(shape))
  ]
  scale0 = {'contain': min(raw_scales), 'cover': max(raw_scales)}[object_fit]
  scale2 = scale0 / np.array(raw_scales)
  translate = (1.0 - scale2) / 2
  return resize(
      array,
      shape,
      src_gridtype=src_gridtype2,
      dst_gridtype=dst_gridtype2,
      boundary=boundary,
      scale=scale2,
      translate=translate,
      **kwargs,
  )


_MAX_BLOCK_SIZE_RECURSING = -999  # Special value to indicate re-invocation on partitioned blocks.


def compute_coefficients(
    array: _Array,
    /,
    grid_ndim: int,
    *,
    gridtype: str | Gridtype | Iterable[str | Gridtype] = 'dual',
    boundary: str | Boundary | Iterable[str | Boundary] = 'auto',
    cval: _ArrayLike = 0.0,
    filter: str | Filter | Iterable[str | Filter] = _DEFAULT_FILTER,
    gamma: str | Gamma | None = None,
    src_gamma: str | Gamma | None = None,
    precision: _DTypeLike | None = None,
) -> _Array:
  """Return the reconstruction coefficients of `array`, for repeated calls to `resample`.

  Before each evaluation, `resample` decodes the samples of `array` through the source gamma and,
  for a kernel that requires it (e.g., `'cardinal3'` or `'omoms5'`), transforms them by a digital
  filter.  This function performs just those steps, so that `resample(coefficients, coords,
  from_coefficients=True, ...)` can skip them when the same `array` is resampled many times (as
  in a warp sequence), given the same `gridtype`, `boundary`, `cval`, `filter`, and gamma settings.

  Args:
    array: Grid of samples whose first `grid_ndim` dimensions define the grid.
    grid_ndim: Number of grid dimensions (`coords.shape[-1]` in the later calls to `resample`).
    gridtype: Placement of samples on the grid, as in `resample`.
    boundary: Boundary rule for each grid dimension, as in `resample`.
    cval: Constant value used beyond the input domain, as in `resample`.
    filter: Reconstruction kernel for each grid dimension, as in `resample`.
    gamma: Component transfer function applied to both the source and destination samples, as in
      `resample`.
    src_gamma: Component transfer function used to "decode" `array` samples, as in `resample`.
    precision: Inexact precision of the coefficients.  If `None`, it is determined based on
      the `array` dtype as in `resample`.

  Returns:
    An array of floating-point coefficients with the shape of `array` and the same array library
    type as the source array.
  """
  array_ndim = len(_arr_shape(array))
  if not 0 < grid_ndim <= array_ndim:
    raise ValueError(f'{grid_ndim=} must lie in [1, array.ndim={array_ndim}].')
  gridtype2 = [_get_gridtype(g) for g in np.broadcast_to(np.array(gridtype), grid_ndim)]
  boundary2 = np.broadcast_to(np.array(boundary), grid_ndim).tolist()
  boundary2 = [_get_boundary('reflect' if b == 'auto' else b) for b in boundary2]
  filter2 = [_get_filter(f) for f in np.broadcast_to(np.array(filter), grid_ndim)]
  src_dtype = _arr_dtype(array)
  src_gamma2, _ = _get_src_dst_gamma(gamma, src_gamma, src_gamma, src_dtype, src_dtype)
  precision = _get_precision(precision, [src_dtype], [])
  cval = np.broadcast_to(cval, _arr_shape(array)[grid_ndim:])
  array = src_gamma2.decode(array, precision)
  for dim in range(grid_ndim):
    if filter2[dim].requires_digital_filter:
      array = _apply_digital_filter_1d(
          array, gridtype2[dim], boundary2[dim], cval, filter2[dim], axis=dim
      )
  return array


def resample(
    array: _Array,
    /,
    coords: _ArrayLike,
    *,
    gridtype: str | Gridtype | Iterable[str | Gridtype] = 'dual',
    boundary: str | Boundary | Iterable[str | Boundary] = 'auto',
    cval: _ArrayLike = 0.0,
    filter: str | Filter | Iterable[str | Filter] = _DEFAULT_FILTER,
    prefilter: str | Filter | Iterable[str | Filter] | None = None,
    gamma: str | Gamma | None = None,
    src_gamma: str | Gamma | None = None,
    dst_gamma: str | Gamma | None = None,
    jacobian: _ArrayLike | None = None,
    precision: _DTypeLike | None = None,
    dtype: _DTypeLike | None = None,
    from_coefficients: bool = False,
    max_block_size: int = 40_000,
    debug: bool = False,
) -> _Array:
  """Interpolate `array` (a grid of samples) at specified unit-domain coordinates `coords`.

  The last dimension of `coords` contains unit-domain coordinates at which to interpolate the
  domain grid samples in `array`.

  The number of coordinates (`coords.shape[-1]`) determines how to interpret `array`: its first
  `coords.shape[-1]` dimensions define the grid, and the remaining dimensions describe each grid
  sample (e.g., scalar, vector, tensor).

  Concretely, the grid has shape `array.shape[:coords.shape[-1]]` and each grid sample has shape
  `array.shape[coords.shape[-1]:]`.

  Examples include:

  - Resample a grayscale image with `array.shape = height, width` onto a new grayscale image with
    `new.shape = height2, width2` by using `coords.shape = height2, width2, 2`.

  - Resample an RGB image with `array.shape = height, width, 3` onto a new RGB image with
    `new.shape = height2, width2, 3` by using `coords.shape = height2, width2, 2`.

  - Sample an RGB image at `num` 2D points along a line segment by using `coords.shape = num, 2`.

  - Sample an RGB image at a single 2D point by using `coords.shape = (2,)`.

  - Sample a 3D grid of 3x3 Jacobians with `array.shape = nz, ny, nx, 3, 3` along a 2D plane by
    using `coords.shape = height, width, 3`.

  - Map a grayscale image through a color map by using `array.shape = 256, 3` and
    `coords.shape = height, width, 1`.

  Args:
    array: Regular grid of source sample values, as an array object recognized by `ARRAYLIBS`.
      The array must have numeric type.  The coordinate dimensions appear first, and
      each grid sample may have an arbitrary shape.  Each grid dimension must be at least 1 for
      a `'dual'` grid or at least 2 for a `'primal'` grid.
    coords: Grid of points at which to resample `array`.  The point coordinates are in the last
      dimension of `coords`.  The domain associated with the source grid is a unit hypercube,
      i.e. with a range [0, 1] on each coordinate dimension.  The output grid has shape
      `coords.shape[:-1]` and each of its grid samples has shape `array.shape[coords.shape[-1]:]`.
    gridtype: Placement of the samples in the source domain grid for each dimension, specified as
      either a name in `GRIDTYPES` or a `Gridtype` instance.  It defaults to `'dual'`.
    boundary: The reconstruction boundary rule for each dimension in `coords.shape[-1]`, specified
      as either a name in `BOUNDARIES` or a `Boundary` instance.  The special value `'auto'` uses
      `'reflect'` for upsampling and `'clamp'` for downsampling.  (Currently, `resample` does
      not detect downsampling, so `'auto'` always uses `'reflect'`.)
    cval: Constant value used beyond the samples by some boundary rules.  It must be broadcastable
      onto the shape `array.shape[coords.shape[-1]:]`.  It is subject to `src_gamma`.
    filter: The reconstruction kernel for each dimension in `coords.shape[-1]`, specified as either
      a filter name in `FILTERS` or a `Filter` instance.
    prefilter: The prefilter kernel for each dimension in `coords.shape[:-1]`, specified as either
      a filter name in `FILTERS` or a `Filter` instance.  It is used during downsampling
      (i.e., minification).  If `None`, it inherits the value of `filter`.  (It is currently
      unused, because `resample` does not yet prefilter.)
    gamma: Component transfer functions (e.g., gamma correction) applied when reading samples
      from `array` and when creating output grid samples.  It is specified as either a name in
      `GAMMAS` or a `Gamma` instance.  If both `array.dtype` and `dtype` are `uint`, the default
      is `'power2'`.  If both are non-`uint`, the default is `'identity'`.  Otherwise, `gamma` or
      `src_gamma`/`dst_gamma` must be set.  Gamma correction assumes that float values are in the
      range [0.0, 1.0].
    src_gamma: Component transfer function used to "decode" `array` samples.
      Parameters `gamma` and `src_gamma` cannot both be set.
    dst_gamma: Component transfer function used to "encode" the output samples.
      Parameters `gamma` and `dst_gamma` cannot both be set.
    jacobian: Optional array, which must be broadcastable onto the shape
      `coords.shape[:-1] + (coords.shape[-1], coords.shape[-1])`, storing for each point in the
      output grid the Jacobian matrix of the map from the unit output domain to the unit source
      domain.  If omitted, it is estimated by computing finite differences on `coords`.  (It is
      currently unused, as it serves only for prefiltering.)
    precision: Inexact precision of intermediate computations.  If `None`, it is determined based
      on `array.dtype`, `coords.dtype`, and `dtype`.
    dtype: Desired data type of the output array.  If `None`, it is taken to be `array.dtype`.
      If it is a uint type, the intermediate float values are rescaled from the [0.0, 1.0] range
      to the uint range.
    from_coefficients: If True, `array` already holds the reconstruction coefficients returned by
      `compute_coefficients` (its samples decoded by `src_gamma` and transformed by the digital
      filter of `filter`), so those two steps are skipped; `src_gamma` still decodes `cval`.
    max_block_size: If nonzero, maximum number of grid points in `coords` before the resampling
      evaluation gets partitioned into smaller blocks for reduced memory usage and better caching.
    debug: Show internal information.

  Returns:
    A new sample grid of shape `coords.shape[:-1]`, represented as an array of shape
    `coords.shape[:-1] + array.shape[coords.shape[-1]:]`, of the same array library type as
    the source array.

  **Example of resample operation:**

  <center>
  <img src="https://github.com/hhoppe/resampler/raw/main/media/example_warp_coords.png"/>
  </center>

  For reference, the identity resampling for a scalar-valued grid with the default grid-type
  `'dual'` is:

  >>> array = np.random.default_rng(1).random((5, 7, 3))
  >>> coords = (np.moveaxis(np.indices(array.shape), 0, -1) + 0.5) / array.shape
  >>> new_array = resample(array, coords)
  >>> assert np.allclose(new_array, array)

  It is more efficient to use the function `resize` for the special case where the `coords` are
  obtained as simple scaling and translation of a new regular grid over the source domain:

  >>> scale, translate, new_shape = (1.1, 1.2), (0.1, -0.2), (6, 8)
  >>> coords = (np.moveaxis(np.indices(new_shape), 0, -1) + 0.5) / new_shape
  >>> coords = (coords - translate) / scale
  >>> resampled = resample(array, coords)
  >>> resized = resize(array, new_shape, scale=scale, translate=translate)
  >>> assert np.allclose(resampled, resized)
  """
  arraylib = _arr_arraylib(array)
  if len(_arr_shape(array)) == 0:
    array = _arr_reshape(array, (1,))
  coords = np.atleast_1d(coords)
  if not np.issubdtype(_arr_dtype(array), np.number):
    raise ValueError(f'Type {_arr_dtype(array)} is not numeric.')
  if not np.issubdtype(coords.dtype, np.floating):
    raise ValueError(f'Type {coords.dtype} is not floating.')
  array_ndim = len(_arr_shape(array))
  if coords.ndim == 1 and coords.shape[0] > 1 and array_ndim == 1:
    coords = coords[:, None]
  grid_ndim = coords.shape[-1]
  grid_shape = _arr_shape(array)[:grid_ndim]
  sample_shape = _arr_shape(array)[grid_ndim:]
  resampled_ndim = coords.ndim - 1
  resampled_shape = coords.shape[:-1]
  if grid_ndim > array_ndim:
    raise ValueError(
        f'There are more coordinate dimensions ({grid_ndim}) in {coords=}'
        f' than in array.shape={_arr_shape(array)}.'
    )
  gridtype2 = [_get_gridtype(g) for g in np.broadcast_to(np.array(gridtype), grid_ndim)]
  boundary2 = np.broadcast_to(np.array(boundary), grid_ndim).tolist()
  cval = np.broadcast_to(cval, sample_shape)
  prefilter = filter if prefilter is None else prefilter
  filter2 = [_get_filter(f) for f in np.broadcast_to(np.array(filter), grid_ndim)]
  prefilter2 = [_get_filter(f) for f in np.broadcast_to(np.array(prefilter), grid_ndim)]
  dtype = _arr_dtype(array) if dtype is None else np.dtype(dtype)
  src_gamma2, dst_gamma2 = _get_src_dst_gamma(gamma, src_gamma, dst_gamma, _arr_dtype(array), dtype)
  del gridtype, boundary, filter, prefilter, src_gamma, dst_gamma
  if jacobian is not None:
    jacobian = np.broadcast_to(jacobian, resampled_shape + (coords.shape[-1],) * 2)
  precision = _get_precision(precision, [_arr_dtype(array), dtype], [coords.dtype])
  weight_precision = _real_precision(precision)
  coords = coords.astype(weight_precision, copy=False)
  is_minification = False  # Current limitation; no prefiltering!
  assert max_block_size >= 0 or max_block_size == _MAX_BLOCK_SIZE_RECURSING
  for dim in range(grid_ndim):
    if boundary2[dim] == 'auto':
      boundary2[dim] = 'clamp' if is_minification else 'reflect'
    boundary2[dim] = _get_boundary(boundary2[dim])

  if max_block_size != _MAX_BLOCK_SIZE_RECURSING:
    if from_coefficients:
      if not np.issubdtype(_arr_dtype(array), np.inexact):
        raise ValueError(f'Coefficients must be inexact, unlike {_arr_dtype(array)=}.')
    else:
      array = src_gamma2.decode(array, precision)
      for dim in range(grid_ndim):
        assert not is_minification
        if filter2[dim].requires_digital_filter:
          array = _apply_digital_filter_1d(
              array, gridtype2[dim], boundary2[dim], cval, filter2[dim], axis=dim
          )
    cval = _arr_numpy(src_gamma2.decode(cval, precision))

  if math.prod(resampled_shape) > max_block_size > 0:
    block_shape = _block_shape_with_min_size(resampled_shape, max_block_size)
    if debug:
      print(f'(resample: splitting coords into blocks {block_shape}).')
    coord_blocks = _split_array_into_blocks(coords, block_shape)

    def process_block(coord_block: _NDArray) -> _Array:
      return resample(
          typing.cast(Any, array),
          coord_block,
          gridtype=gridtype2,
          boundary=boundary2,
          cval=cval,
          filter=filter2,
          prefilter=prefilter2,
          src_gamma='identity',
          dst_gamma=dst_gamma2,
          jacobian=None,  # (It would have to be split into blocks, but it is currently unused.)
          precision=precision,
          dtype=dtype,
          max_block_size=_MAX_BLOCK_SIZE_RECURSING,
      )

    result_blocks = _map_function_over_blocks(coord_blocks, process_block)
    array = _merge_array_from_blocks(result_blocks)
    return array

  # A concrete example of upsampling:
  #   array = np.ones((5, 7, 3))  # source RGB image has height=5 width=7
  #   coords = np.random.default_rng(1).random((8, 9, 2))  # output RGB image has height=8 width=9
  #   resample(array, coords, filter=('cubic', 'lanczos3'))
  #   grid_shape = 5, 7  grid_ndim = 2
  #   resampled_shape = 8, 9  resampled_ndim = 2
  #   sample_shape = (3,)
  #   src_float_index.shape = 8, 9
  #   src_first_index.shape = 8, 9
  #   sample_index.shape = (4,) for dim == 0, then (6,) for dim == 1
  #   weight = [shape(8, 9, 4), shape(8, 9, 6)]
  #   src_index = [shape(8, 9, 4), shape(8, 9, 6)]

  # Both:[shape(8, 9, 4), shape(8, 9, 6)]
  weight: list[_NDArray] = [np.array([]) for _ in range(grid_ndim)]
  src_index: list[_NDArray] = [np.array([]) for _ in range(grid_ndim)]
  uses_cval = False

  for dim in range(grid_ndim):
    src_size = grid_shape[dim]  # scalar
    coords_dim = coords[..., dim]  # (8, 9)
    radius = filter2[dim].radius  # scalar
    num_samples = int(np.ceil(radius * 2))  # scalar

    boundary_dim = boundary2[dim]
    coords_dim = boundary_dim.preprocess_coordinates(coords_dim)

    # Sample positions mapped back to source unit domain [0, 1].
    src_float_index = gridtype2[dim].index_from_point(coords_dim, src_size)  # (8, 9)
    src_first_index = (
        np.floor(src_float_index + (0.5 if num_samples % 2 == 1 else 0.0)).astype(np.int32)
        - (num_samples - 1) // 2
    )  # (8, 9)

    sample_index = np.arange(num_samples, dtype=np.int32)  # (4,) then (6,)
    src_index[dim] = src_first_index[..., None] + sample_index  # (8, 9, 4) then (8, 9, 6)
    if filter2[dim].name == 'trapezoid':
      # (It might require changing the filter radius at every sample.)
      raise ValueError('resample() cannot use adaptive `trapezoid` filter.')
    if filter2[dim].name == 'impulse':
      weight[dim] = np.ones_like(src_index[dim], weight_precision)
    else:
      x = src_float_index[..., None] - src_index[dim].astype(weight_precision)
      weight[dim] = filter2[dim](x).astype(weight_precision, copy=False)
      if filter2[dim].name != 'narrowbox' and (
          is_minification or not filter2[dim].partition_of_unity
      ):
        weight[dim] = weight[dim] / weight[dim].sum(axis=-1)[..., None]

    src_index[dim], weight[dim] = boundary_dim.fold(
        src_index[dim], weight[dim], coords_dim, src_size, gridtype2[dim]
    )
    if boundary_dim.uses_cval or filter2[dim].name == 'narrowbox':
      uses_cval = True

  # Gather the samples.

  # Recall that src_index = [shape(8, 9, 4), shape(8, 9, 6)].
  src_index_expanded = []
  for dim in range(grid_ndim):
    src_index_dim = np.moveaxis(
        src_index[dim].reshape(src_index[dim].shape + (1,) * (grid_ndim - 1)),
        resampled_ndim,
        resampled_ndim + dim,
    )
    src_index_expanded.append(src_index_dim)
  indices = tuple(src_index_expanded)  # (shape(8, 9, 4, 1), shape(8, 9, 1, 6))
  samples = _arr_getitem(array, indices)  # (8, 9, 4, 6, 3)

  # Indirectly derive samples.ndim (which is unavailable during Tensorflow grad computation).
  samples_ndim = resampled_ndim + grid_ndim + len(sample_shape)

  # Compute an Einstein summation over the samples and each of the per-dimension weights.

  def label(dims: Iterable[int]) -> str:
    return ''.join(chr(ord('a') + i) for i in dims)

  operands: list[Any] = [samples]  # (8, 9, 4, 6, 3)
  assert samples_ndim < 26  # Letters 'a' through 'z'.
  labels = [label(range(samples_ndim))]  # ['abcde']
  for dim in range(grid_ndim):
    operands.append(weight[dim])  # (8, 9, 4), then (8, 9, 6)
    labels.append(label(list(range(resampled_ndim)) + [resampled_ndim + dim]))  # 'abc' then 'abd'
  output_label = label(
      list(range(resampled_ndim)) + list(range(resampled_ndim + grid_ndim, samples_ndim))
  )  # 'abe'
  subscripts = ','.join(labels) + '->' + output_label  # 'abcde,abc,abd->abe'
  array = _arr_einsum(subscripts, *operands)  # (8, 9, 3)

  # Gathering `samples` is the memory bottleneck.  It would be ideal if the gather() and einsum()
  # computations could be fused.  In Jax, https://github.com/jax-ml/jax/issues/3206 suggests
  # that this may become possible.  In any case, for large outputs it helps to partition the
  # evaluation over output tiles (using max_block_size).

  if uses_cval:
    cval_weight = 1.0 - np.multiply.reduce(
        [weight[dim].sum(axis=-1) for dim in range(grid_ndim)]
    )  # (8, 9)
    cval_weight_reshaped = cval_weight.reshape(cval_weight.shape + (1,) * len(sample_shape))
    array += _make_array((cval_weight_reshaped * cval).astype(precision, copy=False), arraylib)

  array = dst_gamma2.encode(array, dtype)
  return array


def resample_affine(
    array: _Array,
    /,
    shape: Iterable[int],
    matrix: _ArrayLike,
    *,
    gridtype: str | Gridtype | None = None,
    src_gridtype: str | Gridtype | Iterable[str | Gridtype] | None = None,
    dst_gridtype: str | Gridtype | Iterable[str | Gridtype] | None = None,
    filter: str | Filter | Iterable[str | Filter] = _DEFAULT_FILTER,
    prefilter: str | Filter | Iterable[str | Filter] | None = None,
    precision: _DTypeLike | None = None,
    dtype: _DTypeLike | None = None,
    **kwargs: Any,
) -> _Array:
  """Resample a source array using an affinely transformed grid of given shape.

  The `matrix` transformation can be linear,
    `source_point = matrix @ destination_point`,
  or it can be affine where the last matrix column is an offset vector,
    `source_point = matrix @ (destination_point, 1.0)`.

  Args:
    array: Regular grid of source sample values, as an array object recognized by `ARRAYLIBS`.
      The array must have numeric type.  The number of grid dimensions is determined from
      `matrix.shape[0]`; the remaining dimensions are for each sample value and are all
      linearly interpolated.
    shape: Dimensions of the desired destination grid.  The number of destination grid dimensions
      may be different from that of the source grid.
    matrix: 2D array for a linear or affine transform from unit-domain destination points
      (in a space with `len(shape)` dimensions) into unit-domain source points (in a space with
      `matrix.shape[0]` dimensions).  If the matrix has `len(shape) + 1` columns, the last column
      is the affine offset (i.e., translation).
    gridtype: Placement of samples on all dimensions of both the source and output domain grids,
      specified as either a name in `GRIDTYPES` or a `Gridtype` instance.  It defaults to `'dual'`
      if `gridtype`, `src_gridtype`, and `dst_gridtype` are all kept `None`.
    src_gridtype: Placement of samples in the source domain grid for each dimension.
      Parameters `gridtype` and `src_gridtype` cannot both be set.
    dst_gridtype: Placement of samples in the output domain grid for each dimension.
      Parameters `gridtype` and `dst_gridtype` cannot both be set.
    filter: The reconstruction kernel for each dimension in `matrix.shape[0]`, specified as either
      a filter name in `FILTERS` or a `Filter` instance.
    prefilter: The prefilter kernel for each dimension in `len(shape)`, specified as either
      a filter name in `FILTERS` or a `Filter` instance.  It is used during downsampling
      (i.e., minification).  If `None`, it inherits the value of `filter`.
    precision: Inexact precision of intermediate computations.  If `None`, it is determined based
      on `array.dtype` and `dtype`.
    dtype: Desired data type of the output array.  If `None`, it is taken to be `array.dtype`.
      If it is a uint type, the intermediate float values are rescaled from the [0.0, 1.0] range
      to the uint range.
    **kwargs: Additional parameters for `resample` function.

  Returns:
    An array of the same class as the source `array`, representing a grid with specified `shape`,
    where each grid value is resampled from `array`.  Thus the shape of the returned array is
    `shape + array.shape[matrix.shape[0]:]`.
  """
  shape = tuple(shape)
  matrix = np.asarray(matrix)
  dst_ndim = len(shape)
  if matrix.ndim != 2:
    raise ValueError(f'Array {matrix} is not a 2D matrix.')
  src_ndim = matrix.shape[0]
  # grid_shape = array.shape[:src_ndim]
  is_affine = matrix.shape[1] == dst_ndim + 1
  if src_ndim > len(_arr_shape(array)):
    raise ValueError(
        f'Matrix {matrix} has more rows ({matrix.shape[0]}) than ndim in'
        f' array.shape={_arr_shape(array)}.'
    )
  if matrix.shape[1] != dst_ndim and not is_affine:
    raise ValueError(
        f'Matrix has {matrix.shape=}, but we expect either {dst_ndim} or {dst_ndim + 1} columns.'
    )
  src_gridtype2, dst_gridtype2 = _get_gridtypes(
      gridtype, src_gridtype, dst_gridtype, src_ndim, dst_ndim
  )
  prefilter = filter if prefilter is None else prefilter
  filter2 = [_get_filter(f) for f in np.broadcast_to(np.array(filter), src_ndim)]
  prefilter2 = [_get_filter(f) for f in np.broadcast_to(np.array(prefilter), src_ndim)]
  del src_gridtype, dst_gridtype, filter, prefilter
  dtype = _arr_dtype(array) if dtype is None else np.dtype(dtype)
  precision = _get_precision(precision, [_arr_dtype(array), dtype], [])
  weight_precision = _real_precision(precision)

  dst_position_list = []  # per dimension
  for dim in range(dst_ndim):
    dst_size = shape[dim]
    dst_index = np.arange(dst_size, dtype=weight_precision)
    dst_position_list.append(dst_gridtype2[dim].point_from_index(dst_index, dst_size))
  dst_position = np.meshgrid(*dst_position_list, indexing='ij')

  linear_matrix = matrix[:, :-1] if is_affine else matrix
  src_position = np.tensordot(linear_matrix, dst_position, 1)
  coords = np.moveaxis(src_position, 0, -1)
  if is_affine:
    coords += matrix[:, -1]

  # TODO: Based on grid_shape, shape, linear_matrix, and prefilter, determine a
  # convolution prefilter and apply it to bandlimit 'array', using boundary for padding.

  return resample(
      array,
      coords,
      gridtype=src_gridtype2,
      filter=filter2,
      prefilter=prefilter2,
      precision=precision,
      dtype=dtype,
      **kwargs,
  )


def _resize_using_resample(
    array: _Array,
    /,
    shape: Iterable[int],
    *,
    scale: _ArrayLike = 1.0,
    translate: _ArrayLike = 0.0,
    filter: str | Filter | Iterable[str | Filter] = _DEFAULT_FILTER,
    fallback: bool = False,
    **kwargs: Any,
) -> _Array:
  """Use the more general `resample` operation for `resize`, as a debug tool."""
  shape = tuple(shape)
  scale = np.broadcast_to(scale, len(shape))
  translate = np.broadcast_to(translate, len(shape))
  # TODO: let resample() do prefiltering for proper downsampling.
  src_shape = _arr_shape(array)[: len(shape)]
  has_minification = np.any(np.array(shape) < src_shape) or np.any(scale < 1.0)
  filter2 = [_get_filter(f) for f in np.broadcast_to(np.array(filter), len(shape))]
  has_auto_trapezoid = any(f.name == 'trapezoid' for f in filter2)
  if fallback and (has_minification or has_auto_trapezoid):
    return _original_resize(array, shape, scale=scale, translate=translate, filter=filter, **kwargs)
  offset = -translate / scale
  matrix = np.concatenate([np.diag(1.0 / scale), offset[:, None]], axis=1)
  return resample_affine(array, shape, matrix, filter=filter, **kwargs)


def rotation_about_center_in_2d(
    src_shape: _ArrayLike,
    /,
    angle: float,
    *,
    new_shape: _ArrayLike | None = None,
    scale: float = 1.0,
) -> _NDArray:
  """Return the 3x3 matrix mapping the destination unit domain into the source unit domain.

  The returned matrix accounts for the possibly non-square domain shapes.

  Args:
    src_shape: Resolution `(ny, nx)` of the source domain grid.
    angle: Angle in radians (positive from x to y axis) applied when mapping the source domain
      onto the destination domain.
    new_shape: Resolution `(ny, nx)` of the destination domain grid; it defaults to `src_shape`.
    scale: Scaling factor applied when mapping the source domain onto the destination domain.
  """

  def translation_matrix(vector: _NDArray) -> _NDArray:
    matrix = np.eye(len(vector) + 1)
    matrix[:-1, -1] = vector
    return matrix

  def scaling_matrix(scale: _NDArray) -> _NDArray:
    return np.diag(tuple(scale) + (1.0,))

  def rotation_matrix_2d(angle: float) -> _NDArray:
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]])

  src_shape = np.asarray(src_shape)
  new_shape = src_shape if new_shape is None else np.asarray(new_shape)
  _check_eq(src_shape.shape, (2,))
  _check_eq(new_shape.shape, (2,))
  half = np.array([0.5, 0.5])
  matrix = (
      translation_matrix(half)
      @ scaling_matrix(min(src_shape) / src_shape)
      @ rotation_matrix_2d(angle)
      @ scaling_matrix(scale * new_shape / min(new_shape))
      @ translation_matrix(-half)
  )
  assert np.allclose(matrix[-1], [0.0, 0.0, 1.0])
  return matrix


def rotate_image_about_center(
    image: _Array,
    /,
    angle: float,
    *,
    new_shape: _ArrayLike | None = None,
    scale: float = 1.0,
    num_rotations: int = 1,
    **kwargs: Any,
) -> _Array:
  """Return a copy of `image` rotated about its center.

  Args:
    image: Source grid samples; the first two dimensions are spatial (ny, nx).
    angle: Angle in radians (positive from x to y axis) applied when mapping the source domain
      onto the destination domain.
    new_shape: Resolution `(ny, nx)` of the output grid; it defaults to `image.shape[:2]`.
    scale: Scaling factor applied when mapping the source domain onto the destination domain.
    num_rotations: Number of rotations (each by `angle`).  Successive resamplings are useful in
      analyzing the filtering quality.
    **kwargs: Additional parameters for `resample_affine`.
  """
  new_shape = _arr_shape(image)[:2] if new_shape is None else np.asarray(new_shape)
  for _ in range(num_rotations):
    src_shape = _arr_shape(image)[:2]  # It becomes new_shape after the first rotation.
    matrix = rotation_about_center_in_2d(src_shape, angle, new_shape=new_shape, scale=scale)
    image = resample_affine(image, new_shape, matrix[:-1], **kwargs)
  return image


def _pil_image_resize(
    array: _ArrayLike,
    /,
    shape: Iterable[int],
    *,
    filter: str,
    boundary: str = 'natural',
    cval: float = 0.0,
) -> _NDArray:
  """Invoke `PIL.Image.resize` using the same parameters as `resize`."""
  import PIL.Image

  if boundary != 'natural':
    raise ValueError(f"{boundary=} must equal 'natural'.")
  del cval
  array = np.asarray(array)
  assert 1 <= array.ndim <= 3
  assert np.issubdtype(array.dtype, np.floating)
  shape = tuple(shape)
  _check_eq(len(shape), 2 if array.ndim >= 2 else 1)
  if array.ndim == 1:
    return _pil_image_resize(array[None], (1, *shape), filter=filter)[0]
  if not hasattr(PIL.Image, 'Resampling'):  # Pillow<9.0
    PIL.Image.Resampling = PIL.Image  # type: ignore
  filters = {
      'impulse': PIL.Image.Resampling.NEAREST,
      'box': PIL.Image.Resampling.BOX,
      'triangle': PIL.Image.Resampling.BILINEAR,
      'hamming1': PIL.Image.Resampling.HAMMING,
      'cubic': PIL.Image.Resampling.BICUBIC,
      'lanczos3': PIL.Image.Resampling.LANCZOS,
  }
  if filter not in filters:
    raise ValueError(f'{filter=} not in {filters=}.')
  pil_resample = filters[filter]
  ny, nx = shape
  if array.ndim == 2:
    return np.array(PIL.Image.fromarray(array).resize((nx, ny), resample=pil_resample), array.dtype)
  stack = []
  for channel in np.moveaxis(array, -1, 0):
    pil_image = PIL.Image.fromarray(channel).resize((nx, ny), resample=pil_resample)
    stack.append(np.array(pil_image, array.dtype))
  return np.dstack(stack)


def _cv_resize(
    array: _ArrayLike,
    /,
    shape: Iterable[int],
    *,
    filter: str,
    boundary: str = 'clamp',
    cval: float = 0.0,
) -> _NDArray:
  """Invoke `cv.resize` using the same parameters as `resize`."""
  import cv2 as cv

  if boundary != 'clamp':
    raise ValueError(f"{boundary=} must equal 'clamp'.")
  del cval
  array = np.asarray(array)
  assert 1 <= array.ndim <= 3
  shape = tuple(shape)
  _check_eq(len(shape), 2 if array.ndim >= 2 else 1)
  if array.ndim == 1:
    return _cv_resize(array[None], (1, *shape), filter=filter)[0]
  filters = {
      'impulse': cv.INTER_NEAREST,  # Or consider cv.INTER_NEAREST_EXACT.
      'triangle': cv.INTER_LINEAR_EXACT,  # Or just cv.INTER_LINEAR.
      'trapezoid': cv.INTER_AREA,
      'sharpcubic': cv.INTER_CUBIC,
      'lanczos4': cv.INTER_LANCZOS4,
  }
  if filter not in filters:
    raise ValueError(f'{filter=} not in {filters=}.')
  interpolation = filters[filter]
  result = cv.resize(array, shape[::-1], interpolation=interpolation)
  if array.ndim == 3 and result.ndim == 2:
    assert array.shape[2] == 1
    return result[..., None]  # Add back the last dimension dropped by cv.resize().
  return result


def _scipy_ndimage_resize(
    array: _ArrayLike,
    /,
    shape: Iterable[int],
    *,
    filter: str,
    boundary: str = 'reflect',
    cval: float = 0.0,
    scale: float | Iterable[float] = 1.0,
    translate: float | Iterable[float] = 0.0,
) -> _NDArray:
  """Invoke `scipy.ndimage.map_coordinates` using the same parameters as `resize`."""
  array = np.asarray(array)
  shape = tuple(shape)
  assert 1 <= len(shape) <= array.ndim
  filters = {'box': 0, 'triangle': 1} | {f'cardinal{i}': i for i in range(2, 6)}
  if filter not in filters:
    raise ValueError(f'{filter=} not in {filters=}.')
  order = filters[filter]
  boundaries = {'reflect': 'reflect', 'wrap': 'grid-wrap', 'clamp': 'nearest', 'border': 'constant'}
  if boundary not in boundaries:
    raise ValueError(f'{boundary=} not in {boundaries=}.')
  mode = boundaries[boundary]
  shape_all = shape + array.shape[len(shape) :]
  coords = np.moveaxis(np.indices(shape_all, array.dtype), 0, -1)
  coords[..., : len(shape)] = (
      (coords[..., : len(shape)] + 0.5) / shape - np.asarray(translate)
  ) / np.asarray(scale) * np.array(array.shape)[: len(shape)] - 0.5
  coords = np.moveaxis(coords, -1, 0)
  return scipy.ndimage.map_coordinates(array, coords, order=order, mode=mode, cval=cval)


def _skimage_transform_resize(
    array: _ArrayLike,
    /,
    shape: Iterable[int],
    *,
    filter: str,
    boundary: str = 'reflect',
    cval: float = 0.0,
) -> _NDArray:
  """Invoke `skimage.transform.resize` using the same parameters as `resize`."""
  import skimage.transform

  array = np.asarray(array)
  shape = tuple(shape)
  assert 1 <= len(shape) <= array.ndim
  filters = {'box': 0, 'triangle': 1} | {f'cardinal{i}': i for i in range(2, 6)}
  if filter not in filters:
    raise ValueError(f'{filter=} not in {filters=}.')
  order = filters[filter]
  boundaries = {'reflect': 'symmetric', 'wrap': 'wrap', 'clamp': 'edge', 'border': 'constant'}
  if boundary not in boundaries:
    raise ValueError(f'{boundary=} not in {boundaries=}.')
  mode = boundaries[boundary]
  shape_all = shape + array.shape[len(shape) :]
  # Default anti_aliasing=None automatically enables (poor) Gaussian prefilter if downsampling.
  # clip=False is the default behavior in `resampler` if the output type is non-integer.
  # With numpy 2.5, pyrefly infers a union including an array-API `Array`, so narrow it.
  return np.asarray(
      skimage.transform.resize(
          array, shape_all, order=order, mode=mode, cval=cval, clip=False
      )  # type: ignore[no-untyped-call]
  )


_TORCH_INTERPOLATE_MODE_FROM_FILTER = {
    'impulse': 'nearest-exact',  # ('nearest' matches buggy OpenCV's INTER_NEAREST)
    'trapezoid': 'area',
    'triangle': 'bilinear',
    'sharpcubic': 'bicubic',
}


def _torch_nn_resize(
    array: _ArrayLike,
    /,
    shape: Iterable[int],
    *,
    filter: str,
    boundary: str = 'clamp',
    cval: float = 0.0,
    antialias: bool = False,
) -> _TorchTensor:
  """Invoke `torch.nn.functional.interpolate` using the same parameters as `resize`."""
  import torch

  if filter not in _TORCH_INTERPOLATE_MODE_FROM_FILTER:
    raise ValueError(f'{filter=} not in {_TORCH_INTERPOLATE_MODE_FROM_FILTER=}.')
  if boundary != 'clamp':
    raise ValueError(f"{boundary=} must equal 'clamp'.")
  del cval
  a = torch.as_tensor(array)
  del array
  assert 1 <= a.ndim <= 3
  shape = tuple(shape)
  _check_eq(len(shape), 2 if a.ndim >= 2 else 1)
  mode = _TORCH_INTERPOLATE_MODE_FROM_FILTER[filter]

  def local_resize(a: _TorchTensor) -> _TorchTensor:
    # For upsampling, BILINEAR antialias is same PSNR and slower,
    #  and BICUBIC antialias is worse PSNR and faster.
    # For downsampling, antialias improves PSNR for both BILINEAR and BICUBIC.
    # Default align_corners=None corresponds to False which is what we desire.
    return torch.nn.functional.interpolate(a, shape, mode=mode, antialias=antialias)

  match a.ndim:
    case 1:
      shape = (1, *shape)
      return local_resize(a[None, None, None])[0, 0, 0]
    case 2:
      return local_resize(a[None, None])[0, 0]
    case _:
      return local_resize(a.moveaxis(2, 0)[None])[0].moveaxis(0, 2)


def _jax_image_resize(
    array: _ArrayLike,
    /,
    shape: Iterable[int],
    *,
    filter: str,
    boundary: str = 'natural',
    cval: float = 0.0,
    scale: float | Iterable[float] = 1.0,
    translate: float | Iterable[float] = 0.0,
) -> _JaxArray:
  """Invoke `jax.image.scale_and_translate` using the same parameters as `resize`."""
  import jax.image
  import jax.numpy as jnp

  filters = 'triangle cubic lanczos3 lanczos5'.split()
  if filter not in filters:
    raise ValueError(f'{filter=} not in {filters=}.')
  if boundary != 'natural':
    raise ValueError(f"{boundary=} must equal 'natural'.")
  # When `scale` or `translate` are applied, any region outside the unit domain is assigned value 0.
  # To be consistent, the parameter `cval` must be zero.
  if scale != 1.0 and cval != 0.0:
    raise ValueError(f'Non-unity {scale=} requires that {cval=} be zero.')
  if translate != 0.0 and cval != 0.0:
    raise ValueError(f'Nonzero {translate=} requires that {cval=} be zero.')
  array2 = jnp.asarray(array)
  del array
  shape = tuple(shape)
  assert len(shape) <= array2.ndim
  completed_shape = shape + (1,) * (array2.ndim - len(shape))
  spatial_dims = list(range(len(shape)))
  scale2 = np.broadcast_to(np.array(scale), len(shape))
  scale2 = scale2 / np.array(array2.shape[: len(shape)]) * np.array(shape)
  translate2 = np.broadcast_to(np.array(translate), len(shape))
  translate2 = translate2 * np.array(shape)
  return jax.image.scale_and_translate(
      array2, completed_shape, spatial_dims, scale2, translate2, filter
  )


_CANDIDATE_RESIZERS: dict[str, Callable[..., _AnyArray]] = {
    'resampler.resize': resize,
    'PIL.Image.resize': _pil_image_resize,
    'cv.resize': _cv_resize,
    'scipy.ndimage.map_coordinates': _scipy_ndimage_resize,
    'skimage.transform.resize': _skimage_transform_resize,
    'torch.nn.functional.interpolate': _torch_nn_resize,
    'jax.image.scale_and_translate': _jax_image_resize,
}


def _resizer_is_available(library_function: str) -> bool:
  """Return whether the resizer is available as an installed package."""
  top_name = library_function.split('.', 1)[0]
  module = {'cv': 'cv2'}.get(top_name, top_name)
  return importlib.util.find_spec(module) is not None


_RESIZERS = {
    library_function: resizer
    for library_function, resizer in _CANDIDATE_RESIZERS.items()
    if _resizer_is_available(library_function)
}


def _find_closest_filter(filter: str, resizer: Callable[..., Any]) -> str:
  """Return the filter supported by `resizer` (i.e., `*_resize`) that is closest to `filter`."""
  match filter:
    case 'box_like':
      return {
          _cv_resize: 'trapezoid',
          _skimage_transform_resize: 'box',
          _torch_nn_resize: 'trapezoid',
      }.get(resizer, 'box')
    case 'cubic_like':
      return {
          _cv_resize: 'sharpcubic',
          _scipy_ndimage_resize: 'cardinal3',
          _skimage_transform_resize: 'cardinal3',
          _torch_nn_resize: 'sharpcubic',
      }.get(resizer, 'cubic')
    case 'high_quality':
      return {
          _pil_image_resize: 'lanczos3',
          _cv_resize: 'lanczos4',
          _scipy_ndimage_resize: 'cardinal5',
          _skimage_transform_resize: 'cardinal5',
          _torch_nn_resize: 'sharpcubic',
      }.get(resizer, 'lanczos5')
    case _:
      return filter


# For Emacs:
# Local Variables:
# fill-column: 100
# End:
