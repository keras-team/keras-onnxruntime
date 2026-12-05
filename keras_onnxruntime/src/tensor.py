"""Eager `ONNXTensor` backend tensor wrapper and shared operator mixin."""

import functools
import inspect
import operator

import ml_dtypes
import numpy as np

from keras.src.backend.common import standardize_dtype


def to_numpy_dtype(dtype):
    """Converts a Keras or NumPy dtype spec into a NumPy dtype or `bfloat16`."""
    dt = standardize_dtype(dtype)
    if dt == "bfloat16":
        return ml_dtypes.bfloat16
    return np.dtype(dt)


def _is_symbolic_like(x):
    return x.__class__.__name__ in ("ONNXKerasTensor", "KerasTensor")


class _TensorOpsMixin:
    """Shared Python operator delegation.

    Operators delegate to `keras_onnxruntime.src.ops.numpy`.
    """

    # The op modules import tensor types, so load them lazily.
    def _numpy_ops(self):
        from keras_onnxruntime.src.ops import numpy as numpy_ops

        return numpy_ops

    def _binary_op(self, other, op_name, *, reverse=False):
        # Yield to KerasTensor so Functional symbolic graphs record a node.
        if other.__class__.__name__ == "KerasTensor":
            return NotImplemented
        fn = getattr(self._numpy_ops(), op_name)
        return fn(other, self) if reverse else fn(self, other)

    def __eq__(self, other):
        if other is None:
            return False
        if other.__class__.__name__ == "KerasTensor":
            return NotImplemented
        if not (
            isinstance(other, (bool, int, float, list, tuple))
            or hasattr(other, "dtype")
        ):
            return NotImplemented
        return self._numpy_ops().equal(self, other)

    def __ne__(self, other):
        if other is None:
            return True
        if other.__class__.__name__ == "KerasTensor":
            return NotImplemented
        if not (
            isinstance(other, (bool, int, float, list, tuple))
            or hasattr(other, "dtype")
        ):
            return NotImplemented
        return self._numpy_ops().not_equal(self, other)

    def __add__(self, other):
        return self._binary_op(other, "add")

    def __radd__(self, other):
        return self._binary_op(other, "add", reverse=True)

    def __sub__(self, other):
        return self._binary_op(other, "subtract")

    def __rsub__(self, other):
        return self._binary_op(other, "subtract", reverse=True)

    def __mul__(self, other):
        return self._binary_op(other, "multiply")

    def __rmul__(self, other):
        return self._binary_op(other, "multiply", reverse=True)

    def __truediv__(self, other):
        return self._binary_op(other, "divide")

    def __rtruediv__(self, other):
        return self._binary_op(other, "divide", reverse=True)

    def __floordiv__(self, other):
        return self._binary_op(other, "floor_divide")

    def __rfloordiv__(self, other):
        return self._binary_op(other, "floor_divide", reverse=True)

    def __mod__(self, other):
        return self._binary_op(other, "mod")

    def __rmod__(self, other):
        return self._binary_op(other, "mod", reverse=True)

    def __pow__(self, other):
        return self._binary_op(other, "power")

    def __rpow__(self, other):
        return self._binary_op(other, "power", reverse=True)

    def __matmul__(self, other):
        return self._binary_op(other, "matmul")

    def __rmatmul__(self, other):
        return self._binary_op(other, "matmul", reverse=True)

    def __neg__(self):
        return self._numpy_ops().negative(self)

    def __pos__(self):
        return self

    def __abs__(self):
        return self._numpy_ops().abs(self)

    def __lt__(self, other):
        return self._binary_op(other, "less")

    def __le__(self, other):
        return self._binary_op(other, "less_equal")

    def __gt__(self, other):
        return self._binary_op(other, "greater")

    def __ge__(self, other):
        return self._binary_op(other, "greater_equal")

    def __round__(self, ndigits=None):
        return self._numpy_ops().round(
            self, decimals=0 if ndigits is None else ndigits
        )


def _contains_symbolic(key):
    if _is_symbolic_like(key):
        return True
    if isinstance(key, builtins_slice_type):
        return (
            _is_symbolic_like(key.start)
            or _is_symbolic_like(key.stop)
            or _is_symbolic_like(key.step)
        )
    if isinstance(key, (tuple, list)):
        return any(_contains_symbolic(item) for item in key)
    return False


def _is_multi_axis_list(key):
    return isinstance(key, list) and any(
        isinstance(item, (builtins_slice_type, type(Ellipsis), type(None)))
        for item in key
    )


def _unwrap_index(key):
    if isinstance(key, ONNXTensor):
        return key._data
    if isinstance(key, builtins_slice_type):
        return slice(
            None if key.start is None else _unwrap_slice_bound(key.start),
            None if key.stop is None else _unwrap_slice_bound(key.stop),
            None if key.step is None else _unwrap_slice_bound(key.step),
        )
    if isinstance(key, tuple):
        return tuple(_unwrap_index(item) for item in key)
    if isinstance(key, list):
        items = [_unwrap_index(item) for item in key]
        if any(
            isinstance(item, (builtins_slice_type, type(Ellipsis), type(None)))
            for item in items
        ):
            return tuple(items)
        return items
    return key


def _unwrap_slice_bound(val):
    if isinstance(val, ONNXTensor):
        return operator.index(val)
    return val


builtins_slice_type = slice


def _unpickle_onnx_tensor(data):
    return ONNXTensor(data, copy=False)


class ONNXTensor(_TensorOpsMixin):
    """Immutable eager backend tensor wrapping a NumPy array.

    The tensor itself is not an `np.ndarray`.
    """

    __slots__ = ("_data",)
    __hash__ = None
    sparse = False
    ragged = False

    def __init__(self, data, *, copy=False):
        arr = data._data if isinstance(data, ONNXTensor) else np.asarray(data)
        self._data = arr.copy() if copy else arr

    @property
    def shape(self):
        return self._data.shape

    @property
    def dtype(self):
        return self._data.dtype

    @property
    def ndim(self):
        return self._data.ndim

    @property
    def size(self):
        return self._data.size

    @property
    def nbytes(self):
        return self._data.nbytes

    @property
    def itemsize(self):
        return self._data.itemsize

    @property
    def T(self):
        return ONNXTensor(self._data.T, copy=False)

    @property
    def mT(self):
        return ONNXTensor(np.swapaxes(self._data, -1, -2), copy=False)

    @property
    def real(self):
        return self

    @property
    def imag(self):
        return ONNXTensor(np.zeros_like(self._data), copy=False)

    def numpy(self):
        return np.array(self._data, order="C", copy=True)

    def tolist(self):
        return self._data.tolist()

    def item(self, *args):
        return self._data.item(*args)

    def copy(self):
        return ONNXTensor(self._data.copy(), copy=False)

    def astype(self, dtype, copy=True):
        np_dt = to_numpy_dtype(dtype)
        if not copy and self._data.dtype == np_dt:
            return self
        return ONNXTensor(self._data.astype(np_dt), copy=False)

    def reshape(self, *shape):
        target = (
            shape[0]
            if len(shape) == 1
            and isinstance(shape[0], (tuple, list, np.ndarray, ONNXTensor))
            else shape
        )
        if isinstance(target, (np.ndarray, ONNXTensor)):
            target = tuple(int(v) for v in np.asarray(target).tolist())
        return ONNXTensor(self._data.reshape(target), copy=False)

    def transpose(self, *axes):
        if not axes:
            axes_arg = None
        elif len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes_arg = tuple(axes[0])
        else:
            axes_arg = axes
        return ONNXTensor(self._data.transpose(axes_arg), copy=False)

    def squeeze(self, axis=None):
        return ONNXTensor(self._data.squeeze(axis=axis), copy=False)

    def flatten(self):
        return ONNXTensor(self._data.flatten(), copy=False)

    def ravel(self):
        return ONNXTensor(self._data.ravel(), copy=False)

    def conj(self):
        return self

    def view(self, dtype=None):
        return ONNXTensor(self._data.view(dtype=dtype), copy=False)

    def __len__(self):
        return len(self._data)

    def __iter__(self):
        if self._data.ndim == 0:
            raise TypeError("iteration over a 0-d ONNXTensor")
        for i in range(self._data.shape[0]):
            yield ONNXTensor(self._data[i], copy=False)

    def __getitem__(self, key):
        if _contains_symbolic(key):
            from keras_onnxruntime.src.compiler import tensor as tracing

            sym_self = tracing.emit(
                "Identity",
                [self._data],
                tracing.ONNXKerasTensor(
                    self.shape, standardize_dtype(self.dtype)
                ),
            )
            norm_key = tuple(key) if _is_multi_axis_list(key) else key
            return tracing._getitem_symbolic(sym_self, norm_key)
        res = self._data[_unwrap_index(key)]
        return ONNXTensor(res, copy=False)

    def __setitem__(self, key, value):
        del key, value
        raise ValueError(
            "Assignment destination is read-only; `ONNXTensor` objects are "
            "immutable."
        )

    def __bool__(self):
        if self._data.size != 1:
            raise ValueError(
                "The truth value of an ONNXTensor with more than one element "
                "is ambiguous. Use a.any() or a.all()."
            )
        return bool(self._data)

    def __int__(self):
        if self._data.ndim != 0:
            raise TypeError(
                "Only 0-dimensional arrays can be converted to Python scalars."
            )
        return int(self._data)

    def __float__(self):
        if self._data.ndim != 0:
            raise TypeError(
                "Only 0-dimensional arrays can be converted to Python scalars."
            )
        return float(self._data)

    def __index__(self):
        if self._data.ndim != 0 or not np.issubdtype(
            self._data.dtype, np.integer
        ):
            raise TypeError(
                "Only integer scalar `ONNXTensor` can be converted to an index."
            )
        return int(self._data)

    def __array__(self, dtype=None, copy=None):
        arr = self._data
        if dtype is not None:
            np_dt = np.dtype(dtype)
            if arr.dtype != np_dt:
                if copy is False:
                    raise ValueError(
                        f"Cannot create a view of dtype {np_dt} for "
                        f"`ONNXTensor` with dtype {arr.dtype}."
                    )
                return arr.astype(np_dt)
        if copy:
            return arr.copy()
        return arr

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if any(_is_symbolic_like(x) for x in inputs):
            return NotImplemented
        if kwargs.get("out") is not None:
            return NotImplemented
        # Binary division by a left-hand `np.ndarray` must follow Keras
        # int->float32 promotion rather than NumPy's float64 default.
        if (
            method == "__call__"
            and ufunc is np.true_divide
            and not kwargs
            and len(inputs) == 2
        ):
            return self._numpy_ops().divide(inputs[0], inputs[1])
        raw_inputs = tuple(
            x._data if isinstance(x, ONNXTensor) else x for x in inputs
        )
        raw_kwargs = {
            k: v._data if isinstance(v, ONNXTensor) else v
            for k, v in kwargs.items()
        }
        res = getattr(ufunc, method)(*raw_inputs, **raw_kwargs)
        return wrap_eager_arrays(res)

    def _bit_or_logic(self, other, bit_op, logic_op, *, reverse=False):
        if other.__class__.__name__ == "KerasTensor":
            return NotImplemented
        ops = self._numpy_ops()
        is_bool = self._data.dtype == np.bool_ and getattr(
            other, "dtype", type(other)
        ) in (bool, np.bool_, "bool")
        fn = getattr(ops, logic_op if is_bool else bit_op)
        return fn(other, self) if reverse else fn(self, other)

    def __and__(self, other):
        return self._bit_or_logic(other, "bitwise_and", "logical_and")

    def __rand__(self, other):
        return self._bit_or_logic(
            other, "bitwise_and", "logical_and", reverse=True
        )

    def __or__(self, other):
        return self._bit_or_logic(other, "bitwise_or", "logical_or")

    def __ror__(self, other):
        return self._bit_or_logic(
            other, "bitwise_or", "logical_or", reverse=True
        )

    def __xor__(self, other):
        return self._bit_or_logic(other, "bitwise_xor", "logical_xor")

    def __rxor__(self, other):
        return self._bit_or_logic(
            other, "bitwise_xor", "logical_xor", reverse=True
        )

    def __invert__(self):
        ops = self._numpy_ops()
        return (
            ops.logical_not(self)
            if self._data.dtype == np.bool_
            else ops.bitwise_not(self)
        )

    def __lshift__(self, other):
        return self._numpy_ops().bitwise_left_shift(self, other)

    def __rlshift__(self, other):
        return self._numpy_ops().bitwise_left_shift(other, self)

    def __rshift__(self, other):
        return self._numpy_ops().bitwise_right_shift(self, other)

    def __rrshift__(self, other):
        return self._numpy_ops().bitwise_right_shift(other, self)

    def __dlpack__(self, **kwargs):
        return self._data.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self._data.__dlpack_device__()

    def __reduce__(self):
        return (_unpickle_onnx_tensor, (self._data,))

    def __repr__(self):
        return (
            f"ONNXTensor(shape={self.shape}, "
            f"dtype={standardize_dtype(self.dtype)}, numpy={self._data!r})"
        )


def wrap_eager_arrays(value):
    """Wraps eager `np.ndarray` / `np.generic` leaves in `ONNXTensor`."""
    if isinstance(value, ONNXTensor) or _is_symbolic_like(value):
        return value
    if isinstance(value, (np.ndarray, np.generic)):
        return ONNXTensor(value, copy=False)
    if isinstance(value, tuple):
        return tuple(wrap_eager_arrays(v) for v in value)
    if isinstance(value, list):
        return [wrap_eager_arrays(v) for v in value]
    if isinstance(value, dict):
        return {k: wrap_eager_arrays(v) for k, v in value.items()}
    return value


def wrap_module_eager_outputs(module, *, exclude=()):
    """Ensures every public function in `module` returns `ONNXTensor`s eagerly.

    Applies only to functions defined in `module`.
    """
    excluded = set(exclude)
    for name, fn in list(vars(module).items()):
        if (
            name.startswith("_")
            or name in excluded
            or not inspect.isfunction(fn)
            or fn.__module__ != module.__name__
            or getattr(fn, "_kort_wrapped", False)
        ):
            continue

        @functools.wraps(fn)
        def wrapped(*args, _fn=fn, **kwargs):
            return wrap_eager_arrays(_fn(*args, **kwargs))

        wrapped._kort_wrapped = True
        setattr(module, name, wrapped)
