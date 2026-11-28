import builtins
import string

import numpy as np
from keras.src.backend import config
from keras.src.backend.common import dtypes
from keras.src.backend.common import standardize_dtype
from keras.src.backend.common.backend_utils import canonicalize_axis
from keras.src.backend.config import floatx

from . import core
from ..compiler import tensor as tracing

# Every op computes with NumPy for concrete inputs and records ONNX nodes when
# any input is a symbolic `ONNXKerasTensor`.


def _operand_dtype(x):
    if hasattr(x, "dtype"):
        return standardize_dtype(x.dtype)
    if isinstance(x, (list, tuple)):
        return standardize_dtype(core.convert_to_tensor(x).dtype)
    return type(x)


def _promote(*xs, force_float=False, int64_to_floatx=False):
    """Keras promotion respecting `x64_mode` while keeping internal ONNX 64-bit shape tensors."""
    del int64_to_floatx
    if force_float and len(xs) == 1 and hasattr(xs[0], "dtype"):
        dt = dtypes.promote_to_float_dtype(xs[0].dtype)
    else:
        args = [_operand_dtype(x) for x in xs] + ([float] if force_float else [])
        dt = standardize_dtype(dtypes.result_type(*args))
    if config.x64_mode() != "explicit_x64":
        sym_64 = {
            x.dtype
            for x in xs
            if tracing.is_symbolic(x)
            and x.dtype in ("int64", "uint64", "float64")
        }
        if sym_64:
            if "float64" in sym_64 or (force_float and sym_64):
                return "float64"
            if dt == "int32" and "int64" in sym_64:
                return "int64"
            if dt == "uint32" and "uint64" in sym_64:
                return "uint64"
    return dt


def _promoted_dtype(x1, x2):
    return _promote(x1, x2)


def _as_eager_tensor(x):
    """Converts `x` to an array, using Keras default dtypes for Python scalars/lists."""
    return core.convert_to_tensor(x)


def _eager_float_unary(np_fn, x):
    arr = _as_eager_tensor(x)
    dt = _promote(arr, force_float=True, int64_to_floatx=True)
    return np.asarray(np_fn(arr.astype(dt)), dtype=dt)


def _binary(onnx_op, keras_op, x1, x2, dtype=None):
    spec = tracing.keras_spec("numpy", keras_op, x1, x2)
    out_dt = dtype or _promote(x1, x2, force_float=(keras_op == "Divide"))
    if out_dt == "bool" and onnx_op in ("Add", "Mul"):
        onnx_op = "Or" if onnx_op == "Add" else "And"
    spec = tracing.ONNXKerasTensor(spec.shape, out_dt)
    inputs = [tracing.as_input(x1, out_dt), tracing.as_input(x2, out_dt)]
    return tracing.emit(onnx_op, inputs, spec)


def _unary(onnx_op, keras_op, x, dtype=None):
    spec = tracing.keras_spec("numpy", keras_op, x)
    out_dt = dtype or spec.dtype
    spec = tracing.ONNXKerasTensor(spec.shape, out_dt)
    return tracing.emit(onnx_op, [tracing.as_input(x, out_dt)], spec)


def _float_unary(onnx_op, keras_op, x):
    dt = _promote(x, force_float=True, int64_to_floatx=True)
    return _unary(onnx_op, keras_op, x, dtype=dt)


def _axes(axis):
    if axis is None:
        return None
    if isinstance(axis, (list, tuple)):
        return [int(a) for a in axis]
    return [int(axis)]


def _sum_dtype(dtype, symbolic=False):
    d = standardize_dtype(dtype)
    if not symbolic:
        d = core.cap_to_32bit(d)
    if d in ("bool", "int8", "int16"):
        return "int32"
    if d in ("uint8", "uint16"):
        return "uint32"
    return d


_EMPTY_REDUCE_IDENTITY = {
    "Sum": 0,
    "Prod": 1,
    "Mean": float("nan"),
    "Logsumexp": float("-inf"),
}


def _canonical_reduce_axes(axis, ndim):
    if axis is None:
        return None
    canon = [canonicalize_axis(a, ndim) for a in _axes(axis)]
    if len(set(canon)) != len(canon):
        raise ValueError(f"Duplicate value in `axis`: {axis}.")
    return canon


def _reduce_compute_dtype(keras_op, out_dt):
    if out_dt in (
        "bfloat16",
        "float16",
        "float32",
        "float64",
        "int32",
        "int64",
    ):
        return out_dt
    if out_dt in ("bool", "int8", "int16"):
        return "int32"
    if out_dt in ("uint8", "uint16", "uint32"):
        return "int64"
    if out_dt == "uint64" and keras_op == "Prod":
        return "int64"
    return out_dt


def _empty_reduce_tensor(x_in, reduced_axes, keepdims, spec, identity, out_dt):
    val = tracing.as_input(tracing.as_input(identity, out_dt), spec.dtype)
    if len(spec.shape) == 0:
        return (
            val
            if tracing.is_symbolic(val)
            else tracing.emit("Identity", [val], spec)
        )
    reduced_set = set(reduced_axes)
    x_sh = None
    out_dims = []
    for i in range(x_in.ndim):
        if i in reduced_set:
            if keepdims:
                out_dims.append(1)
        elif x_in.shape[i] is not None:
            out_dims.append(int(x_in.shape[i]))
        else:
            if x_sh is None:
                x_sh = core.shape(x_in)
            out_dims.append(x_sh[i])
    return tracing.emit("Expand", [val, _shape_tensor(out_dims)], spec)


def _emit_reduce_with_empty_guard(
    onnx_op, x_in, axes, keepdims, spec, empty_identity, out_dt
):
    if axes == [] or x_in.ndim == 0:
        # NumPy reduces nothing for `axis=()` or a 0-D scalar input.
        return x_in
    norm_axes = list(range(x_in.ndim)) if axes is None else axes

    def _emit_native():
        inputs = [x_in]
        if axes is not None:
            inputs.append(tracing.constant(axes, "int64"))
        return tracing.emit(onnx_op, inputs, spec, keepdims=int(keepdims))

    # Work around https://github.com/microsoft/onnxruntime/issues/34243:
    # CUDAExecutionProvider fails in PrepareForReduce (`keepdims || dim != 0`)
    # when any reduced axis has size 0 and `keepdims=0`, and writes 0 instead
    # of NaN / -inf for empty ReduceMean / ReduceLogSumExp even with keepdims=1.
    if empty_identity is not None:
        if builtins.any(x_in.shape[a] == 0 for a in norm_axes):
            return _empty_reduce_tensor(
                x_in, norm_axes, keepdims, spec, empty_identity, out_dt
            )
        dyn_axes = [a for a in norm_axes if x_in.shape[a] is None]
        if dyn_axes:
            sh = tracing.emit_shape(x_in)
            if len(dyn_axes) == 1:
                min_dim = tracing.emit(
                    "Gather",
                    [sh, tracing.constant(dyn_axes[0], "int64")],
                    tracing.ONNXKerasTensor((), "int64"),
                    axis=0,
                )
            else:
                gathered = tracing.emit(
                    "Gather",
                    [sh, tracing.constant(dyn_axes, "int64")],
                    tracing.ONNXKerasTensor((len(dyn_axes),), "int64"),
                    axis=0,
                )
                min_dim = tracing.emit(
                    "ReduceMin",
                    [gathered],
                    tracing.ONNXKerasTensor((), "int64"),
                    keepdims=0,
                )
            is_empty = equal(min_dim, tracing.constant(0, "int64"))
            return core.cond(
                is_empty,
                lambda: _empty_reduce_tensor(
                    x_in, norm_axes, keepdims, spec, empty_identity, out_dt
                ),
                _emit_native,
            )

    return _emit_native()


def _reduce(
    onnx_op,
    keras_op,
    x,
    axis,
    keepdims,
    module="numpy",
    dtype=None,
    empty_identity=None,
    clamp_initial=False,
):
    canon_axes = _canonical_reduce_axes(axis, x.ndim)
    spec_kwargs = {"axis": canon_axes, "keepdims": keepdims}
    if keras_op == "Prod":
        spec_kwargs["dtype"] = dtype
    spec = tracing.keras_spec(module, keras_op, x, **spec_kwargs)
    if keras_op in ("Mean", "Logsumexp"):
        out_dt = _promote(x, force_float=True, int64_to_floatx=True)
    elif keras_op == "Sum":
        out_dt = _sum_dtype(x.dtype, symbolic=True)
    elif keras_op == "Prod":
        out_dt = (
            core.cap_to_32bit(dtype)
            if dtype is not None
            else _sum_dtype(x.dtype, symbolic=True)
        )
    else:
        out_dt = standardize_dtype(x.dtype)

    comp_dt = _reduce_compute_dtype(keras_op, out_dt)
    supported = tracing._SUPPORTED_DTYPES.get(onnx_op)
    if (
        supported is not None
        and comp_dt not in supported
        and not (comp_dt in ("bfloat16", "float16") and "float32" in supported)
    ):
        raise NotImplementedError(
            f"The ONNX `{onnx_op}` op does not support {comp_dt} inputs, so "
            "this operation is not implemented yet for that dtype in the "
            "onnxruntime backend."
        )

    src = tracing.as_input(x, "bool") if out_dt == "bool" else x
    x_in = tracing.as_input(src, comp_dt)
    comp_spec = tracing.ONNXKerasTensor(spec.shape, comp_dt)
    identity = (
        empty_identity
        if empty_identity is not None
        else _EMPTY_REDUCE_IDENTITY.get(keras_op)
    )
    red = _emit_reduce_with_empty_guard(
        onnx_op, x_in, canon_axes, keepdims, comp_spec, identity, out_dt
    )
    if clamp_initial and empty_identity is not None:
        init_comp = tracing.as_input(
            tracing.as_input(empty_identity, out_dt), comp_dt
        )
        red = tracing.emit(keras_op, [red, init_comp], comp_spec)
    return tracing.as_input(red, out_dt)


def _unpack_dims(shape):
    if not tracing.is_symbolic(shape) and hasattr(shape, "numpy"):
        shape = np.asarray(shape)
    if tracing.is_symbolic(shape):
        if shape.ndim == 0:
            return [shape]
        if shape.ndim == 1 and shape.shape[0] is not None:
            return [shape[i] for i in range(shape.shape[0])]
        raise ValueError(f"Expected a 0-D or static-length 1-D shape, got {shape}.")
    if isinstance(shape, (int, np.integer)):
        return [int(shape)]
    if isinstance(shape, (list, tuple)):
        out = []
        for d in shape:
            if not tracing.is_symbolic(d) and hasattr(d, "numpy"):
                d = np.asarray(d)
            if isinstance(d, (int, np.integer)) or (
                isinstance(d, np.ndarray) and d.ndim == 0
            ):
                out.append(int(d))
            else:
                out.append(d)
        return out
    return np.atleast_1d(shape).tolist()


def _shape_tensor(dims):
    if not dims:
        return tracing.constant(np.zeros((0,), dtype="int64"), "int64")
    if not tracing.any_symbolic(dims):
        return tracing.constant([int(d) for d in dims], "int64")
    parts = [
        tracing.as_input(expand_dims(d, 0), "int64")
        if tracing.is_symbolic(d)
        else tracing.constant([int(d)], "int64")
        for d in dims
    ]
    if len(parts) == 1:
        return parts[0]
    return tracing.emit(
        "Concat", parts, tracing.ONNXKerasTensor((len(dims),), "int64"), axis=0
    )


def add(x1, x2):
    if tracing.any_symbolic(x1, x2):
        return _binary("Add", "Add", x1, x2)
    dt = _promote(x1, x2)
    return np.add(np.asarray(x1, dtype=dt), np.asarray(x2, dtype=dt))

def subtract(x1, x2):
    if tracing.any_symbolic(x1, x2):
        return _binary("Sub", "Subtract", x1, x2)
    dt = _promote(x1, x2)
    return np.subtract(np.asarray(x1, dtype=dt), np.asarray(x2, dtype=dt))

def multiply(x1, x2):
    if tracing.any_symbolic(x1, x2):
        return _binary("Mul", "Multiply", x1, x2)
    dt = _promote(x1, x2)
    return np.multiply(np.asarray(x1, dtype=dt), np.asarray(x2, dtype=dt))

def divide(x1, x2):
    if tracing.any_symbolic(x1, x2):
        return _binary("Div", "Divide", x1, x2)
    dt = _promote(x1, x2, force_float=True)
    return np.divide(np.asarray(x1, dtype=dt), np.asarray(x2, dtype=dt))

true_divide = divide

def negative(x):
    if tracing.is_symbolic(x):
        return tracing.emit("Sub", [tracing.constant(0, x.dtype), x], x)
    return np.negative(_as_eager_tensor(x))

def power(x1, x2):
    dt = _promote(x1, x2)
    if dt == "bool":
        dt = "int32"
    if tracing.any_symbolic(x1, x2):
        return _binary("Pow", "Power", x1, x2, dtype=dt)
    return np.power(np.asarray(x1, dtype=dt), np.asarray(x2, dtype=dt))

def square(x):
    if tracing.is_symbolic(x):
        dt = "int32" if x.dtype == "bool" else x.dtype
        spec = tracing.ONNXKerasTensor(x.shape, dt)
        x_in = tracing.as_input(x, dt)
        return tracing.emit("Mul", [x_in, x_in], spec)
    arr = _as_eager_tensor(x)
    return np.square(arr.astype("int32") if arr.dtype == np.bool_ else arr)

def sqrt(x):
    if tracing.is_symbolic(x):
        return _float_unary("Sqrt", "Sqrt", x)
    return _eager_float_unary(np.sqrt, x)

def reciprocal(x):
    if tracing.is_symbolic(x):
        return _float_unary("Reciprocal", "Reciprocal", x)
    return _eager_float_unary(np.reciprocal, x)

def abs(x):
    if tracing.is_symbolic(x):
        if x.dtype == "bool":
            return x
        return _unary("Abs", "Abs", x, dtype=x.dtype)
    return np.abs(_as_eager_tensor(x))

absolute = abs

def sign(x):
    if tracing.is_symbolic(x):
        if x.dtype == "bool":
            raise TypeError("`sign` does not support bool inputs.")
        return _unary("Sign", "Sign", x, dtype=x.dtype)
    arr = _as_eager_tensor(x)
    if arr.dtype == np.bool_:
        raise TypeError("`sign` does not support bool inputs.")
    return np.sign(arr)

def clip(x, x_min, x_max):
    if tracing.any_symbolic(x, x_min, x_max):
        x_t = x if tracing.is_symbolic(x) else _as_eager_tensor(x)
        x_dt = standardize_dtype(x_t.dtype)
        out_dt = "int32" if x_dt == "bool" else x_dt
        bounds = [x_t] + [b for b in (x_min, x_max) if b is not None]
        compute_dt = _promote(*bounds)
        if compute_dt == "bool":
            compute_dt = "int32"
        min_ndim = 0 if x_min is None else (x_min.ndim if tracing.is_symbolic(x_min) else np.ndim(x_min))
        max_ndim = 0 if x_max is None else (x_max.ndim if tracing.is_symbolic(x_max) else np.ndim(x_max))
        if min_ndim > 0 or max_ndim > 0:
            out = tracing.as_input(x_t, compute_dt)
            if x_min is not None:
                out = maximum(out, tracing.as_input(x_min, compute_dt))
            if x_max is not None:
                out = minimum(out, tracing.as_input(x_max, compute_dt))
            return tracing.as_input(out, out_dt)
        spec = tracing.keras_spec("numpy", "Clip", x_t, x_min=0, x_max=1)
        clip_spec = tracing.ONNXKerasTensor(spec.shape, compute_dt)
        x_in = tracing.as_input(x_t, compute_dt)
        min_in = None if x_min is None else tracing.as_input(x_min, compute_dt)
        max_in = None if x_max is None else tracing.as_input(x_max, compute_dt)
        clipped = tracing.emit("Clip", [x_in, min_in, max_in], clip_spec)
        return tracing.as_input(clipped, out_dt)
    arr = _as_eager_tensor(x)
    dtype = "int32" if arr.dtype == np.bool_ else standardize_dtype(arr.dtype)
    if x_min is None and x_max is None:
        return arr.astype(dtype)
    return np.clip(arr, x_min, x_max).astype(dtype)

def log(x):
    if tracing.is_symbolic(x):
        return _float_unary("Log", "Log", x)
    return _eager_float_unary(np.log, x)

def exp(x):
    if tracing.is_symbolic(x):
        return _float_unary("Exp", "Exp", x)
    return _eager_float_unary(np.exp, x)

def sin(x):
    if tracing.is_symbolic(x):
        return _float_unary("Sin", "Sin", x)
    return _eager_float_unary(np.sin, x)

def cos(x):
    if tracing.is_symbolic(x):
        return _float_unary("Cos", "Cos", x)
    return _eager_float_unary(np.cos, x)

def tanh(x):
    if tracing.is_symbolic(x):
        return _float_unary("Tanh", "Tanh", x)
    return _eager_float_unary(np.tanh, x)

def maximum(x1, x2):
    dt = _promote(x1, x2)
    if tracing.any_symbolic(x1, x2):
        spec = tracing.ONNXKerasTensor(
            tracing.keras_spec("numpy", "Maximum", x1, x2).shape, dt
        )
        onnx_op = "Or" if dt == "bool" else "Max"
        inputs = [tracing.as_input(x1, dt), tracing.as_input(x2, dt)]
        return tracing.emit(onnx_op, inputs, spec)
    return np.maximum(np.asarray(x1, dtype=dt), np.asarray(x2, dtype=dt))

def minimum(x1, x2):
    dt = _promote(x1, x2)
    if tracing.any_symbolic(x1, x2):
        spec = tracing.ONNXKerasTensor(
            tracing.keras_spec("numpy", "Minimum", x1, x2).shape, dt
        )
        onnx_op = "And" if dt == "bool" else "Min"
        inputs = [tracing.as_input(x1, dt), tracing.as_input(x2, dt)]
        return tracing.emit(onnx_op, inputs, spec)
    return np.minimum(np.asarray(x1, dtype=dt), np.asarray(x2, dtype=dt))

def _compare(onnx_op, keras_op, np_fn, x1, x2):
    if tracing.any_symbolic(x1, x2):
        spec = tracing.keras_spec("numpy", keras_op, x1, x2)
        dtype = _promote(x1, x2)
        if dtype == "bool" and onnx_op != "Equal":
            dtype = "uint8"
        inputs = [tracing.as_input(x1, dtype), tracing.as_input(x2, dtype)]
        return tracing.emit(onnx_op, inputs, spec)
    dtype = _promote(x1, x2)
    return np_fn(np.asarray(x1, dtype=dtype), np.asarray(x2, dtype=dtype))

def equal(x1, x2):
    return _compare("Equal", "Equal", np.equal, x1, x2)

def not_equal(x1, x2):
    if tracing.any_symbolic(x1, x2):
        eq = equal(x1, x2)
        return tracing.emit("Not", [eq], eq)
    dtype = _promote(x1, x2)
    return np.not_equal(np.asarray(x1, dtype=dtype), np.asarray(x2, dtype=dtype))

def greater(x1, x2):
    return _compare("Greater", "Greater", np.greater, x1, x2)

def greater_equal(x1, x2):
    return _compare("GreaterOrEqual", "GreaterEqual", np.greater_equal, x1, x2)

def less(x1, x2):
    return _compare("Less", "Less", np.less, x1, x2)

def less_equal(x1, x2):
    return _compare("LessOrEqual", "LessEqual", np.less_equal, x1, x2)

def logical_and(x1, x2):
    if tracing.any_symbolic(x1, x2):
        spec = tracing.keras_spec("numpy", "LogicalAnd", x1, x2)
        return tracing.emit(
            "And", [tracing.as_input(x1, "bool"), tracing.as_input(x2, "bool")], spec
        )
    return np.logical_and(x1, x2)

def logical_or(x1, x2):
    if tracing.any_symbolic(x1, x2):
        spec = tracing.keras_spec("numpy", "LogicalOr", x1, x2)
        return tracing.emit(
            "Or", [tracing.as_input(x1, "bool"), tracing.as_input(x2, "bool")], spec
        )
    return np.logical_or(x1, x2)

def logical_not(x):
    if tracing.is_symbolic(x):
        spec = tracing.keras_spec("numpy", "LogicalNot", x)
        return tracing.emit("Not", [tracing.as_input(x, "bool")], spec)
    return np.logical_not(x)

def nonzero(x):
    if tracing.is_symbolic(x):
        if x.ndim == 0:
            raise ValueError(
                "Calling `nonzero` on 0-D tensors is not supported."
            )
        nz = tracing.emit(
            "NonZero",
            [x],
            tracing.ONNXKerasTensor((x.ndim, None), "int64"),
        )
        nz_i32 = core.cast(nz, "int32")
        return tuple(core.unstack(nz_i32, num=x.ndim, axis=0))
    arr = _as_eager_tensor(x)
    return tuple(indices.astype("int32") for indices in np.nonzero(arr))


def where(condition, x1=None, x2=None):
    if x1 is None and x2 is None:
        return nonzero(condition)
    if x1 is None or x2 is None:
        raise ValueError("Both `x1` and `x2` must be specified, or neither.")
    if tracing.any_symbolic(condition, x1, x2):
        spec = tracing.keras_spec("numpy", "Where", condition, x1, x2)
        out_dtype = _promote(x1, x2)
        spec = tracing.ONNXKerasTensor(spec.shape, out_dtype)
        cond = tracing.as_input(condition, "bool")
        if out_dtype == "bool":
            u8_spec = tracing.ONNXKerasTensor(spec.shape, "uint8")
            u8 = tracing.emit(
                "Where",
                [cond, tracing.as_input(x1, "uint8"), tracing.as_input(x2, "uint8")],
                u8_spec,
            )
            return tracing.as_input(u8, "bool")
        inputs = [
            cond,
            tracing.as_input(x1, out_dtype),
            tracing.as_input(x2, out_dtype),
        ]
        return tracing.emit("Where", inputs, spec)
    dtype = _promote(x1, x2)
    np_dt = tracing.to_numpy_dtype(dtype)
    return np.where(
        condition, np.asarray(x1, dtype=np_dt), np.asarray(x2, dtype=np_dt)
    )

def _np_axis(axis):
    """NumPy accepts a tuple of axes but not a list."""
    return tuple(axis) if isinstance(axis, list) else axis

def sum(x, axis=None, keepdims=False):
    if tracing.is_symbolic(x):
        return _reduce("ReduceSum", "Sum", x, axis, keepdims)
    arr = _as_eager_tensor(x)
    dt = _sum_dtype(arr.dtype)
    return np.asarray(np.sum(arr, axis=_np_axis(axis), keepdims=keepdims), dtype=dt)

def prod(x, axis=None, keepdims=False, dtype=None):
    if tracing.is_symbolic(x):
        return _reduce("ReduceProd", "Prod", x, axis, keepdims, dtype=dtype)
    arr = _as_eager_tensor(x)
    out_dt = (
        core.cap_to_32bit(dtype) if dtype is not None else _sum_dtype(arr.dtype)
    )
    return np.asarray(
        np.prod(arr, axis=_np_axis(axis), keepdims=keepdims, dtype=out_dt),
        dtype=out_dt,
    )

def mean(x, axis=None, keepdims=False):
    if tracing.is_symbolic(x):
        return _reduce("ReduceMean", "Mean", x, axis, keepdims)
    arr = _as_eager_tensor(x)
    dt = _promote(arr, force_float=True, int64_to_floatx=True)
    return np.asarray(
        np.mean(arr.astype(dt), axis=_np_axis(axis), keepdims=keepdims), dtype=dt
    )

def _extreme(numpy_fn, name, x, axis, keepdims, initial):
    """`max` or `min`. `name` is "Max" or "Min", as Keras and ONNX call them."""
    if tracing.is_symbolic(x):
        return _reduce(
            f"Reduce{name}",
            name,
            x,
            axis,
            keepdims,
            empty_identity=initial,
            clamp_initial=initial is not None,
        )
    arr = _as_eager_tensor(x)
    return np.asarray(
        numpy_fn(arr, axis=_np_axis(axis), keepdims=keepdims, initial=initial),
        dtype=arr.dtype,
    )

def max(x, axis=None, keepdims=False, initial=None):
    return _extreme(np.max, "Max", x, axis, keepdims, initial)

def min(x, axis=None, keepdims=False, initial=None):
    return _extreme(np.min, "Min", x, axis, keepdims, initial)

def any(x, axis=None, keepdims=False):
    if tracing.is_symbolic(x):
        b = core.cast(x, "bool")
        return not_equal(
            sum(core.cast(b, "int32"), axis=axis, keepdims=keepdims), 0
        )
    arr = _as_eager_tensor(x)
    return np.asarray(np.any(arr, axis=_np_axis(axis), keepdims=keepdims), dtype=bool)

def all(x, axis=None, keepdims=False):
    if tracing.is_symbolic(x):
        b = core.cast(x, "bool")
        return equal(
            sum(core.cast(logical_not(b), "int32"), axis=axis, keepdims=keepdims),
            0,
        )
    arr = _as_eager_tensor(x)
    return np.asarray(np.all(arr, axis=_np_axis(axis), keepdims=keepdims), dtype=bool)

def reshape(x, new_shape):
    raw_dims = _unpack_dims(new_shape)
    if tracing.any_symbolic(x, raw_dims):
        x_t = x if tracing.is_symbolic(x) else _as_eager_tensor(x)
        x_dtype = standardize_dtype(x_t.dtype)
        none_positions = [i for i, d in enumerate(raw_dims) if d is None]
        has_explicit_neg_one = builtins.any(
            d is not None and not tracing.is_symbolic(d) and int(d) == -1
            for d in raw_dims
        )
        dims = list(raw_dims)
        if (
            len(none_positions) == 1
            and not has_explicit_neg_one
            and (none_positions[0] >= x_t.ndim or x_t.shape[none_positions[0]] is not None)
        ):
            dims[none_positions[0]] = -1
        elif none_positions:
            x_rt_shape = core.shape(x_t)
            for pos in none_positions:
                if pos < x_t.ndim and x_t.shape[pos] is None:
                    dims[pos] = x_rt_shape[pos]
                else:
                    raise ValueError(
                        f"Cannot infer `None` at axis {pos} in reshape target "
                        f"{raw_dims} for input shape {x_t.shape}."
                    )
        has_neg_one = builtins.any(not tracing.is_symbolic(d) and int(d) == -1 for d in dims)
        attrs = {} if has_neg_one else {"allowzero": 1}
        if not tracing.any_symbolic(dims):
            if has_neg_one and builtins.any(int(d) == 0 for d in dims):
                raise ValueError(
                    f"Cannot infer `-1` in reshape target {dims} containing 0."
                )
            spec = tracing.keras_spec("numpy", "Reshape", x_t, newshape=tuple(dims))
            return tracing.emit("Reshape", [x_t, _shape_tensor(dims)], spec, **attrs)
        static = [None if tracing.is_symbolic(d) or int(d) == -1 else int(d) for d in dims]
        return tracing.emit(
            "Reshape",
            [x_t, _shape_tensor(dims)],
            tracing.ONNXKerasTensor(static, x_dtype),
            **attrs,
        )
    return np.reshape(_as_eager_tensor(x), new_shape)

def broadcast_to(x, shape):
    dims = _unpack_dims(shape)
    if tracing.any_symbolic(x, dims):
        x_t = x if tracing.is_symbolic(x) else _as_eager_tensor(x)
        if len(dims) < x_t.ndim:
            raise ValueError(
                f"Cannot broadcast shape {x_t.shape} to smaller rank {dims}."
            )
        offset = len(dims) - x_t.ndim
        x_runtime_shape = None
        resolved = []
        for i, d in enumerate(dims):
            if d is None:
                if i < offset:
                    raise ValueError(
                        f"Cannot infer `None` leading broadcast dimension in {dims}."
                    )
                if x_runtime_shape is None:
                    x_runtime_shape = core.shape(x_t)
                resolved.append(x_runtime_shape[i - offset])
            else:
                resolved.append(d)
        dims = resolved
        for xd, sd in zip(x_t.shape[::-1], dims[::-1]):
            if xd is not None and not tracing.is_symbolic(sd):
                if xd != 1 and xd != int(sd):
                    raise ValueError(
                        f"Cannot broadcast shape {x_t.shape} to {dims}."
                    )
        static = [None if tracing.is_symbolic(d) else int(d) for d in dims]
        spec = tracing.ONNXKerasTensor(static, standardize_dtype(x_t.dtype))
        return tracing.emit("Expand", [x_t, _shape_tensor(dims)], spec)
    return np.broadcast_to(_as_eager_tensor(x), shape)


def broadcast_arrays(*args):
    if not args:
        return []
    if tracing.any_symbolic(*args):
        tensors = [
            a if tracing.is_symbolic(a) else _as_eager_tensor(a) for a in args
        ]
        b_shape = tracing._static_broadcast_shape([t.shape for t in tensors])
        if len(b_shape) == 0:
            return [
                t
                if tracing.is_symbolic(t)
                else tracing.as_input(t, standardize_dtype(t.dtype))
                for t in tensors
            ]
        z_list = [zeros_like(t, dtype="int32") for t in tensors]
        z_bcast = z_list[0]
        for z_i in z_list[1:]:
            z_bcast = add(z_bcast, z_i)
        sh_tensor = (
            tracing.emit_shape(z_bcast)
            if tracing.is_symbolic(z_bcast)
            else tracing.constant(z_bcast.shape, "int64")
        )
        out = []
        for t in tensors:
            dt = standardize_dtype(t.dtype)
            t_in = t if tracing.is_symbolic(t) else tracing.as_input(t, dt)
            out.append(
                tracing.emit(
                    "Expand",
                    [t_in, sh_tensor],
                    tracing.ONNXKerasTensor(b_shape, dt),
                )
            )
        return out
    return [
        np.array(a, copy=True)
        for a in np.broadcast_arrays(*[_as_eager_tensor(x) for x in args])
    ]

def transpose(x, axes=None):
    if tracing.is_symbolic(x):
        spec = tracing.keras_spec("numpy", "Transpose", x, axes=axes)
        attrs = {} if axes is None else {"perm": [a % x.ndim for a in axes]}
        return tracing.emit("Transpose", [x], spec, **attrs)
    return np.transpose(_as_eager_tensor(x), axes)

def moveaxis(x, source, destination):
    if tracing.is_symbolic(x):
        tracing.keras_spec("numpy", "Moveaxis", x, source=source, destination=destination)
        srcs = [source] if isinstance(source, (int, np.integer)) else list(source)
        dsts = [destination] if isinstance(destination, (int, np.integer)) else list(destination)
        srcs = [int(a) % x.ndim for a in srcs]
        dsts = [int(a) % x.ndim for a in dsts]
        order = [n for n in range(x.ndim) if n not in srcs]
        for dst, src in sorted(zip(dsts, srcs)):
            order.insert(dst, src)
        return transpose(x, order)
    return np.moveaxis(_as_eager_tensor(x), source, destination)

def expand_dims(x, axis):
    if tracing.is_symbolic(x):
        spec = tracing.keras_spec("numpy", "ExpandDims", x, axis=axis)
        return tracing.emit("Unsqueeze", [x, tracing.constant(_axes(axis), "int64")], spec)
    return np.expand_dims(_as_eager_tensor(x), axis)

def squeeze(x, axis=None):
    if tracing.is_symbolic(x):
        spec = tracing.keras_spec("numpy", "Squeeze", x, axis=axis)
        axes = _axes(axis)
        if axes == []:
            return x
        inputs = [x]
        if axes is not None:
            inputs.append(tracing.constant(axes, "int64"))
        return tracing.emit("Squeeze", inputs, spec)
    return np.squeeze(_as_eager_tensor(x), axis=_np_axis(axis))

def _canonicalize_einsum_equation(subscripts):
    """Materializes implicit `->` outputs and remaps labels to lowercase `a..z`."""
    cleaned = subscripts.replace(" ", "")
    if cleaned.count("->") > 1:
        raise ValueError(f"Invalid einsum subscripts: `{subscripts}`.")
    if "->" in cleaned:
        lhs, rhs = cleaned.split("->")
    else:
        lhs = cleaned
        singletons = sorted(ch for ch in set(lhs) if ch.isalpha() and lhs.count(ch) == 1)
        rhs = ("..." if "..." in lhs else "") + "".join(singletons)
    distinct = []
    for ch in lhs + rhs:
        if ch.isalpha() and ch not in distinct:
            distinct.append(ch)
    if len(distinct) > 26:
        raise NotImplementedError(
            "The ONNX `Einsum` op supports at most 26 distinct subscript "
            "labels in the onnxruntime backend."
        )
    remap = dict(zip(distinct, string.ascii_lowercase))
    lhs_out = "".join(remap.get(ch, ch) for ch in lhs)
    rhs_out = "".join(remap.get(ch, ch) for ch in rhs)
    return f"{lhs_out}->{rhs_out}"


def _contraction_dtype(*xs):
    dt = _promote(*xs)
    if builtins.all(
        hasattr(x, "dtype") and standardize_dtype(x.dtype) == "int8" for x in xs
    ):
        return "int32"
    return dt


def matmul(x1, x2):
    dt = _contraction_dtype(x1, x2)
    if tracing.any_symbolic(x1, x2):
        return _binary("MatMul", "Matmul", x1, x2, dtype=dt)
    exec_dt = "float32" if dt in ("float16", "bfloat16") else dt
    return np.matmul(
        np.asarray(x1, dtype=exec_dt), np.asarray(x2, dtype=exec_dt)
    ).astype(tracing.to_numpy_dtype(dt))

def einsum(subscripts, *operands, **kwargs):
    xs = [op if tracing.is_symbolic(op) else _as_eager_tensor(op) for op in operands]
    explicit_dtype = kwargs.pop("dtype", None)
    dtype = (
        core.cap_to_32bit(explicit_dtype)
        if explicit_dtype is not None
        else _contraction_dtype(*xs)
    )
    if tracing.any_symbolic(xs):
        equation = _canonicalize_einsum_equation(subscripts)
        spec = tracing.keras_spec("numpy", "Einsum", *xs, subscripts=equation)
        spec = tracing.ONNXKerasTensor(spec.shape, dtype)
        inputs = [tracing.as_input(op, dtype) for op in xs]
        return tracing.emit("Einsum", inputs, spec, equation=equation)
    exec_dt = "float32" if dtype in ("float16", "bfloat16") else dtype
    return np.einsum(
        subscripts, *[np.asarray(op, dtype=exec_dt) for op in xs], **kwargs
    ).astype(tracing.to_numpy_dtype(dtype))

def _validate_tensordot_axes(axes, ndim1, ndim2):
    if isinstance(axes, (int, np.integer)):
        n = int(axes)
        if n < 0 or n > builtins.min(ndim1, ndim2):
            raise ValueError(f"Invalid `axes={axes}` for ranks {ndim1}, {ndim2}.")
        return list(range(ndim1 - n, ndim1)), list(range(0, n))
    raw_a, raw_b = axes
    if isinstance(raw_a, (int, np.integer)):
        raw_a = [int(raw_a)]
    else:
        raw_a = [int(a) for a in raw_a]
    if isinstance(raw_b, (int, np.integer)):
        raw_b = [int(raw_b)]
    else:
        raw_b = [int(b) for b in raw_b]
    if len(raw_a) != len(raw_b):
        raise ValueError(
            f"`axes` lists must have equal length, got {raw_a} and {raw_b}."
        )
    for a in raw_a:
        if a < -ndim1 or a >= ndim1:
            raise ValueError(f"Axis {a} is out of bounds for rank {ndim1}.")
    for b in raw_b:
        if b < -ndim2 or b >= ndim2:
            raise ValueError(f"Axis {b} is out of bounds for rank {ndim2}.")
    axes_a = [a % ndim1 for a in raw_a]
    axes_b = [b % ndim2 for b in raw_b]
    if len(set(axes_a)) != len(axes_a) or len(set(axes_b)) != len(axes_b):
        raise ValueError(f"Duplicate axes are not allowed in `tensordot`: {axes}.")
    return axes_a, axes_b


def tensordot(x1, x2, axes=2):
    x1_t = x1 if tracing.is_symbolic(x1) else _as_eager_tensor(x1)
    x2_t = x2 if tracing.is_symbolic(x2) else _as_eager_tensor(x2)
    axes_a, axes_b = _validate_tensordot_axes(axes, x1_t.ndim, x2_t.ndim)
    dtype = _promote(x1_t, x2_t)
    if tracing.any_symbolic(x1_t, x2_t):
        shape = tracing.keras_spec(
            "numpy", "Tensordot", x1_t, x2_t, axes=(axes_a, axes_b)
        ).shape
        spec = tracing.ONNXKerasTensor(shape, dtype)
        total_labels = x1_t.ndim + x2_t.ndim - len(axes_a)
        if total_labels > 26:
            raise NotImplementedError(
                "The ONNX `Einsum` op supports at most 26 distinct subscript "
                "labels in the onnxruntime backend."
            )
        letters = iter(string.ascii_lowercase)
        shared = [next(letters) for _ in axes_a]
        map_a = dict(zip(axes_a, shared))
        map_b = dict(zip(axes_b, shared))
        sub1, sub2, out_sub = [], [], []
        for i in range(x1_t.ndim):
            if i in map_a:
                sub1.append(map_a[i])
            else:
                ch = next(letters)
                sub1.append(ch)
                out_sub.append(ch)
        for j in range(x2_t.ndim):
            if j in map_b:
                sub2.append(map_b[j])
            else:
                ch = next(letters)
                sub2.append(ch)
                out_sub.append(ch)
        equation = f"{''.join(sub1)},{''.join(sub2)}->{''.join(out_sub)}"
        inputs = [tracing.as_input(x1_t, dtype), tracing.as_input(x2_t, dtype)]
        return tracing.emit("Einsum", inputs, spec, equation=equation)
    exec_dt = "float32" if dtype in ("float16", "bfloat16") else dtype
    return np.tensordot(
        np.asarray(x1_t, dtype=exec_dt),
        np.asarray(x2_t, dtype=exec_dt),
        axes=(axes_a, axes_b),
    ).astype(tracing.to_numpy_dtype(dtype))

def dot(x1, x2):
    x1_t = x1 if tracing.is_symbolic(x1) else _as_eager_tensor(x1)
    x2_t = x2 if tracing.is_symbolic(x2) else _as_eager_tensor(x2)
    dtype = _promote(x1_t, x2_t)
    if tracing.any_symbolic(x1_t, x2_t):
        if x1_t.ndim == 0 or x2_t.ndim == 0:
            return multiply(x1_t, x2_t)
        if x1_t.ndim == 2 and x2_t.ndim == 2:
            d1, d2 = x1_t.shape[1], x2_t.shape[0]
            if d1 is not None and d2 is not None and d1 != d2:
                raise ValueError(
                    f"Incompatible shapes for `dot`: {x1_t.shape} and {x2_t.shape}."
                )
            spec = tracing.ONNXKerasTensor((x1_t.shape[0], x2_t.shape[1]), dtype)
            return tracing.emit(
                "MatMul",
                [tracing.as_input(x1_t, dtype), tracing.as_input(x2_t, dtype)],
                spec,
            )
        if x2_t.ndim == 1:
            d1, d2 = x1_t.shape[-1], x2_t.shape[0]
            if d1 is not None and d2 is not None and d1 != d2:
                raise ValueError(
                    f"Incompatible shapes for `dot`: {x1_t.shape} and {x2_t.shape}."
                )
            return tensordot(x1_t, x2_t, axes=1)
        return tensordot(x1_t, x2_t, axes=([-1], [-2]))
    exec_dt = "float32" if dtype in ("float16", "bfloat16") else dtype
    return np.dot(
        np.asarray(x1_t, dtype=exec_dt), np.asarray(x2_t, dtype=exec_dt)
    ).astype(tracing.to_numpy_dtype(dtype))

def _as_tensors(xs):
    """Lists and Python scalars become arrays, so every item has a dtype."""
    return [
        x if tracing.is_symbolic(x) else _as_eager_tensor(x) for x in xs
    ]

def _common_dtype(xs):
    """Dtype to join `xs` in: unchanged if they agree, else 64-bit-preserving promotion."""
    return _promote(*xs)

def _join(keras_op, xs, inputs, dtype, axis):
    shape = tracing.keras_spec("numpy", keras_op, xs, axis=axis).shape
    spec = tracing.ONNXKerasTensor(shape, dtype)
    return tracing.emit("Concat", inputs, spec, axis=axis)

def concatenate(xs, axis=0):
    xs = _as_tensors(xs)
    dtype = _common_dtype(xs)
    if tracing.any_symbolic(xs):
        inputs = [tracing.as_input(x, dtype) for x in xs]
        return _join("Concatenate", xs, inputs, dtype, axis)
    return np.concatenate([np.asarray(x, dtype=dtype) for x in xs], axis=axis)

def stack(xs, axis=0):
    xs = _as_tensors(xs)
    dtype = _common_dtype(xs)
    if tracing.any_symbolic(xs):
        # ONNX has no stack: give every input the new axis, then concatenate.
        inputs = [tracing.as_input(expand_dims(x, axis), dtype) for x in xs]
        return _join("Stack", xs, inputs, dtype, axis)
    return np.stack([np.asarray(x, dtype=dtype) for x in xs], axis=axis)

def split(x, indices_or_sections, axis=0):
    if tracing.is_symbolic(x):
        if np.ndim(indices_or_sections) == 0:
            sections = int(indices_or_sections)
            specs = tracing.keras_spec(
                "numpy", "Split", x, indices_or_sections=sections, axis=axis
            )
            ax = int(axis) % x.ndim
            if x.shape[ax] is not None:
                split_sizes = tracing.constant(
                    [x.shape[ax] // sections] * sections, "int64"
                )
            else:
                dim = core.slice(tracing.emit_shape(x), [ax], [1])
                part = tracing.emit(
                    "Div", [dim, tracing.constant([sections], "int64")], dim
                )
                split_sizes = tracing.emit(
                    "Expand",
                    [part, tracing.constant([sections], "int64")],
                    tracing.ONNXKerasTensor((sections,), "int64"),
                )
            return tracing.emit_multi("Split", [x, split_sizes], specs, axis=ax)
        # Split points follow Python slicing rules (negative, out of range
        # and descending indices are all legal), so each part is a `Slice`
        # and its size comes from slicing a range of the same length.
        bounds = [0, *[int(i) for i in indices_or_sections], None]
        size = x.shape[axis]
        parts = []
        for start, end in zip(bounds[:-1], bounds[1:]):
            shape = list(x.shape)
            shape[axis] = None if size is None else len(range(size)[start:end])
            spec = tracing.ONNXKerasTensor(shape, x.dtype)
            parts.append(tracing.emit_slice(x, [start], [end], [axis], spec))
        return parts
    return np.split(_as_eager_tensor(x), indices_or_sections, axis=axis)

def tile(x, repeats):
    if tracing.any_symbolic(x, repeats):
        rep_items = _unpack_dims(repeats)
        x_t = x if tracing.is_symbolic(x) else _as_eager_tensor(x)
        x_dt = standardize_dtype(x_t.dtype)
        x_sym = x_t if tracing.is_symbolic(x_t) else tracing.as_input(x_t, x_dt)
        if len(rep_items) < x_sym.ndim:
            rep_items = [1] * (x_sym.ndim - len(rep_items)) + rep_items
        elif len(rep_items) > x_sym.ndim:
            x_sym = expand_dims(x_sym, tuple(range(len(rep_items) - x_sym.ndim)))
        out_shape = []
        for in_d, r in zip(x_sym.shape, rep_items):
            if not tracing.is_symbolic(r) and int(r) == 0:
                out_shape.append(0)
            elif in_d is None or tracing.is_symbolic(r):
                out_shape.append(None)
            else:
                out_shape.append(in_d * int(r))
        return tracing.emit(
            "Tile",
            [x_sym, _shape_tensor(rep_items)],
            tracing.ONNXKerasTensor(out_shape, x_dt),
        )
    return np.tile(_as_eager_tensor(x), repeats)

def repeat(x, repeats, axis=None):
    if tracing.is_symbolic(repeats):
        if repeats.ndim != 0:
            raise NotImplementedError(
                "`repeat` with non-scalar symbolic `repeats` is not "
                "implemented yet for the onnxruntime backend."
            )
        x_t = x if tracing.is_symbolic(x) else _as_eager_tensor(x)
        x_dt = standardize_dtype(x_t.dtype)
        x_sym = x_t if tracing.is_symbolic(x_t) else tracing.as_input(x_t, x_dt)
        if axis is None:
            x_sym, ax = reshape(x_sym, (-1,)), 0
        else:
            ax = canonicalize_axis(int(axis), x_sym.ndim)
        perm = None
        if ax != x_sym.ndim - 1:
            perm = [i for i in range(x_sym.ndim) if i != ax] + [ax]
            x_sym = transpose(x_sym, perm)
        tile_reps = [1] * x_sym.ndim + [repeats]
        tiled = tile(expand_dims(x_sym, -1), tile_reps)
        dims = tracing.emit_shape(x_sym)
        last_dim = core.slice(dims, [x_sym.ndim - 1], [1])
        scaled = tracing.emit(
            "Mul", [last_dim, tracing.as_int64_1d(repeats)], last_dim
        )
        target = (
            scaled
            if x_sym.ndim == 1
            else concatenate([core.slice(dims, [0], [x_sym.ndim - 1]), scaled])
        )
        out_shape = list(x_sym.shape)
        out_shape[-1] = None
        out = tracing.emit(
            "Reshape",
            [tiled, target],
            tracing.ONNXKerasTensor(out_shape, x_dt),
            allowzero=1,
        )
        if perm is not None:
            out = transpose(out, [perm.index(i) for i in range(len(perm))])
        return out
    if tracing.is_symbolic(x):
        # Keras shape inference only understands plain ints and lists.
        repeats = np.asarray(repeats).tolist()
        spec = tracing.keras_spec("numpy", "Repeat", x, repeats=repeats, axis=axis)
        if axis is None:
            x, axis = reshape(x, (-1,)), 0
        axis = axis % x.ndim
        counts = np.atleast_1d(repeats)
        if counts.size != 1:
            # One count per element: gather each index as often as needed.
            if x.shape[axis] is None:
                raise NotImplementedError(
                    "`repeat` with per-element `repeats` along a dimension "
                    "of unknown size is not implemented yet for the "
                    "onnxruntime backend."
                )
            indices = np.repeat(np.arange(x.shape[axis]), counts)
            return tracing.emit(
                "Gather", [x, tracing.constant(indices, "int64")], spec, axis=axis
            )
        count = int(counts[0])
        if count == 0:
            return tracing.emit_slice(x, [0], [0], [axis], spec)
        # Move `axis` to the last dimension so every axis before it stays at the
        # same index in `tiled` (`[..., n, count]`). In opset 18, `Reshape`
        # copies matching `0` dimensions cleanly, and `n * count` avoids `-1`
        # when an earlier dimension is `0`.
        perm = None
        if axis != x.ndim - 1:
            perm = [i for i in range(x.ndim) if i != axis] + [axis]
            x = transpose(x, perm)
        tile_repeats = [1] * (x.ndim + 1)
        tile_repeats[-1] = count
        tiled = tile(expand_dims(x, -1), tile_repeats)
        dims = tracing.emit_shape(x)
        last_dim = core.slice(dims, [x.ndim - 1], [1])
        scaled = tracing.emit(
            "Mul", [last_dim, tracing.constant([count], "int64")], last_dim
        )
        target = (
            scaled
            if x.ndim == 1
            else concatenate([core.slice(dims, [0], [x.ndim - 1]), scaled])
        )
        reshaped_spec = (
            spec
            if perm is None
            else tracing.ONNXKerasTensor([spec.shape[i] for i in perm], spec.dtype)
        )
        out = tracing.emit("Reshape", [tiled, target], reshaped_spec)
        if perm is not None:
            out = transpose(out, [perm.index(i) for i in range(len(perm))])
        return out
    return np.repeat(_as_eager_tensor(x), repeats, axis=axis)

def _trilu(x, k, upper):
    if tracing.any_symbolic(x, k):
        x_t = x if tracing.is_symbolic(x) else _as_eager_tensor(x)
        if x_t.ndim < 1:
            raise ValueError("`triu` and `tril` require an input with rank >= 1.")
        if x_t.ndim == 1:
            n = core.shape(x_t)[0]
            x_t = broadcast_to(expand_dims(x_t, 0), (n, n))
        spec = tracing.keras_spec(
            "numpy",
            "Triu" if upper else "Tril",
            x_t,
            k=0 if tracing.is_symbolic(k) else int(k),
        )
        k_in = tracing.as_int64_scalar(k)
        return tracing.emit("Trilu", [x_t, k_in], spec, upper=int(upper))
    arr = _as_eager_tensor(x)
    if arr.ndim < 1:
        raise ValueError("`triu` and `tril` require an input with rank >= 1.")
    return np.triu(arr, k=k) if upper else np.tril(arr, k=k)

def triu(x, k=0):
    return _trilu(x, k, upper=True)

def tril(x, k=0):
    return _trilu(x, k, upper=False)

def _scalar_range_bound(val, dtype):
    t = tracing.as_input(val, dtype)
    if tracing.is_symbolic(t):
        if t.shape == ():
            return t
        return tracing.emit(
            "Reshape",
            [t, tracing.constant(np.zeros((0,), dtype="int64"), "int64")],
            tracing.ONNXKerasTensor((), dtype),
        )
    return np.asarray(t, dtype=tracing.to_numpy_dtype(dtype)).reshape(())


def arange(start, stop=None, step=None, dtype=None):
    if dtype is None:
        to_resolve = [start]
        if stop is not None:
            to_resolve.append(stop)
        if step is not None:
            to_resolve.append(step)
        dtype = _promote(*to_resolve)
    elif dtype == "int64" and tracing.any_symbolic(start, stop, step):
        dtype = "int64"
    else:
        dtype = core.cap_to_32bit(dtype)
    if stop is None:
        start, stop = 0, start
    if step is None:
        step = 1
    if not tracing.is_symbolic(step) and float(np.asarray(step)) == 0.0:
        raise ValueError("`step` in `arange` cannot be zero.")
    if tracing.any_symbolic(start, stop, step):
        s_in = _scalar_range_bound(start, dtype)
        e_in = _scalar_range_bound(stop, dtype)
        d_in = _scalar_range_bound(step, dtype)
        return tracing.emit(
            "Range", [s_in, e_in, d_in], tracing.ONNXKerasTensor((None,), dtype)
        )
    np_dt = tracing.to_numpy_dtype(dtype)
    if "int" in dtype:
        for bound in (start, stop, step):
            if isinstance(bound, int):
                np.array(bound, dtype=np_dt)
    return np.arange(start, stop, step=step, dtype=np_dt)

def full(shape, fill_value, dtype=None):
    dtype = core.cap_to_32bit(dtype or floatx())
    dims = _unpack_dims(shape)
    if tracing.any_symbolic(dims, fill_value):
        val = tracing.as_input(fill_value, dtype)
        static = [None if tracing.is_symbolic(d) else int(d) for d in dims]
        return tracing.emit(
            "Expand", [val, _shape_tensor(dims)], tracing.ONNXKerasTensor(static, dtype)
        )
    np_dt = tracing.to_numpy_dtype(dtype)
    fill_arr = np.asarray(fill_value).astype(np_dt)
    return np.full(dims, fill_arr, dtype=np_dt)

def zeros(shape, dtype=None):
    return full(shape, 0, dtype=dtype or floatx())

def ones(shape, dtype=None):
    return full(shape, 1, dtype=dtype or floatx())

def full_like(x, fill_value, dtype=None):
    x_t = x if tracing.is_symbolic(x) else _as_eager_tensor(x)
    dtype = core.cap_to_32bit(dtype or x_t.dtype)
    if tracing.any_symbolic(x_t, fill_value):
        val = tracing.as_input(fill_value, dtype)
        shape_t = (
            tracing.emit_shape(x_t)
            if tracing.is_symbolic(x_t)
            else tracing.constant(x_t.shape, "int64")
        )
        return tracing.emit(
            "Expand", [val, shape_t], tracing.ONNXKerasTensor(x_t.shape, dtype)
        )
    np_dt = tracing.to_numpy_dtype(dtype)
    fill_arr = np.asarray(fill_value).astype(np_dt)
    return np.full_like(x_t, fill_arr, dtype=np_dt)

def zeros_like(x, dtype=None):
    return full_like(x, 0, dtype=dtype)

def ones_like(x, dtype=None):
    return full_like(x, 1, dtype=dtype)

def take(x, indices, axis=None):
    if tracing.any_symbolic(x, indices):
        x_t = x if tracing.is_symbolic(x) else _as_eager_tensor(x)
        idx_t = indices if tracing.is_symbolic(indices) else np.asarray(indices)
        idx_dtype = standardize_dtype(idx_t.dtype)
        if "int" not in idx_dtype:
            raise TypeError(
                f"`take` indices must have an integer dtype, got {idx_dtype}."
            )
        if axis is None:
            x_src = (
                reshape(x_t, (-1,))
                if tracing.is_symbolic(x_t)
                else x_t.reshape(-1)
            )
            ax = 0
            out_shape = tuple(idx_t.shape)
        else:
            x_src = x_t
            ax = canonicalize_axis(int(axis), x_t.ndim)
            out_shape = (
                tuple(x_t.shape[:ax])
                + tuple(idx_t.shape)
                + tuple(x_t.shape[ax + 1 :])
            )
        spec = tracing.ONNXKerasTensor(out_shape, standardize_dtype(x_t.dtype))
        return tracing.emit(
            "Gather", [x_src, tracing.as_input(idx_t, "int64")], spec, axis=ax
        )
    x_arr = _as_eager_tensor(x)
    idx_arr = np.asarray(indices)
    idx_dtype = standardize_dtype(idx_arr.dtype)
    if "int" not in idx_dtype:
        raise TypeError(
            f"`take` indices must have an integer dtype, got {idx_dtype}."
        )
    return np.asarray(np.take(x_arr, idx_arr, axis=axis), dtype=x_arr.dtype)

def _normalize_pad_width(pad_width, ndim):
    if isinstance(pad_width, (int, np.integer)):
        pairs = [(int(pad_width), int(pad_width))] * ndim
    else:
        seq = list(pad_width)
        if not seq:
            if ndim == 0:
                return []
            raise ValueError(
                f"`pad_width` must match tensor rank {ndim}, got {pad_width}."
            )
        if isinstance(seq[0], (int, np.integer)):
            if len(seq) == 1:
                pairs = [(int(seq[0]), int(seq[0]))] * ndim
            elif len(seq) == 2:
                pairs = [(int(seq[0]), int(seq[1]))] * ndim
            else:
                raise ValueError(
                    "`pad_width` flat sequence must have length 1 or 2, "
                    f"got {pad_width}."
                )
        else:
            norm = []
            for pw in seq:
                pw_seq = list(pw)
                if len(pw_seq) == 1:
                    norm.append((int(pw_seq[0]), int(pw_seq[0])))
                elif len(pw_seq) == 2:
                    norm.append((int(pw_seq[0]), int(pw_seq[1])))
                else:
                    raise ValueError(
                        "`pad_width` entries must have length 1 or 2, "
                        f"got {pad_width}."
                    )
            if len(norm) == 1:
                pairs = norm * ndim
            elif len(norm) == ndim:
                pairs = norm
            else:
                raise ValueError(
                    "`pad_width` must have the same length as `x.shape`. "
                    f"Received pad_width={pad_width} for rank {ndim}."
                )
    if builtins.any(b < 0 or a < 0 for b, a in pairs):
        raise ValueError(
            f"`pad_width` cannot contain negative values, got {pad_width}."
        )
    return pairs

def pad(x, pad_width, mode="constant", constant_values=None):
    if constant_values is not None and mode != "constant":
        raise ValueError(
            "Argument `constant_values` can only be provided when "
            f"`mode == 'constant'`. Received: mode={mode}"
        )
    if tracing.any_symbolic(x, constant_values):
        if mode not in ("constant", "reflect", "edge", "symmetric"):
            raise NotImplementedError(
                f"`pad` with mode={mode!r} is not implemented yet for the "
                "onnxruntime backend."
            )
        x_t = x if tracing.is_symbolic(x) else _as_eager_tensor(x)
        pairs = _normalize_pad_width(pad_width, x_t.ndim)
        if x_t.ndim == 0:
            return x_t if tracing.is_symbolic(x_t) else core.convert_to_tensor(x_t)
        x_dtype = standardize_dtype(x_t.dtype)
        if mode == "symmetric":
            cur = x_t if tracing.is_symbolic(x_t) else tracing.constant(x_t, x_dtype)
            for ax, (b, a) in enumerate(pairs):
                if b == 0 and a == 0:
                    continue
                n_static = cur.shape[ax]
                if n_static is not None:
                    if n_static == 0:
                        raise ValueError(
                            f"can't extend empty axis {ax} using modes other than 'constant' or 'empty'"
                        )
                    t = np.arange(-b, n_static + a, dtype="int64")
                    u = np.mod(t, 2 * n_static)
                    idx_np = np.where(u < n_static, u, 2 * n_static - 1 - u).astype("int64")
                    idx_1d = tracing.constant(idx_np, "int64")
                    out_dim = n_static + b + a
                else:
                    n_rt = tracing.as_input(core.shape(cur)[ax], "int64")
                    end_rt = add(n_rt, tracing.constant(a, "int64"))
                    t = tracing.emit(
                        "Range",
                        [
                            tracing.constant(-b, "int64"),
                            end_rt,
                            tracing.constant(1, "int64"),
                        ],
                        tracing.ONNXKerasTensor((None,), "int64"),
                    )
                    two_n = multiply(tracing.constant(2, "int64"), n_rt)
                    u = mod(add(mod(t, two_n), two_n), two_n)
                    idx_1d = where(
                        less(u, n_rt),
                        u,
                        subtract(subtract(two_n, tracing.constant(1, "int64")), u),
                    )
                    out_dim = None
                new_shape = cur.shape[:ax] + (out_dim,) + cur.shape[ax + 1 :]
                cur = tracing.emit(
                    "Gather",
                    [cur, tracing.as_input(idx_1d, "int64")],
                    tracing.ONNXKerasTensor(new_shape, x_dtype),
                    axis=ax,
                )
            return cur
        pads_1d = [b for b, _ in pairs] + [a for _, a in pairs]
        out_shape = tuple(
            None if d is None else d + b + a
            for d, (b, a) in zip(x_t.shape, pairs)
        )
        inputs = [x_t, tracing.constant(pads_1d, "int64")]
        if mode == "constant" and constant_values is not None:
            inputs.append(reshape(tracing.as_input(constant_values, x_dtype), ()))
        return tracing.emit(
            "Pad",
            inputs,
            tracing.ONNXKerasTensor(out_shape, x_dtype),
            mode=mode,
        )
    x_arr = _as_eager_tensor(x)
    pairs = _normalize_pad_width(pad_width, x_arr.ndim)
    kwargs = {}
    if constant_values is not None:
        kwargs["constant_values"] = np.asarray(constant_values, dtype=x_arr.dtype)
    return np.pad(x_arr, pairs, mode=mode, **kwargs)

def _mean_and_var(x, axis=None, keepdims=False):
    x_t = x if tracing.is_symbolic(x) else _as_eager_tensor(x)
    orig_dtype = standardize_dtype(x_t.dtype)
    res_dtype = dtypes.promote_to_float_dtype(orig_dtype)
    work_dtype = "float64" if res_dtype == "float64" else "float32"
    x_w = core.cast(x_t, work_dtype) if orig_dtype != work_dtype else x_t
    mean_keep = mean(x_w, axis=axis, keepdims=True)
    diff = subtract(x_w, mean_keep)
    var_out = mean(multiply(diff, diff), axis=axis, keepdims=keepdims)
    mean_out = mean_keep if keepdims else squeeze(mean_keep, axis=axis)
    return mean_out, var_out, res_dtype, work_dtype

def var(x, axis=None, keepdims=False):
    _, v, res_dtype, work_dtype = _mean_and_var(x, axis=axis, keepdims=keepdims)
    return core.cast(v, res_dtype) if res_dtype != work_dtype else v

def std(x, axis=None, keepdims=False):
    return sqrt(var(x, axis=axis, keepdims=keepdims))


def _arg_extreme(numpy_fn, onnx_op, x, axis=None, keepdims=False):
    if tracing.is_symbolic(x):
        if x.ndim == 0:
            return tracing.constant(0, "int32")
        x_dt = standardize_dtype(x.dtype)
        if x_dt == "bool":
            x_in = core.cast(x, "uint8")
        elif "float" in x_dt:
            work_dt = "float32" if x_dt in ("float16", "bfloat16") else x_dt
            x_w = core.cast(x, work_dt) if x_dt != work_dt else x
            neg_eps = np.nextafter(
                np.array(0, dtype=work_dt), np.array(-1, dtype=work_dt)
            )
            is_neg_zero = logical_and(
                equal(x_w, tracing.constant(0, work_dt)),
                less(reciprocal(x_w), tracing.constant(0, work_dt)),
            )
            x_in = where(is_neg_zero, tracing.constant(neg_eps, work_dt), x_w)
        else:
            x_in = x
        if axis is None:
            flat = reshape(x_in, (-1,))
            idx64 = tracing.emit(
                onnx_op,
                [flat],
                tracing.ONNXKerasTensor((), "int64"),
                axis=0,
                keepdims=0,
            )
            res = core.cast(idx64, "int32")
            return reshape(res, (1,) * x_in.ndim) if keepdims else res
        ax = canonicalize_axis(int(axis), x_in.ndim)
        out_shape = (
            tuple(1 if i == ax else d for i, d in enumerate(x_in.shape))
            if keepdims
            else tuple(d for i, d in enumerate(x_in.shape) if i != ax)
        )
        idx64 = tracing.emit(
            onnx_op,
            [x_in],
            tracing.ONNXKerasTensor(out_shape, "int64"),
            axis=ax,
            keepdims=int(bool(keepdims)),
        )
        return core.cast(idx64, "int32")

    arr = _as_eager_tensor(x)
    dt = standardize_dtype(arr.dtype)
    if "float" in dt and arr.ndim > 0:
        w_dt = "float32" if dt in ("float16", "bfloat16") else dt
        arr = arr.astype(w_dt, copy=False)
        neg_zero = (arr == 0.0) & np.signbit(arr)
        neg_eps = np.nextafter(
            np.array(0, dtype=arr.dtype), np.array(-1, dtype=arr.dtype)
        )
        arr = np.where(neg_zero, neg_eps, arr)
    return np.asarray(
        numpy_fn(arr, axis=_np_axis(axis), keepdims=keepdims), dtype="int32"
    )


def argmax(x, axis=None, keepdims=False):
    return _arg_extreme(np.argmax, "ArgMax", x, axis=axis, keepdims=keepdims)


def argmin(x, axis=None, keepdims=False):
    return _arg_extreme(np.argmin, "ArgMin", x, axis=axis, keepdims=keepdims)


def cumsum(x, axis=None, dtype=None):
    if tracing.is_symbolic(x):
        out_dtype = standardize_dtype(
            dtypes.result_type(dtype or x.dtype)
        )
        if out_dtype == "bool":
            out_dtype = "int32"
        x_in = core.cast(x, out_dtype) if standardize_dtype(x.dtype) != out_dtype else x
        if axis is None:
            src = reshape(x_in, (-1,))
            ax = 0
        else:
            src = x_in
            ax = canonicalize_axis(int(axis), x_in.ndim)
        return tracing.emit(
            "CumSum",
            [src, tracing.constant([ax], "int64")],
            tracing.ONNXKerasTensor(src.shape, out_dtype),
        )
    arr = _as_eager_tensor(x)
    out_dtype = standardize_dtype(dtypes.result_type(dtype or arr.dtype))
    if out_dtype == "bool":
        out_dtype = "int32"
    return np.asarray(np.cumsum(arr, axis=_np_axis(axis), dtype=out_dtype), dtype=out_dtype)


def cumprod(x, axis=None, dtype=None):
    if tracing.is_symbolic(x):
        out_dtype = (
            core.cap_to_32bit(x.dtype)
            if dtype is None
            else core.cap_to_32bit(dtype)
        )
        if out_dtype == "bool":
            out_dtype = "int32"
        x_in = (
            core.cast(x, out_dtype)
            if standardize_dtype(x.dtype) != out_dtype
            else x
        )
        if axis is None:
            src = reshape(x_in, (-1,))
            ax = 0
        else:
            src = x_in
            ax = canonicalize_axis(int(axis), x_in.ndim)
        src_0 = moveaxis(src, ax, 0) if ax != 0 else src
        n_static = src_0.shape[0]
        if n_static is not None and n_static <= 1:
            return src
        n_rt = (
            tracing.constant(n_static, "int64")
            if n_static is not None
            else core.shape(src_0)[0]
        )
        tail_dims = [
            src_0.shape[i]
            if src_0.shape[i] is not None
            else core.shape(src_0)[i]
            for i in range(1, src_0.ndim)
        ]
        acc_init = ones([1, *tail_dims], dtype=out_dtype)
        buf_init = ones_like(src_0, dtype=out_dtype)
        if n_static is not None:
            trip_count = tracing.constant(builtins.max(0, n_static), "int64")
            c0 = tracing.constant(n_static > 0, "bool")
        else:
            trip_count = maximum(tracing.constant(0, "int64"), n_rt)
            c0 = greater(trip_count, tracing.constant(0, "int64"))
        zeros_tail = [0] * (src_0.ndim - 1)
        elem_spec = tracing.ONNXKerasTensor((1, *src_0.shape[1:]), out_dtype)

        def _step(iter_ph, cond_ph, state):
            acc_cur, buf_cur = state
            elem = tracing.emit_slice(
                src_0,
                [iter_ph],
                [add(iter_ph, tracing.constant(1, "int64"))],
                [0],
                elem_spec,
            )
            acc_next = multiply(acc_cur, elem)
            buf_next = core.slice_update(
                buf_cur, [iter_ph, *zeros_tail], acc_next
            )
            return cond_ph, (acc_next, buf_next)

        _, out_0 = core._emit_loop(
            trip_count, c0, (acc_init, buf_init), _step, "cumprod_body"
        )
        out_0.shape = src_0.shape
        return moveaxis(out_0, 0, ax) if ax != 0 else out_0

    arr = _as_eager_tensor(x)
    out_dtype = (
        core.cap_to_32bit(arr.dtype)
        if dtype is None
        else core.cap_to_32bit(dtype)
    )
    if out_dtype == "bool":
        out_dtype = "int32"
    exec_dt = "float32" if out_dtype == "bfloat16" else out_dtype
    return np.asarray(
        np.cumprod(arr.astype(exec_dt, copy=False), axis=_np_axis(axis), dtype=exec_dt),
        dtype=tracing.to_numpy_dtype(out_dtype),
    )


def divide_no_nan(x1, x2):
    if tracing.any_symbolic(x1, x2):
        dt = _promote(x1, x2, force_float=True)
        x1_f = tracing.as_input(x1, dt)
        x2_f = tracing.as_input(x2, dt)
        zero = tracing.constant(0, dt)
        safe_den = where(equal(x2_f, zero), tracing.constant(1, dt), x2_f)
        quot = divide(x1_f, safe_den)
        return where(equal(x2_f, zero), zeros_like(quot), quot)
    x1_t = _as_eager_tensor(x1)
    x2_t = _as_eager_tensor(x2)
    dt = _promote(x1_t, x2_t, force_float=True)
    a = np.asarray(x1_t, dtype=dt)
    b = np.asarray(x2_t, dtype=dt)
    b_zero = b == 0
    safe_b = np.where(b_zero, np.ones_like(b), b)
    return np.asarray(np.where(b_zero, 0, a / safe_b), dtype=dt)


def flip(x, axis=None):
    if tracing.is_symbolic(x):
        if x.ndim == 0:
            return x
        if axis is None:
            axes = list(range(x.ndim))
        elif isinstance(axis, (tuple, list)):
            axes = [canonicalize_axis(int(a), x.ndim) for a in axis]
        else:
            axes = [canonicalize_axis(int(axis), x.ndim)]
        if not axes:
            return x
        cur = x
        # Apply one axis at a time in case duplicate axes were passed.
        for ax in axes:
            cur = tracing.emit_slice(
                cur, [None], [None], [ax], cur, steps=[-1]
            )
        return cur
    return np.flip(_as_eager_tensor(x), axis=_np_axis(axis))


def floor(x):
    if tracing.is_symbolic(x):
        dt = standardize_dtype(x.dtype)
        if "float" in dt:
            return tracing.emit("Floor", [x], x)
        out_dt = _promote(x, force_float=True, int64_to_floatx=True)
        x_f = tracing.as_input(x, out_dt)
        return tracing.emit("Floor", [x_f], x_f)
    arr = _as_eager_tensor(x)
    dt = standardize_dtype(arr.dtype)
    if "float" not in dt:
        dt = _promote(arr, force_float=True, int64_to_floatx=True)
        arr = arr.astype(dt)
    return np.asarray(np.floor(arr), dtype=dt)


def ceil(x):
    if tracing.is_symbolic(x):
        dt = standardize_dtype(x.dtype)
        if "float" in dt:
            return tracing.emit("Ceil", [x], x)
        out_dt = _promote(x, force_float=True, int64_to_floatx=True)
        x_f = tracing.as_input(x, out_dt)
        return tracing.emit("Ceil", [x_f], x_f)
    arr = _as_eager_tensor(x)
    dt = standardize_dtype(arr.dtype)
    if "float" not in dt:
        dt = _promote(arr, force_float=True, int64_to_floatx=True)
        arr = arr.astype(dt)
    return np.asarray(np.ceil(arr), dtype=dt)


def round(x, decimals=0):
    decimals = int(decimals)
    if tracing.is_symbolic(x):
        dt = standardize_dtype(x.dtype)
        if "float" not in dt:
            if decimals >= 0:
                return core.cast(x, "int32") if dt == "bool" else x
            scale = float(10 ** (-decimals))
            f_dt = _promote(x, force_float=True, int64_to_floatx=True)
            rounded = tracing.emit(
                "Round",
                [divide(tracing.as_input(x, f_dt), scale)],
                tracing.ONNXKerasTensor(x.shape, f_dt),
            )
            return core.cast(multiply(rounded, scale), dt)
        if decimals == 0:
            return tracing.emit("Round", [x], x)
        scale = float(10**decimals)
        scaled = multiply(x, scale)
        return divide(tracing.emit("Round", [scaled], scaled), scale)
    arr = _as_eager_tensor(x)
    if arr.dtype == np.bool_:
        arr = arr.astype("int32")
    return np.asarray(np.round(arr, decimals=decimals), dtype=arr.dtype)


def isnan(x):
    if tracing.is_symbolic(x):
        dt = standardize_dtype(x.dtype)
        spec = tracing.ONNXKerasTensor(x.shape, "bool")
        if "float" not in dt:
            return full_like(x, False, dtype="bool")
        return tracing.emit("IsNaN", [x], spec)
    return np.isnan(_as_eager_tensor(x))


def isinf(x):
    if tracing.is_symbolic(x):
        dt = standardize_dtype(x.dtype)
        spec = tracing.ONNXKerasTensor(x.shape, "bool")
        if "float" not in dt:
            return full_like(x, False, dtype="bool")
        x_in = (
            tracing.as_input(x, "float32")
            if dt in ("float16", "bfloat16")
            else x
        )
        return tracing.emit("IsInf", [x_in], spec)
    return np.isinf(_as_eager_tensor(x))


def isfinite(x):
    if tracing.is_symbolic(x):
        dt = standardize_dtype(x.dtype)
        if "float" not in dt:
            return full_like(x, True, dtype="bool")
        return logical_not(logical_or(isnan(x), isinf(x)))
    return np.isfinite(_as_eager_tensor(x))


def eye(N, M=None, k=0, dtype=None):
    dt = tracing.to_numpy_dtype(core.cap_to_32bit(dtype or floatx()))
    return np.eye(int(N), None if M is None else int(M), k=int(k), dtype=dt)


def identity(n, dtype=None):
    dt = tracing.to_numpy_dtype(core.cap_to_32bit(dtype or floatx()))
    return np.identity(int(n), dtype=dt)


def diag(x, k=0):
    k = int(k)
    if tracing.is_symbolic(x):
        if x.ndim == 1:
            n = x.shape[0]
            if n is None:
                raise NotImplementedError(
                    "Symbolic `diag` on a 1-D tensor with unknown length is "
                    "not implemented for the onnxruntime backend."
                )
            size = n + builtins.abs(k)
            mask = np.eye(size, k=k, dtype=bool)
            idx = np.zeros((size, size), dtype="int64")
            rows, cols = np.where(mask)
            idx[rows, cols] = np.arange(n, dtype="int64")
            gathered = tracing.emit(
                "Gather",
                [x, tracing.constant(idx, "int64")],
                tracing.ONNXKerasTensor((size, size), x.dtype),
                axis=0,
            )
            return where(
                tracing.constant(mask, "bool"), gathered, zeros_like(gathered)
            )
        if x.ndim == 2:
            r, c = x.shape
            if r is None or c is None:
                raise NotImplementedError(
                    "Symbolic `diag` on a 2-D tensor with dynamic shape is "
                    "not implemented for the onnxruntime backend."
                )
            rows, cols = np.where(np.eye(r, c, k=k, dtype=bool))
            flat_idx = (rows * c + cols).astype("int64")
            flat_x = reshape(x, (r * c,))
            return tracing.emit(
                "Gather",
                [flat_x, tracing.constant(flat_idx, "int64")],
                tracing.ONNXKerasTensor((len(flat_idx),), x.dtype),
                axis=0,
            )
        raise ValueError(
            f"`diag` requires a 1-D or 2-D input, got shape {x.shape}."
        )
    return np.diag(_as_eager_tensor(x), k=k)


amax = max
amin = min


def floor_divide(x1, x2):
    dt = _promote(x1, x2)
    if dt == "bool":
        dt = "int32"
    if tracing.any_symbolic(x1, x2):
        a = tracing.as_input(x1, dt)
        b = tracing.as_input(x2, dt)
        spec = tracing.keras_spec("numpy", "FloorDivide", a, b)
        out_spec = tracing.ONNXKerasTensor(spec.shape, dt)
        if "float" in dt:
            q = tracing.emit("Div", [a, b], out_spec)
            return tracing.emit("Floor", [q], out_spec)
        if dt.startswith("uint"):
            return tracing.emit("Div", [a, b], out_spec)
        # Signed integer floor division: ONNX `Div` truncates toward zero,
        # whereas Python/Keras `floor_divide` rounds toward -infinity.
        trunc_q = tracing.emit("Div", [a, b], out_spec)
        rem = subtract(a, multiply(trunc_q, b))
        zero = tracing.constant(0, dt)
        diff_sign = not_equal(less(a, zero), less(b, zero))
        needs_adj = logical_and(not_equal(rem, zero), diff_sign)
        return where(needs_adj, subtract(trunc_q, tracing.constant(1, dt)), trunc_q)
    return np.floor_divide(
        np.asarray(_as_eager_tensor(x1), dtype=dt),
        np.asarray(_as_eager_tensor(x2), dtype=dt),
    )


def mod(x1, x2):
    dt = _promote(x1, x2)
    if dt == "bool":
        dt = "int32"
    if tracing.any_symbolic(x1, x2):
        a = tracing.as_input(x1, dt)
        b = tracing.as_input(x2, dt)
        return subtract(a, multiply(floor_divide(a, b), b))
    return np.mod(
        np.asarray(_as_eager_tensor(x1), dtype=dt),
        np.asarray(_as_eager_tensor(x2), dtype=dt),
    )


remainder = mod


def count_nonzero(x, axis=None):
    if tracing.is_symbolic(x):
        nz = core.cast(not_equal(x, tracing.constant(0, x.dtype)), "int32")
        return sum(nz, axis=axis, keepdims=False)
    return np.asarray(
        np.count_nonzero(_as_eager_tensor(x), axis=_np_axis(axis)),
        dtype="int32",
    )


def _float_finfo(dt):
    if dt == "bfloat16":
        import ml_dtypes

        return ml_dtypes.finfo(ml_dtypes.bfloat16)
    return np.finfo(dt)


def nan_to_num(x, nan=0.0, posinf=None, neginf=None):
    if tracing.is_symbolic(x):
        dt = standardize_dtype(x.dtype)
        if dt == "bool":
            return core.cast(x, "int32")
        if "float" not in dt:
            return x
        finfo = _float_finfo(dt)
        p_val = float(finfo.max if posinf is None else posinf)
        n_val = float(finfo.min if neginf is None else neginf)
        out = where(isnan(x), tracing.constant(nan, dt), x)
        pos_inf = logical_and(isinf(x), greater(x, tracing.constant(0, dt)))
        neg_inf = logical_and(isinf(x), less(x, tracing.constant(0, dt)))
        out = where(pos_inf, tracing.constant(p_val, dt), out)
        return where(neg_inf, tracing.constant(n_val, dt), out)
    arr = _as_eager_tensor(x)
    if arr.dtype == np.bool_:
        arr = arr.astype("int32")
    dt = standardize_dtype(arr.dtype)
    if dt == "bfloat16":
        finfo = _float_finfo("bfloat16")
        p_val = finfo.max if posinf is None else np.asarray(posinf, dtype=arr.dtype)
        n_val = finfo.min if neginf is None else np.asarray(neginf, dtype=arr.dtype)
        nan_val = np.asarray(nan, dtype=arr.dtype)
        out = np.where(np.isnan(arr), nan_val, arr)
        out = np.where(np.isposinf(arr), p_val, out)
        return np.where(np.isneginf(arr), n_val, out)
    return np.nan_to_num(arr, nan=nan, posinf=posinf, neginf=neginf)


def _bitwise_binary(onnx_int_op, onnx_bool_op, keras_op, np_fn, x1, x2):
    x1_t = x1 if tracing.is_symbolic(x1) else _as_eager_tensor(x1)
    x2_t = x2 if tracing.is_symbolic(x2) else _as_eager_tensor(x2)
    dt = _promote(x1_t, x2_t)
    if dt not in (
        "bool",
        "int8",
        "uint8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
    ):
        raise TypeError(f"`{keras_op}` does not support dtype {dt}.")
    if tracing.any_symbolic(x1_t, x2_t):
        a = tracing.as_input(x1_t, dt)
        b = tracing.as_input(x2_t, dt)
        spec = tracing.keras_spec("numpy", keras_op, a, b)
        out_spec = tracing.ONNXKerasTensor(spec.shape, dt)
        op = onnx_bool_op if dt == "bool" else onnx_int_op
        return tracing.emit(op, [a, b], out_spec)
    return np_fn(np.asarray(x1_t, dtype=dt), np.asarray(x2_t, dtype=dt))


def bitwise_and(x1, x2):
    return _bitwise_binary(
        "BitwiseAnd", "And", "BitwiseAnd", np.bitwise_and, x1, x2
    )


def bitwise_or(x1, x2):
    return _bitwise_binary(
        "BitwiseOr", "Or", "BitwiseOr", np.bitwise_or, x1, x2
    )


def bitwise_xor(x1, x2):
    return _bitwise_binary(
        "BitwiseXor", "Xor", "BitwiseXor", np.bitwise_xor, x1, x2
    )


def bitwise_not(x):
    if tracing.is_symbolic(x):
        dt = standardize_dtype(x.dtype)
        if dt == "bool":
            return logical_not(x)
        return tracing.emit("BitwiseNot", [x], x)
    return np.bitwise_not(_as_eager_tensor(x))


invert = bitwise_not
bitwise_invert = bitwise_not


def bitwise_left_shift(x1, x2):
    x1_t = x1 if tracing.is_symbolic(x1) else _as_eager_tensor(x1)
    x2_t = x2 if tracing.is_symbolic(x2) else _as_eager_tensor(x2)
    dt = _promote(x1_t, x2_t)
    if dt == "bool":
        dt = "int32"
    if tracing.any_symbolic(x1_t, x2_t):
        u_dt = dt if dt.startswith("uint") else f"u{dt}"
        a_u = tracing.as_input(x1_t, u_dt)
        b_u = tracing.as_input(x2_t, u_dt)
        spec = tracing.keras_spec(
            "numpy",
            "BitwiseLeftShift",
            tracing.as_input(x1_t, dt),
            tracing.as_input(x2_t, dt),
        )
        shifted = tracing.emit(
            "BitShift",
            [a_u, b_u],
            tracing.ONNXKerasTensor(spec.shape, u_dt),
            direction="LEFT",
        )
        return tracing.as_input(shifted, dt)
    return np.left_shift(np.asarray(x1_t, dtype=dt), np.asarray(x2_t, dtype=dt))


left_shift = bitwise_left_shift


def bitwise_right_shift(x1, x2):
    x1_t = x1 if tracing.is_symbolic(x1) else _as_eager_tensor(x1)
    x2_t = x2 if tracing.is_symbolic(x2) else _as_eager_tensor(x2)
    dt = _promote(x1_t, x2_t)
    if dt == "bool":
        dt = "int32"
    if tracing.any_symbolic(x1_t, x2_t):
        a = tracing.as_input(x1_t, dt)
        b = tracing.as_input(x2_t, dt)
        spec = tracing.keras_spec("numpy", "BitwiseRightShift", a, b)
        if dt.startswith("uint"):
            return tracing.emit(
                "BitShift",
                [a, b],
                tracing.ONNXKerasTensor(spec.shape, dt),
                direction="RIGHT",
            )
        # Arithmetic right shift for signed integers equals floor_divide(a, 2**b).
        w_dt = "int64" if dt in ("int32", "int64") else "int32"
        denom = power(tracing.constant(2, w_dt), tracing.as_input(b, w_dt))
        return core.cast(floor_divide(tracing.as_input(a, w_dt), denom), dt)
    return np.right_shift(np.asarray(x1_t, dtype=dt), np.asarray(x2_t, dtype=dt))


right_shift = bitwise_right_shift


def take_along_axis(x, indices, axis=None):
    x_t = x if tracing.is_symbolic(x) else _as_eager_tensor(x)
    idx_t = indices if tracing.is_symbolic(indices) else _as_eager_tensor(indices)
    if tracing.any_symbolic(x_t, idx_t):
        spec = tracing.keras_spec("numpy", "TakeAlongAxis", x_t, idx_t, axis=axis)
        if axis is None:
            x_flat = reshape(x_t, (-1,))
            idx_flat = tracing.as_input(reshape(idx_t, (-1,)), "int64")
            return tracing.emit("GatherElements", [x_flat, idx_flat], spec, axis=0)
        ax = canonicalize_axis(int(axis), x_t.ndim)
        x_rt = core.shape(x_t)
        idx_rt = core.shape(idx_t)

        def _bcast_dim(i):
            dx, di = x_t.shape[i], idx_t.shape[i]
            if dx == 1:
                return idx_rt[i]
            if di == 1:
                return x_rt[i]
            if dx is not None and di is not None:
                return dx
            return where(equal(x_rt[i], 1), idx_rt[i], x_rt[i])

        target_dims = [_bcast_dim(i) for i in range(x_t.ndim)]
        x_bcast_dims = [
            x_rt[ax] if i == ax else target_dims[i] for i in range(x_t.ndim)
        ]
        idx_bcast_dims = [
            idx_rt[ax] if i == ax else target_dims[i] for i in range(x_t.ndim)
        ]
        x_b = broadcast_to(x_t, x_bcast_dims)
        idx_b = tracing.as_input(broadcast_to(idx_t, idx_bcast_dims), "int64")
        return tracing.emit("GatherElements", [x_b, idx_b], spec, axis=ax)
    return np.take_along_axis(
        np.asarray(x_t), np.asarray(idx_t, dtype="int64"), axis=axis
    )


def logical_xor(x1, x2):
    if tracing.any_symbolic(x1, x2):
        a = core.cast(x1, "bool")
        b = core.cast(x2, "bool")
        spec = tracing.keras_spec("numpy", "LogicalXor", a, b)
        return tracing.emit("Xor", [a, b], spec)
    return np.logical_xor(_as_eager_tensor(x1), _as_eager_tensor(x2))


def isclose(x1, x2, rtol=1e-5, atol=1e-8, equal_nan=False):
    if tracing.any_symbolic(x1, x2, rtol, atol):
        dt = _promote(x1, x2, force_float=True)
        a = tracing.as_input(x1, dt)
        b = tracing.as_input(x2, dt)
        tol = add(
            tracing.as_input(atol, dt),
            multiply(tracing.as_input(rtol, dt), abs(b)),
        )
        finite_close = less_equal(abs(subtract(a, b)), tol)
        same_inf = logical_and(logical_and(isinf(a), isinf(b)), equal(a, b))
        res = logical_or(finite_close, same_inf)
        if equal_nan:
            res = logical_or(res, logical_and(isnan(a), isnan(b)))
        return res
    x1_t = _as_eager_tensor(x1)
    x2_t = _as_eager_tensor(x2)
    dt = _promote(x1_t, x2_t, force_float=True)
    return np.isclose(
        np.asarray(x1_t, dtype=dt),
        np.asarray(x2_t, dtype=dt),
        rtol=rtol,
        atol=atol,
        equal_nan=equal_nan,
    )


def swapaxes(x, axis1, axis2):
    if tracing.is_symbolic(x):
        a1 = canonicalize_axis(int(axis1), x.ndim)
        a2 = canonicalize_axis(int(axis2), x.ndim)
        perm = list(range(x.ndim))
        perm[a1], perm[a2] = perm[a2], perm[a1]
        return transpose(x, perm)
    return np.swapaxes(_as_eager_tensor(x), axis1, axis2)


def ravel(x):
    return reshape(x, (-1,))


def copy(x):
    if tracing.is_symbolic(x):
        return tracing.emit("Identity", [x], x)
    return np.copy(_as_eager_tensor(x))


def _atleast_2d_single(t):
    if t.ndim == 0:
        return reshape(t, (1, 1))
    if t.ndim == 1:
        return expand_dims(t, 0)
    return t


def _atleast_3d_single(t):
    if t.ndim == 0:
        return reshape(t, (1, 1, 1))
    if t.ndim == 1:
        return reshape(t, (1, -1, 1))
    if t.ndim == 2:
        return expand_dims(t, -1)
    return t


def vstack(xs):
    xs = _as_tensors(xs)
    return concatenate([_atleast_2d_single(t) for t in xs], axis=0)


def hstack(xs):
    xs = _as_tensors(xs)
    if all(t.ndim <= 1 for t in xs):
        return concatenate(
            [reshape(t, (1,)) if t.ndim == 0 else t for t in xs], axis=0
        )
    return concatenate([_atleast_2d_single(t) for t in xs], axis=1)


def dstack(xs):
    xs = _as_tensors(xs)
    return concatenate([_atleast_3d_single(t) for t in xs], axis=2)


def column_stack(xs):
    xs = _as_tensors(xs)
    cols = []
    for t in xs:
        if t.ndim == 0:
            cols.append(reshape(t, (1, 1)))
        elif t.ndim == 1:
            cols.append(expand_dims(t, 1))
        else:
            cols.append(t)
    return concatenate(cols, axis=1)


def outer(x1, x2):
    a = ravel(x1 if tracing.is_symbolic(x1) else _as_eager_tensor(x1))
    b = ravel(x2 if tracing.is_symbolic(x2) else _as_eager_tensor(x2))
    return multiply(expand_dims(a, 1), expand_dims(b, 0))


def inner(x1, x2):
    x1_t = x1 if tracing.is_symbolic(x1) else _as_eager_tensor(x1)
    x2_t = x2 if tracing.is_symbolic(x2) else _as_eager_tensor(x2)
    if x1_t.ndim == 0 or x2_t.ndim == 0:
        return multiply(x1_t, x2_t)
    return tensordot(x1_t, x2_t, axes=([-1], [-1]))


def vdot(x1, x2):
    a = ravel(x1 if tracing.is_symbolic(x1) else _as_eager_tensor(x1))
    b = ravel(x2 if tracing.is_symbolic(x2) else _as_eager_tensor(x2))
    return dot(a, b)


def array(x, dtype=None):
    if tracing.is_symbolic(x):
        return x if dtype is None else core.cast(x, dtype)
    if isinstance(x, (list, tuple)) and tracing.any_symbolic(x):
        return stack(x, axis=0) if dtype is None else core.cast(stack(x, axis=0), dtype)
    return core.convert_to_tensor(x, dtype=dtype)


def ndim(x):
    if tracing.is_symbolic(x):
        return x.ndim
    return int(np.ndim(_as_eager_tensor(x)))


def size(x):
    if tracing.is_symbolic(x):
        if x.ndim == 0:
            return tracing.constant(1, "int32")
        dims = core.shape(x)
        if builtins.all(isinstance(d, int) for d in dims):
            total = 1
            for d in dims:
                total *= d
            return total
        return prod(stack([tracing.as_input(d, "int32") for d in dims], axis=0))
    return int(np.size(_as_eager_tensor(x)))


def vsplit(x, indices_or_sections):
    x_t = x if tracing.is_symbolic(x) else _as_eager_tensor(x)
    if x_t.ndim < 2:
        raise ValueError("`vsplit` only works on arrays of 2 or more dimensions.")
    return split(x_t, indices_or_sections, axis=0)


def hsplit(x, indices_or_sections):
    x_t = x if tracing.is_symbolic(x) else _as_eager_tensor(x)
    if x_t.ndim == 0:
        raise ValueError("`hsplit` only works on arrays of 1 or more dimensions.")
    return split(x_t, indices_or_sections, axis=0 if x_t.ndim == 1 else 1)


def dsplit(x, indices_or_sections):
    x_t = x if tracing.is_symbolic(x) else _as_eager_tensor(x)
    if x_t.ndim < 3:
        raise ValueError("`dsplit` only works on arrays of 3 or more dimensions.")
    return split(x_t, indices_or_sections, axis=2)


def sort(x, axis=-1):
    if tracing.is_symbolic(x):
        if axis is None:
            src = reshape(x, (-1,))
            ax = 0
        else:
            src = x
            ax = canonicalize_axis(int(axis), x.ndim)
        k = core.shape(src)[ax]
        k_1d = tracing.as_int64_1d(k)
        val_spec = tracing.ONNXKerasTensor(src.shape, src.dtype)
        idx_spec = tracing.ONNXKerasTensor(src.shape, "int64")
        values, _ = tracing.emit_multi(
            "TopK",
            [src, k_1d],
            [val_spec, idx_spec],
            axis=ax,
            largest=0,
            sorted=1,
        )
        return values
    arr = _as_eager_tensor(x)
    return np.sort(arr, axis=axis)


def argsort(x, axis=-1):
    if tracing.is_symbolic(x):
        if axis is None:
            src = reshape(x, (-1,))
            ax = 0
        else:
            src = x
            ax = canonicalize_axis(int(axis), x.ndim)
        k = core.shape(src)[ax]
        k_1d = tracing.as_int64_1d(k)
        val_spec = tracing.ONNXKerasTensor(src.shape, src.dtype)
        idx_spec = tracing.ONNXKerasTensor(src.shape, "int64")
        _, indices = tracing.emit_multi(
            "TopK",
            [src, k_1d],
            [val_spec, idx_spec],
            axis=ax,
            largest=0,
            sorted=1,
        )
        return core.cast(indices, "int32")
    arr = _as_eager_tensor(x)
    return np.argsort(arr, axis=axis, kind="stable").astype("int32")


def log10(x):
    if tracing.is_symbolic(x):
        lx = log(x)
        return divide(lx, tracing.constant(np.log(10.0), lx.dtype))
    arr = _as_eager_tensor(x)
    dt = _promote(arr, force_float=True, int64_to_floatx=True)
    exec_dt = "float32" if dt == "bfloat16" else dt
    return np.log10(arr.astype(exec_dt)).astype(dt)


def log2(x):
    if tracing.is_symbolic(x):
        lx = log(x)
        return divide(lx, tracing.constant(np.log(2.0), lx.dtype))
    arr = _as_eager_tensor(x)
    dt = _promote(arr, force_float=True, int64_to_floatx=True)
    exec_dt = "float32" if dt == "bfloat16" else dt
    return np.log2(arr.astype(exec_dt)).astype(dt)


def log1p(x):
    if tracing.is_symbolic(x):
        dt = _promote(x, force_float=True, int64_to_floatx=True)
        return log(add(tracing.as_input(x, dt), tracing.constant(1.0, dt)))
    arr = _as_eager_tensor(x)
    dt = _promote(arr, force_float=True, int64_to_floatx=True)
    exec_dt = "float32" if dt == "bfloat16" else dt
    return np.log1p(arr.astype(exec_dt)).astype(dt)


def expm1(x):
    if tracing.is_symbolic(x):
        ex = exp(x)
        return subtract(ex, tracing.constant(1.0, ex.dtype))
    arr = _as_eager_tensor(x)
    dt = _promote(arr, force_float=True, int64_to_floatx=True)
    exec_dt = "float32" if dt == "bfloat16" else dt
    return np.expm1(arr.astype(exec_dt)).astype(dt)


def _resolve_space_dtype(start, stop, dtype):
    if dtype is not None:
        return core.cap_to_32bit(dtype)
    return standardize_dtype(
        dtypes.result_type(
            getattr(start, "dtype", type(start)),
            getattr(stop, "dtype", type(stop)),
            float,
        )
    )


def linspace(
    start, stop, num=50, endpoint=True, retstep=False, dtype=None, axis=0
):
    num = int(num)
    if num < 0:
        raise ValueError(f"Number of samples, `num`, must be non-negative: {num}")
    out_dt = _resolve_space_dtype(start, stop, dtype)
    if tracing.any_symbolic(start, stop):
        f_dt = out_dt if "float" in out_dt and out_dt != "bfloat16" else "float32"
        s0 = tracing.as_input(start, f_dt)
        s1 = tracing.as_input(stop, f_dt)
        s0_b = add(s0, zeros_like(s1, dtype=f_dt))
        s1_b = add(s1, zeros_like(s0, dtype=f_dt))
        ax = canonicalize_axis(int(axis), s0_b.ndim + 1)
        if num == 0:
            step = full_like(s0_b, np.nan, dtype=f_dt)
            rt_dims = list(core.shape(s0_b))
            empty_shape = rt_dims[:ax] + [0] + rt_dims[ax:]
            empty_vals = zeros(empty_shape, dtype=f_dt)
            if not tracing.is_symbolic(empty_vals):
                empty_vals = tracing.emit(
                    "Identity",
                    [empty_vals],
                    tracing.ONNXKerasTensor(empty_vals.shape, f_dt),
                )
            res = core.cast(empty_vals, out_dt)
            return (res, core.cast(step, out_dt)) if retstep else res
        if num == 1:
            step = full_like(s0_b, np.nan, dtype=f_dt)
            res = core.cast(expand_dims(s0_b, ax), out_dt)
            return (res, core.cast(step, out_dt)) if retstep else res
        denom = float(num - 1 if endpoint else num)
        step = divide(subtract(s1_b, s0_b), tracing.constant(denom, f_dt))
        steps_vec = np.arange(num, dtype=f_dt).reshape(
            [1] * ax + [num] + [1] * (s0_b.ndim - ax)
        )
        vals = add(expand_dims(s0_b, ax), multiply(expand_dims(step, ax), steps_vec))
        res = core.cast(vals, out_dt)
        return (res, core.cast(step, out_dt)) if retstep else res

    exec_dt = "float32" if out_dt == "bfloat16" else out_dt
    s0_np = np.asarray(start, dtype="float32" if getattr(start, "dtype", None) is not None and standardize_dtype(start.dtype) == "bfloat16" else None)
    s1_np = np.asarray(stop, dtype="float32" if getattr(stop, "dtype", None) is not None and standardize_dtype(stop.dtype) == "bfloat16" else None)
    if retstep:
        vals, step = np.linspace(
            s0_np,
            s1_np,
            num=num,
            endpoint=endpoint,
            retstep=True,
            dtype=exec_dt,
            axis=axis,
        )
        return vals.astype(out_dt), np.asarray(step, dtype=exec_dt).astype(out_dt)
    return np.linspace(
        s0_np,
        s1_np,
        num=num,
        endpoint=endpoint,
        retstep=False,
        dtype=exec_dt,
        axis=axis,
    ).astype(out_dt)


def logspace(start, stop, num=50, endpoint=True, base=10, dtype=None, axis=0):
    out_dt = _resolve_space_dtype(start, stop, dtype)
    if tracing.any_symbolic(start, stop, base):
        f_dt = out_dt if "float" in out_dt and out_dt != "bfloat16" else "float32"
        s0 = tracing.as_input(start, f_dt)
        s1 = tracing.as_input(stop, f_dt)
        b_in = tracing.as_input(base, f_dt)
        z = add(
            add(zeros_like(s0, dtype=f_dt), zeros_like(s1, dtype=f_dt)),
            zeros_like(b_in, dtype=f_dt),
        )
        exps = linspace(
            add(s0, z),
            add(s1, z),
            num=num,
            endpoint=endpoint,
            retstep=False,
            dtype=f_dt,
            axis=axis,
        )
        ax = canonicalize_axis(int(axis), exps.ndim)
        b_exp = (
            expand_dims(add(b_in, z), ax)
            if b_in.ndim > 0 or z.ndim > 0
            else b_in
        )
        return core.cast(power(b_exp, exps), out_dt)
    exec_dt = "float32" if out_dt == "bfloat16" else out_dt
    s0_np = np.asarray(start, dtype="float32" if getattr(start, "dtype", None) is not None and standardize_dtype(start.dtype) == "bfloat16" else None)
    s1_np = np.asarray(stop, dtype="float32" if getattr(stop, "dtype", None) is not None and standardize_dtype(stop.dtype) == "bfloat16" else None)
    b_np = np.asarray(base, dtype="float32" if getattr(base, "dtype", None) is not None and standardize_dtype(base.dtype) == "bfloat16" else None)
    return np.logspace(
        s0_np,
        s1_np,
        num=int(num),
        endpoint=endpoint,
        base=b_np,
        dtype=exec_dt,
        axis=axis,
    ).astype(out_dt)


def geomspace(start, stop, num=50, endpoint=True, dtype=None, axis=0):
    out_dt = _resolve_space_dtype(start, stop, dtype)
    if tracing.any_symbolic(start, stop):
        f_dt = out_dt if "float" in out_dt and out_dt != "bfloat16" else "float32"
        s0 = tracing.as_input(start, f_dt)
        s1 = tracing.as_input(stop, f_dt)
        s0_b = add(s0, zeros_like(s1, dtype=f_dt))
        s1_b = add(s1, zeros_like(s0, dtype=f_dt))
        out_sign = sign(s0_b)
        exps = linspace(
            log10(abs(s0_b)),
            log10(abs(s1_b)),
            num=num,
            endpoint=endpoint,
            retstep=False,
            dtype=f_dt,
            axis=axis,
        )
        ax = canonicalize_axis(int(axis), exps.ndim)
        signed = multiply(
            expand_dims(out_sign, ax), power(tracing.constant(10.0, f_dt), exps)
        )
        return core.cast(signed, out_dt)
    exec_dt = "float32" if out_dt == "bfloat16" else out_dt
    s0_np = np.asarray(start, dtype="float32" if getattr(start, "dtype", None) is not None and standardize_dtype(start.dtype) == "bfloat16" else None)
    s1_np = np.asarray(stop, dtype="float32" if getattr(stop, "dtype", None) is not None and standardize_dtype(stop.dtype) == "bfloat16" else None)
    return np.geomspace(
        s0_np,
        s1_np,
        num=int(num),
        endpoint=endpoint,
        dtype=exec_dt,
        axis=axis,
    ).astype(out_dt)


def slogdet(x):
    from . import linalg as linalg_ops

    return linalg_ops.slogdet(x)


def conjugate(x):
    return copy(x)


conj = conjugate


def real(x):
    return copy(x)


def imag(x):
    x_t = x if tracing.is_symbolic(x) else _as_eager_tensor(x)
    return zeros_like(x_t)


def isreal(x):
    x_t = x if tracing.is_symbolic(x) else _as_eager_tensor(x)
    return full_like(x_t, True, dtype="bool")


def isposinf(x):
    if tracing.is_symbolic(x):
        dt = standardize_dtype(x.dtype)
        if "float" not in dt:
            return full_like(x, False, dtype="bool")
        return logical_and(isinf(x), greater(x, tracing.constant(0, dt)))
    return np.asarray(np.isposinf(_as_eager_tensor(x)), dtype=bool)


def isneginf(x):
    if tracing.is_symbolic(x):
        dt = standardize_dtype(x.dtype)
        if "float" not in dt:
            return full_like(x, False, dtype="bool")
        return logical_and(isinf(x), less(x, tracing.constant(0, dt)))
    return np.asarray(np.isneginf(_as_eager_tensor(x)), dtype=bool)


def trunc(x):
    if tracing.is_symbolic(x):
        dt = standardize_dtype(x.dtype)
        if "float" not in dt:
            return tracing.emit(
                "Identity", [x], tracing.ONNXKerasTensor(x.shape, dt)
            )
        return where(less(x, tracing.constant(0, dt)), ceil(x), floor(x))
    arr = _as_eager_tensor(x)
    dt = standardize_dtype(arr.dtype)
    if "float" not in dt:
        return np.array(arr, copy=True)
    w_dt = "float32" if dt == "bfloat16" else dt
    return np.trunc(arr.astype(w_dt, copy=False)).astype(
        tracing.to_numpy_dtype(dt)
    )


def signbit(x):
    if tracing.is_symbolic(x):
        dt = standardize_dtype(x.dtype)
        if dt == "bool" or dt.startswith("uint"):
            return full_like(x, False, dtype="bool")
        if "int" in dt:
            return less(x, tracing.constant(0, dt))
        w_dt = "float32" if dt in ("float16", "bfloat16") else dt
        x_w = core.cast(x, w_dt) if dt != w_dt else x
        zero = tracing.constant(0.0, w_dt)
        return logical_or(
            less(x_w, zero),
            logical_and(equal(x_w, zero), less(reciprocal(x_w), zero)),
        )
    arr = _as_eager_tensor(x)
    if arr.dtype == np.bool_ or standardize_dtype(arr.dtype).startswith("uint"):
        return np.zeros(arr.shape, dtype=bool)
    return np.asarray(np.signbit(arr), dtype=bool)


def _safe_trig_unary(onnx_op, np_fn, x):
    if tracing.is_symbolic(x):
        dt = _promote(x, force_float=True)
        spec = tracing.ONNXKerasTensor(x.shape, dt)
        return tracing.emit(onnx_op, [tracing.as_input(x, dt)], spec)
    arr = _as_eager_tensor(x)
    dt = _promote(arr, force_float=True)
    w_dt = "float32" if dt in ("float16", "bfloat16") else dt
    return np_fn(arr.astype(w_dt, copy=False)).astype(
        tracing.to_numpy_dtype(dt)
    )


def arctan(x):
    return _safe_trig_unary("Atan", np.arctan, x)


def tan(x):
    return _safe_trig_unary("Tan", np.tan, x)


def sinh(x):
    return _safe_trig_unary("Sinh", np.sinh, x)


def cosh(x):
    return _safe_trig_unary("Cosh", np.cosh, x)


def arcsin(x):
    return _safe_trig_unary("Asin", np.arcsin, x)


def arccos(x):
    return _safe_trig_unary("Acos", np.arccos, x)


def arcsinh(x):
    return _safe_trig_unary("Asinh", np.arcsinh, x)


def arccosh(x):
    return _safe_trig_unary("Acosh", np.arccosh, x)


def arctanh(x):
    return _safe_trig_unary("Atanh", np.arctanh, x)


def arctan2(x1, x2):
    if tracing.any_symbolic(x1, x2):
        dt = _promote(x1, x2, force_float=True)
        w_dt = "float32" if dt in ("float16", "bfloat16") else dt
        y0 = tracing.as_input(x1, w_dt)
        x0 = tracing.as_input(x2, w_dt)
        y_f, x_f = broadcast_arrays(y0, x0)
        zero = tracing.constant(0.0, w_dt)
        pi_c = tracing.constant(float(np.pi), w_dt)
        half_pi = tracing.constant(float(np.pi / 2.0), w_dt)
        q_pi = tracing.constant(float(np.pi / 4.0), w_dt)
        three_q_pi = tracing.constant(float(3.0 * np.pi / 4.0), w_dt)

        safe_x = where(equal(x_f, zero), tracing.constant(1.0, w_dt), x_f)
        base = arctan(divide(y_f, safe_x))
        y_neg = signbit(y_f)
        x_neg = signbit(x_f)

        out = where(
            greater(x_f, zero),
            base,
            where(
                less(x_f, zero),
                where(y_neg, subtract(base, pi_c), add(base, pi_c)),
                where(
                    greater(y_f, zero),
                    half_pi,
                    where(
                        less(y_f, zero),
                        negative(half_pi),
                        where(
                            x_neg,
                            where(y_neg, negative(pi_c), pi_c),
                            where(
                                y_neg,
                                tracing.constant(-0.0, w_dt),
                                zero,
                            ),
                        ),
                    ),
                ),
            ),
        )
        both_inf = logical_and(isinf(y_f), isinf(x_f))
        inf_angle = where(
            greater(x_f, zero),
            where(y_neg, negative(q_pi), q_pi),
            where(y_neg, negative(three_q_pi), three_q_pi),
        )
        out = where(both_inf, inf_angle, out)
        any_nan = logical_or(isnan(y_f), isnan(x_f))
        out = where(any_nan, tracing.constant(np.nan, w_dt), out)
        return out if w_dt == dt else core.cast(out, dt)

    y_arr = _as_eager_tensor(x1)
    x_arr = _as_eager_tensor(x2)
    dt = _promote(y_arr, x_arr, force_float=True)
    w_dt = "float32" if dt in ("float16", "bfloat16") else dt
    return np.arctan2(
        np.asarray(y_arr, dtype=w_dt), np.asarray(x_arr, dtype=w_dt)
    ).astype(tracing.to_numpy_dtype(dt))


def array_split(x, indices_or_sections, axis=0):
    if tracing.is_symbolic(x):
        if np.ndim(indices_or_sections) > 0:
            return split(x, indices_or_sections, axis=axis)
        sections = int(indices_or_sections)
        if sections <= 0:
            raise ValueError("number sections must be larger than 0.")
        ax = canonicalize_axis(int(axis), x.ndim)
        n_static = x.shape[ax]
        if n_static is not None:
            q, r = divmod(n_static, sections)
            sizes = [q + 1] * r + [q] * (sections - r)
            parts = []
            cur = 0
            for sz in sizes:
                shape = list(x.shape)
                shape[ax] = sz
                parts.append(
                    tracing.emit_slice(
                        x,
                        [cur],
                        [cur + sz],
                        [ax],
                        tracing.ONNXKerasTensor(shape, x.dtype),
                    )
                )
                cur += sz
            return parts
        dim = core.shape(x)[ax]
        sec_c = tracing.constant(sections, "int64")
        q = floor_divide(dim, sec_c)
        r = mod(dim, sec_c)
        parts = []
        for i in range(sections):
            i_c = tracing.constant(i, "int64")
            start_i = add(multiply(i_c, q), minimum(i_c, r))
            ip1_c = tracing.constant(i + 1, "int64")
            end_i = add(multiply(ip1_c, q), minimum(ip1_c, r))
            shape = list(x.shape)
            shape[ax] = None
            parts.append(
                tracing.emit_slice(
                    x,
                    [start_i],
                    [end_i],
                    [ax],
                    tracing.ONNXKerasTensor(shape, x.dtype),
                )
            )
        return parts
    return list(np.array_split(_as_eager_tensor(x), indices_or_sections, axis=axis))


def diagonal(x, offset=0, axis1=0, axis2=1):
    offset = int(offset)
    if tracing.is_symbolic(x):
        if x.ndim < 2:
            raise ValueError(
                "`diagonal` requires an array of at least two dimensions, "
                f"but `x` is of shape {x.shape}."
            )
        ax1 = canonicalize_axis(int(axis1), x.ndim)
        ax2 = canonicalize_axis(int(axis2), x.ndim)
        if ax1 == ax2:
            raise ValueError(
                "`axis1` and `axis2` cannot be the same. "
                f"Received: axis1={axis1}, axis2={axis2}"
            )
        spec = tracing.keras_spec(
            "numpy", "Diagonal", x, offset=offset, axis1=ax1, axis2=ax2
        )
        y = moveaxis(x, (ax1, ax2), (-2, -1))
        sh = core.shape(y)
        m = sh[-2]
        n = sh[-1]
        zero64 = tracing.constant(0, "int64")
        if offset >= 0:
            off_c = tracing.constant(offset, "int64")
            k_len = maximum(zero64, minimum(m, subtract(n, off_c)))
            i_idx = arange(0, k_len, 1, dtype="int64")
            j_idx = add(i_idx, off_c)
        else:
            abs_off = tracing.constant(-offset, "int64")
            k_len = maximum(zero64, minimum(subtract(m, abs_off), n))
            j_idx = arange(0, k_len, 1, dtype="int64")
            i_idx = add(j_idx, abs_off)
        lin_idx = add(multiply(i_idx, n), j_idx)
        mn = multiply(m, n)
        if x.ndim == 2:
            flat_shape = tracing.as_int64_1d(mn)
            flat_spec_dim = (
                None
                if (y.shape[0] is None or y.shape[1] is None)
                else y.shape[0] * y.shape[1]
            )
            y_flat = tracing.emit(
                "Reshape",
                [y, flat_shape],
                tracing.ONNXKerasTensor((flat_spec_dim,), x.dtype),
            )
            return tracing.emit("Gather", [y_flat, lin_idx], spec, axis=0)
        batch_parts = [tracing.as_int64_1d(sh[d]) for d in range(x.ndim - 2)]
        flat_shape = tracing.emit(
            "Concat",
            batch_parts + [tracing.as_int64_1d(mn)],
            tracing.ONNXKerasTensor((x.ndim - 1,), "int64"),
            axis=0,
        )
        flat_spec_dim = (
            None
            if (y.shape[-2] is None or y.shape[-1] is None)
            else y.shape[-2] * y.shape[-1]
        )
        y_flat = tracing.emit(
            "Reshape",
            [y, flat_shape],
            tracing.ONNXKerasTensor((*y.shape[:-2], flat_spec_dim), x.dtype),
        )
        return tracing.emit("Gather", [y_flat, lin_idx], spec, axis=x.ndim - 2)
    arr = _as_eager_tensor(x)
    ax1 = canonicalize_axis(int(axis1), arr.ndim)
    ax2 = canonicalize_axis(int(axis2), arr.ndim)
    if ax1 == ax2:
        raise ValueError(
            "`axis1` and `axis2` cannot be the same. "
            f"Received: axis1={axis1}, axis2={axis2}"
        )
    return np.array(
        np.diagonal(arr, offset=offset, axis1=ax1, axis2=ax2), copy=True
    )


def trace(x, offset=0, axis1=0, axis2=1):
    diag_vals = diagonal(x, offset=offset, axis1=axis1, axis2=axis2)
    return sum(diag_vals, axis=-1)


def empty(shape, dtype=None):
    return zeros(shape, dtype=dtype)


def empty_like(x, dtype=None):
    return zeros_like(x, dtype=dtype)


def _as_symbolic_tensor(x):
    if tracing.is_symbolic(x):
        return x
    arr = _as_eager_tensor(x)
    dt = standardize_dtype(arr.dtype)
    return tracing.emit(
        "Identity",
        [tracing.as_input(arr, dt)],
        tracing.ONNXKerasTensor(arr.shape, dt),
    )


def roll(x, shift, axis=None):
    if tracing.is_symbolic(x) or tracing.any_symbolic(shift):
        x_sym = _as_symbolic_tensor(x)
        orig_shape = x_sym.shape
        if x_sym.ndim == 0:
            return x_sym
        if axis is None:
            flat = reshape(x_sym, (-1,))
            rolled = roll(flat, shift, axis=0)
            if builtins.all(d is not None for d in orig_shape):
                return reshape(rolled, orig_shape)
            sh = tracing.emit_shape(x_sym)
            return tracing.emit(
                "Reshape",
                [rolled, sh],
                tracing.ONNXKerasTensor(orig_shape, x_sym.dtype),
            )
        axes_list = (
            [canonicalize_axis(int(a), x_sym.ndim) for a in axis]
            if isinstance(axis, (tuple, list))
            else [canonicalize_axis(int(axis), x_sym.ndim)]
        )
        shifts_list = (
            list(shift) if isinstance(shift, (tuple, list)) else [shift]
        )
        if len(shifts_list) == 1 and len(axes_list) > 1:
            shifts_list = shifts_list * len(axes_list)
        elif len(axes_list) == 1 and len(shifts_list) > 1:
            axes_list = axes_list * len(shifts_list)
        elif len(shifts_list) != len(axes_list):
            raise ValueError("`shift` and `axis` must be tuples of equal size.")
        cur = x_sym
        for s, ax in zip(shifts_list, axes_list):
            d_static = cur.shape[ax]
            if not tracing.is_symbolic(s) and d_static is not None:
                if d_static <= 1:
                    continue
                k = int(s) % d_static
                if k == 0:
                    continue
                split_pt = d_static - k
                s_tail = list(cur.shape)
                s_tail[ax] = k
                s_head = list(cur.shape)
                s_head[ax] = split_pt
                tail = tracing.emit_slice(
                    cur,
                    [split_pt],
                    [d_static],
                    [ax],
                    tracing.ONNXKerasTensor(s_tail, cur.dtype),
                )
                head = tracing.emit_slice(
                    cur,
                    [0],
                    [split_pt],
                    [ax],
                    tracing.ONNXKerasTensor(s_head, cur.dtype),
                )
                cur = concatenate([tail, head], axis=ax)
            else:
                d_rt = core.shape(cur)[ax]
                s64 = tracing.as_int64_scalar(s)
                safe_d = maximum(tracing.constant(1, "int64"), d_rt)
                k_rt = mod(s64, safe_d)
                zero64 = tracing.constant(0, "int64")
                split_pt = where(
                    equal(k_rt, zero64), d_rt, subtract(d_rt, k_rt)
                )
                dyn_sh = list(cur.shape)
                dyn_sh[ax] = None
                tail = tracing.emit_slice(
                    cur,
                    [split_pt],
                    [d_rt],
                    [ax],
                    tracing.ONNXKerasTensor(dyn_sh, cur.dtype),
                )
                head = tracing.emit_slice(
                    cur,
                    [zero64],
                    [split_pt],
                    [ax],
                    tracing.ONNXKerasTensor(dyn_sh, cur.dtype),
                )
                cur = concatenate([tail, head], axis=ax)
                cur.shape = orig_shape
        return cur
    return np.asarray(np.roll(_as_eager_tensor(x), shift=shift, axis=axis))


def meshgrid(*x, indexing="xy"):
    if indexing not in ("xy", "ij"):
        raise ValueError(
            "Valid values for `indexing` are 'xy' and 'ij', "
            f"but received {indexing}."
        )
    if not x:
        return []
    if tracing.any_symbolic(*x):
        ndim = len(x)
        vecs = [reshape(_as_symbolic_tensor(xi), (-1,)) for xi in x]
        if ndim == 1:
            return vecs
        if indexing == "xy":
            target_axes = [1, 0, *range(2, ndim)]
            axis_order = [1, 0, *range(2, ndim)]
        else:
            target_axes = list(range(ndim))
            axis_order = list(range(ndim))
        out_static = tuple(vecs[idx].shape[0] for idx in axis_order)
        sh_parts = [
            tracing.as_int64_1d(core.shape(vecs[idx])[0]) for idx in axis_order
        ]
        grid_shape = tracing.emit(
            "Concat",
            sh_parts,
            tracing.ONNXKerasTensor((ndim,), "int64"),
            axis=0,
        )
        grids = []
        for vec, tgt_ax in zip(vecs, target_axes):
            unsq_axes = [d for d in range(ndim) if d != tgt_ax]
            expanded_1 = expand_dims(vec, unsq_axes)
            grids.append(
                tracing.emit(
                    "Expand",
                    [expanded_1, grid_shape],
                    tracing.ONNXKerasTensor(out_static, vec.dtype),
                )
            )
        return grids
    arrs = [_as_eager_tensor(xi) for xi in x]
    return [
        np.array(g, copy=True) for g in np.meshgrid(*arrs, indexing=indexing)
    ]
