import builtins
import string

import numpy as np
from keras.src.backend.common import dtypes
from keras.src.backend.common import standardize_dtype
from keras.src.backend.common.backend_utils import canonicalize_axis
from keras.src.backend.config import floatx

from . import core
from .compiler import tensor as tracing

# Every op computes with NumPy for concrete inputs and records ONNX nodes when
# any input is a symbolic `ONNXKerasTensor`.


def _operand_dtype(x):
    return standardize_dtype(x.dtype) if hasattr(x, "dtype") else type(x)


def _promote(*xs, force_float=False, int64_to_floatx=False):
    """Keras promotion with explicit 64-bit tensor dtypes preserved."""
    strong = [standardize_dtype(x.dtype) for x in xs if hasattr(x, "dtype")]
    if len(strong) == len(xs) and len(set(strong)) == 1 and not force_float:
        return strong[0]
    args = [_operand_dtype(x) for x in xs] + ([float] if force_float else [])
    dt = dtypes.result_type(*args)
    if builtins.any(d in ("int64", "uint64", "float64") for d in strong):
        if dt == "float32":
            if not (int64_to_floatx and set(strong) == {"int64"}):
                dt = "float64"
        elif dt == "int32" and "int64" in strong:
            dt = "int64"
        elif dt == "uint32" and "uint64" in strong:
            dt = "uint64"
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


def _sum_dtype(dtype):
    d = standardize_dtype(dtype)
    if d in ("bool", "int8", "int16"):
        return "int32"
    if d in ("uint8", "uint16"):
        return "uint32"
    return d


def _reduce(onnx_op, keras_op, x, axis, keepdims, module="numpy"):
    spec = tracing.keras_spec(module, keras_op, x, axis=axis, keepdims=keepdims)
    if keras_op in ("Mean", "Logsumexp"):
        out_dt = _promote(x, force_float=True, int64_to_floatx=True)
    elif keras_op == "Sum":
        out_dt = _sum_dtype(x.dtype)
    else:
        out_dt = standardize_dtype(x.dtype)
    spec = tracing.ONNXKerasTensor(spec.shape, out_dt)
    x_in = tracing.as_input(x, out_dt)
    axes = _axes(axis)
    if axes == []:
        # NumPy reduces nothing for an empty axis tuple, ONNX everything.
        return x_in
    inputs = [x_in]
    if axes is not None:
        axes = [a % x.ndim for a in axes]
        inputs.append(tracing.constant(axes, "int64"))
    return tracing.emit(onnx_op, inputs, spec, keepdims=int(keepdims))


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

def where(condition, x1=None, x2=None):
    if x1 is None and x2 is None:
        if tracing.is_symbolic(condition):
            raise NotImplementedError(
                "Single-argument `where(condition)` is not implemented yet "
                "for symbolic tensors in the onnxruntime backend."
            )
        return np.where(condition)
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
    return np.where(condition, np.asarray(x1, dtype=dtype), np.asarray(x2, dtype=dtype))

def _np_axis(axis):
    """NumPy accepts a tuple of axes but not a list."""
    return tuple(axis) if isinstance(axis, list) else axis

def sum(x, axis=None, keepdims=False):
    if tracing.is_symbolic(x):
        return _reduce("ReduceSum", "Sum", x, axis, keepdims)
    arr = _as_eager_tensor(x)
    dt = _sum_dtype(arr.dtype)
    return np.asarray(np.sum(arr, axis=_np_axis(axis), keepdims=keepdims), dtype=dt)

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
        out = _reduce(f"Reduce{name}", name, x, axis, keepdims)
        if initial is not None:
            out = tracing.emit(name, [out, tracing.constant(initial, out.dtype)], out)
        return out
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
    return np.reshape(x, new_shape)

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
    return np.broadcast_to(x, shape)

def transpose(x, axes=None):
    if tracing.is_symbolic(x):
        spec = tracing.keras_spec("numpy", "Transpose", x, axes=axes)
        attrs = {} if axes is None else {"perm": [a % x.ndim for a in axes]}
        return tracing.emit("Transpose", [x], spec, **attrs)
    return np.transpose(x, axes)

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
    return np.moveaxis(x, source, destination)

def expand_dims(x, axis):
    if tracing.is_symbolic(x):
        spec = tracing.keras_spec("numpy", "ExpandDims", x, axis=axis)
        return tracing.emit("Unsqueeze", [x, tracing.constant(_axes(axis), "int64")], spec)
    return np.expand_dims(x, axis)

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
    return np.squeeze(x, axis=_np_axis(axis))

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
    return np.matmul(np.asarray(x1, dtype=dt), np.asarray(x2, dtype=dt))

def einsum(subscripts, *operands, **kwargs):
    xs = [op if tracing.is_symbolic(op) else _as_eager_tensor(op) for op in operands]
    explicit_dtype = kwargs.pop("dtype", None)
    dtype = (
        standardize_dtype(explicit_dtype)
        if explicit_dtype is not None
        else _contraction_dtype(*xs)
    )
    if tracing.any_symbolic(xs):
        equation = _canonicalize_einsum_equation(subscripts)
        spec = tracing.keras_spec("numpy", "Einsum", *xs, subscripts=equation)
        spec = tracing.ONNXKerasTensor(spec.shape, dtype)
        inputs = [tracing.as_input(op, dtype) for op in xs]
        return tracing.emit("Einsum", inputs, spec, equation=equation)
    return np.einsum(
        subscripts, *[np.asarray(op, dtype=dtype) for op in xs], **kwargs
    ).astype(dtype)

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
    return np.tensordot(
        np.asarray(x1_t, dtype=dtype),
        np.asarray(x2_t, dtype=dtype),
        axes=(axes_a, axes_b),
    )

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
    return np.dot(np.asarray(x1_t, dtype=dtype), np.asarray(x2_t, dtype=dtype))

def _as_tensors(xs):
    """Lists and Python scalars become arrays, so every item has a dtype."""
    return [
        x
        if hasattr(x, "dtype")
        else (
            _as_eager_tensor(x)
            if isinstance(x, (bool, int, float))
            else np.asarray(x)
        )
        for x in xs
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
    return np.split(x, indices_or_sections, axis=axis)

def tile(x, repeats):
    if tracing.is_symbolic(x):
        spec = tracing.keras_spec("numpy", "Tile", x, repeats=repeats)
        repeats = [int(r) for r in np.atleast_1d(repeats)]
        # `Tile` wants one repeat per dimension. NumPy pads the shorter of
        # the two on the left with ones.
        if len(repeats) < x.ndim:
            repeats = [1] * (x.ndim - len(repeats)) + repeats
        elif len(repeats) > x.ndim:
            x = expand_dims(x, tuple(range(len(repeats) - x.ndim)))
        return tracing.emit("Tile", [x, tracing.constant(repeats, "int64")], spec)
    return np.tile(x, repeats)

def repeat(x, repeats, axis=None):
    if tracing.is_symbolic(repeats):
        raise NotImplementedError(
            "`repeat` with symbolic `repeats` is not implemented yet for "
            "the onnxruntime backend."
        )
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
    return np.repeat(x, repeats, axis=axis)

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
        k_in = reshape(tracing.as_input(k, "int64"), ())
        return tracing.emit("Trilu", [x_t, k_in], spec, upper=int(upper))
    arr = _as_eager_tensor(x)
    if arr.ndim < 1:
        raise ValueError("`triu` and `tril` require an input with rank >= 1.")
    return np.triu(arr, k=k) if upper else np.tril(arr, k=k)

def triu(x, k=0):
    return _trilu(x, k, upper=True)

def tril(x, k=0):
    return _trilu(x, k, upper=False)

def arange(start, stop=None, step=None, dtype=None):
    if dtype is None:
        to_resolve = [start]
        if stop is not None:
            to_resolve.append(stop)
        if step is not None:
            to_resolve.append(step)
        dtype = _promote(*to_resolve)
    else:
        dtype = standardize_dtype(dtype)
    if stop is None:
        start, stop = 0, start
    if step is None:
        step = 1
    if not tracing.is_symbolic(step) and float(np.asarray(step)) == 0.0:
        raise ValueError("`step` in `arange` cannot be zero.")
    if tracing.any_symbolic(start, stop, step):
        s_in = reshape(tracing.as_input(start, dtype), ())
        e_in = reshape(tracing.as_input(stop, dtype), ())
        d_in = reshape(tracing.as_input(step, dtype), ())
        return tracing.emit(
            "Range", [s_in, e_in, d_in], tracing.ONNXKerasTensor((None,), dtype)
        )
    return np.arange(start, stop, step=step, dtype=dtype)

def full(shape, fill_value, dtype=None):
    dtype = standardize_dtype(dtype or floatx())
    dims = _unpack_dims(shape)
    if tracing.any_symbolic(dims, fill_value):
        val = tracing.as_input(fill_value, dtype)
        static = [None if tracing.is_symbolic(d) else int(d) for d in dims]
        return tracing.emit(
            "Expand", [val, _shape_tensor(dims)], tracing.ONNXKerasTensor(static, dtype)
        )
    return np.full(dims, fill_value, dtype=dtype)

def zeros(shape, dtype=None):
    return full(shape, 0, dtype=dtype or floatx())

def ones(shape, dtype=None):
    return full(shape, 1, dtype=dtype or floatx())

def full_like(x, fill_value, dtype=None):
    x_t = x if tracing.is_symbolic(x) else np.asarray(x)
    dtype = standardize_dtype(dtype or x_t.dtype)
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
    return np.full_like(x_t, fill_value, dtype=dtype)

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
        if mode not in ("constant", "reflect", "edge"):
            raise NotImplementedError(
                f"`pad` with mode={mode!r} is not implemented yet for the "
                "onnxruntime backend."
            )
        x_t = x if tracing.is_symbolic(x) else _as_eager_tensor(x)
        pairs = _normalize_pad_width(pad_width, x_t.ndim)
        if x_t.ndim == 0:
            return x_t if tracing.is_symbolic(x_t) else core.convert_to_tensor(x_t)
        x_dtype = standardize_dtype(x_t.dtype)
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
            work_dt = "float32" if x_dt == "float16" else x_dt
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
        w_dt = "float32" if dt == "float16" else dt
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


__getattr__ = core.make_unimplemented_getattr("numpy")
