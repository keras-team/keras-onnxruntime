import numpy as np
from keras.src.backend.common import dtypes
from keras.src.backend.common import standardize_dtype
from keras.src.backend.config import floatx

from . import core
from .compiler import tensor as tracing

# Every op computes with NumPy for concrete inputs and records ONNX nodes when
# any input is a symbolic `ONNXKerasTensor`.


def _binary(onnx_op, keras_op, x1, x2):
    spec = tracing.keras_spec("numpy", keras_op, x1, x2)
    inputs = [tracing.as_input(x1, spec.dtype), tracing.as_input(x2, spec.dtype)]
    return tracing.emit(onnx_op, inputs, spec)


def _unary(onnx_op, keras_op, x):
    spec = tracing.keras_spec("numpy", keras_op, x)
    return tracing.emit(onnx_op, [tracing.as_input(x, spec.dtype)], spec)


def _axes(axis):
    if axis is None:
        return None
    if isinstance(axis, (list, tuple)):
        return [int(a) for a in axis]
    return [int(axis)]


def _reduce(onnx_op, keras_op, x, axis, keepdims):
    spec = tracing.keras_spec("numpy", keras_op, x, axis=axis, keepdims=keepdims)
    x = tracing.as_input(x, spec.dtype)
    axes = _axes(axis)
    if axes == []:
        # NumPy reduces nothing for an empty axis tuple, ONNX everything.
        return x
    inputs, attrs = [x], {"keepdims": int(keepdims)}
    if axes is not None:
        if onnx_op == "ReduceSum":
            # In opset 13 only `ReduceSum` takes its axes as an input.
            inputs.append(tracing.constant(axes, "int64"))
        else:
            attrs["axes"] = axes
    return tracing.emit(onnx_op, inputs, spec, **attrs)


def add(x1, x2):
    if tracing.any_symbolic(x1, x2):
        return _binary("Add", "Add", x1, x2)
    return np.add(x1, x2)

def subtract(x1, x2):
    if tracing.any_symbolic(x1, x2):
        return _binary("Sub", "Subtract", x1, x2)
    return np.subtract(x1, x2)

def multiply(x1, x2):
    if tracing.any_symbolic(x1, x2):
        return _binary("Mul", "Multiply", x1, x2)
    return np.multiply(x1, x2)

def divide(x1, x2):
    if tracing.any_symbolic(x1, x2):
        return _binary("Div", "Divide", x1, x2)
    return np.divide(x1, x2)

true_divide = divide

def negative(x):
    if tracing.is_symbolic(x):
        return tracing.emit("Sub", [tracing.constant(0, x.dtype), x], x)
    return np.negative(x)

def log(x):
    if tracing.is_symbolic(x):
        return _unary("Log", "Log", x)
    return np.log(x)

def exp(x):
    if tracing.is_symbolic(x):
        return _unary("Exp", "Exp", x)
    return np.exp(x)

def _np_axis(axis):
    """NumPy accepts a tuple of axes but not a list."""
    return tuple(axis) if isinstance(axis, list) else axis

def sum(x, axis=None, keepdims=False):
    if tracing.is_symbolic(x):
        return _reduce("ReduceSum", "Sum", x, axis, keepdims)
    return np.sum(x, axis=_np_axis(axis), keepdims=keepdims)

def mean(x, axis=None, keepdims=False):
    if tracing.is_symbolic(x):
        return _reduce("ReduceMean", "Mean", x, axis, keepdims)
    return np.mean(x, axis=_np_axis(axis), keepdims=keepdims)

def _extreme(numpy_fn, name, x, axis, keepdims, initial):
    """`max` or `min`. `name` is "Max" or "Min", as Keras and ONNX call them."""
    if tracing.is_symbolic(x):
        out = _reduce(f"Reduce{name}", name, x, axis, keepdims)
        if initial is not None:
            out = tracing.emit(name, [out, tracing.constant(initial, out.dtype)], out)
        return out
    return numpy_fn(x, axis=_np_axis(axis), keepdims=keepdims, initial=initial)

def max(x, axis=None, keepdims=False, initial=None):
    return _extreme(np.max, "Max", x, axis, keepdims, initial)

def min(x, axis=None, keepdims=False, initial=None):
    return _extreme(np.min, "Min", x, axis, keepdims, initial)

def reshape(x, new_shape):
    if tracing.is_symbolic(x):
        # A list or tuple may hold run-time dimensions, so it is kept as is.
        # Anything else is a plain int or an array of ints.
        if isinstance(new_shape, (list, tuple)):
            dims = list(new_shape)
        else:
            dims = np.atleast_1d(new_shape).tolist()
        if any(not tracing.is_symbolic(d) and d == 0 for d in dims):
            # In opset 13 a 0 in `Reshape` means "keep the input dimension".
            raise NotImplementedError(
                "`reshape` to a shape containing 0 is not implemented yet "
                "for the onnxruntime backend."
            )
        if not tracing.any_symbolic(dims):
            spec = tracing.keras_spec("numpy", "Reshape", x, newshape=tuple(dims))
            return tracing.emit("Reshape", [x, tracing.constant(dims, "int64")], spec)
        # Some dimensions are only known at run time (from `shape(x)`), so
        # the target shape is assembled in the graph.
        parts = [
            tracing.as_input(expand_dims(d, 0), "int64")
            if tracing.is_symbolic(d)
            else tracing.constant([d], "int64")
            for d in dims
        ]
        target = tracing.emit(
            "Concat", parts, tracing.ONNXKerasTensor((len(dims),), "int64"), axis=0
        )
        static = [None if tracing.is_symbolic(d) or d == -1 else int(d) for d in dims]
        return tracing.emit("Reshape", [x, target], tracing.ONNXKerasTensor(static, x.dtype))
    return np.reshape(x, new_shape)

def transpose(x, axes=None):
    if tracing.is_symbolic(x):
        spec = tracing.keras_spec("numpy", "Transpose", x, axes=axes)
        attrs = {} if axes is None else {"perm": [a % x.ndim for a in axes]}
        return tracing.emit("Transpose", [x], spec, **attrs)
    return np.transpose(x, axes)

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
    return np.squeeze(x, axis=axis)

def matmul(x1, x2):
    if tracing.any_symbolic(x1, x2):
        return _binary("MatMul", "Matmul", x1, x2)
    return np.matmul(x1, x2)

def _as_tensors(xs):
    """Lists and Python scalars become arrays, so every item has a dtype."""
    return [x if hasattr(x, "dtype") else np.asarray(x) for x in xs]

def _common_dtype(xs):
    """Dtype to join `xs` in: unchanged if they agree, else Keras promotion."""
    found = {standardize_dtype(x.dtype) for x in xs}
    if len(found) == 1:
        return found.pop()
    return dtypes.result_type(*found)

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
            # Without a `split` input, `Split` makes equal parts.
            specs = tracing.keras_spec(
                "numpy", "Split", x, indices_or_sections=int(indices_or_sections), axis=axis
            )
            return tracing.emit_multi("Split", [x], specs, axis=axis)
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
        # same index in `tiled` (`[..., n, count]`). In opset 13, `0` in a
        # `Reshape` target copies the matching input dimension, so both static
        # and run-time zero dimensions copy `0` cleanly, and `n * count` avoids
        # `-1` when an earlier dimension is `0`.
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

def zeros(shape, dtype=None):
    return np.zeros(shape, dtype=dtype or floatx())

def ones(shape, dtype=None):
    return np.ones(shape, dtype=dtype or floatx())

__getattr__ = core.make_unimplemented_getattr("numpy")
