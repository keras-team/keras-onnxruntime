import builtins

import numpy as np
from keras.src import tree
from keras.src.backend.common.keras_tensor import KerasTensor
from keras.src.backend.common.stateless_scope import StatelessScope
from keras.src.backend.common.symbolic_scope import SymbolicScope

from .compiler import tensor as tracing

def _is_keras_tensor(x):
    return x.__class__.__name__ == "KerasTensor"

def convert_to_tensor(x, dtype=None, sparse=None, ragged=None):
    if sparse:
        raise ValueError("Sparse tensors are not supported by the ONNX Runtime backend.")
    if ragged:
        raise ValueError("Ragged tensors are not supported by the ONNX Runtime backend.")
    
    if _is_keras_tensor(x):
        return x

    if tracing.is_symbolic(x):
        # Traced path: a dtype change becomes a `Cast` node.
        return x if dtype is None else tracing.as_input(x, dtype)

    if dtype is None and not hasattr(x, "dtype"):
        from keras.src.backend.common import dtypes
        from keras.src.backend.config import floatx

        flat = tree.flatten(x)
        dtype = (
            dtypes.result_type(*(getattr(v, "dtype", type(v)) for v in flat))
            if flat
            else floatx()
        )
    tensor = np.asarray(x)
    if dtype is not None:
        tensor = tensor.astype(dtype)
    return tensor

def convert_to_numpy(x):
    if _is_keras_tensor(x):
        raise ValueError("Cannot convert a symbolic KerasTensor to a numpy array.")
    return np.asarray(x)

def is_tensor(x):
    if _is_keras_tensor(x) or tracing.is_symbolic(x):
        return True
    return isinstance(x, np.ndarray)

def shape(x):
    if tracing.is_symbolic(x) and None in x.shape:
        # Dimensions unknown while tracing are read from the graph at run
        # time. Known ones stay plain ints.
        dims = tracing.emit_shape(x)
        scalar = tracing.ONNXKerasTensor((), "int64")
        return tuple(
            tracing.emit("Gather", [dims, tracing.constant(i, "int64")], scalar, axis=0)
            if dim is None
            else dim
            for i, dim in enumerate(x.shape)
        )
    return x.shape

def cast(x, dtype):
    return convert_to_tensor(x, dtype=dtype)

def slice(inputs, start_indices, shape):
    shape_items = shape.tolist() if isinstance(shape, np.ndarray) else list(shape)
    if not tracing.any_symbolic(inputs, start_indices, shape_items):
        starts = [int(start) for start in start_indices]
        ends = [
            None if int(size) == -1 else start + int(size)
            for start, size in zip(starts, shape_items)
        ]
        index = tuple(builtins.slice(start, end) for start, end in zip(starts, ends))
        return np.asarray(inputs)[index]

    x = inputs if tracing.is_symbolic(inputs) else np.asarray(inputs)
    ndim = x.ndim
    if len(shape_items) != ndim:
        raise ValueError(
            "The number of dimensions in `inputs` must match the number of "
            f"dimensions in `shape`. Received inputs.shape={x.shape} and "
            f"shape={shape}"
        )
    if not tracing.any_symbolic(start_indices, shape_items):
        starts = [int(start) for start in start_indices]
        sizes = [int(size) for size in shape_items]
        spec = tracing.keras_spec("core", "Slice", x, starts, shape=tuple(sizes))
        ends = [None if size == -1 else start + size for start, size in zip(starts, sizes)]
        return tracing.emit_slice(x, starts, ends, range(ndim), spec)

    from . import numpy as numpy_ops

    if tracing.is_symbolic(start_indices):
        if start_indices.ndim != 1 or (
            start_indices.shape[0] is not None and start_indices.shape[0] != ndim
        ):
            raise ValueError(
                "The number of dimensions in `start_indices` must match the "
                f"number of dimensions in `inputs`. Received start_indices="
                f"{start_indices} and inputs.shape={x.shape}"
            )
        start_items = [start_indices[i] for i in range(ndim)]
    else:
        start_items = (
            start_indices.tolist()
            if isinstance(start_indices, np.ndarray)
            else list(start_indices)
        )
        if len(start_items) != ndim:
            raise ValueError(
                "The number of dimensions in `start_indices` must match the "
                f"number of dimensions in `inputs`. Received start_indices="
                f"{start_indices} and inputs.shape={x.shape}"
            )

    int64_max = np.iinfo(np.int64).max
    start_parts, end_parts, final_shape = [], [], []
    for s, sz, in_dim in zip(start_items, shape_items, x.shape):
        s_1d = numpy_ops.reshape(tracing.as_input(s, "int64"), (1,))
        start_parts.append(s_1d)
        if not tracing.is_symbolic(sz) and int(sz) == -1:
            end_parts.append(tracing.constant([int64_max], "int64"))
            final_shape.append(
                None if (in_dim is None or tracing.is_symbolic(s)) else in_dim - int(s)
            )
        else:
            sz_1d = numpy_ops.reshape(tracing.as_input(sz, "int64"), (1,))
            end_parts.append(numpy_ops.add(s_1d, sz_1d))
            final_shape.append(None if tracing.is_symbolic(sz) else int(sz))

    starts_t = start_parts[0] if ndim == 1 else numpy_ops.concatenate(start_parts)
    ends_t = end_parts[0] if ndim == 1 else numpy_ops.concatenate(end_parts)
    spec = tracing.ONNXKerasTensor(final_shape, x.dtype)
    return tracing.emit_slice(x, starts_t, ends_t, range(ndim), spec)


def slice_update(inputs, start_indices, updates):
    if not tracing.any_symbolic(inputs, start_indices, updates):
        out = np.array(convert_to_tensor(inputs), copy=True)
        upd = np.asarray(updates, dtype=out.dtype)
        if upd.ndim != out.ndim:
            raise ValueError(
                "`updates` must have the same rank as `inputs`. "
                f"Received updates.shape={upd.shape} and inputs.shape={out.shape}."
            )
        starts = (
            start_indices.tolist()
            if isinstance(start_indices, np.ndarray)
            else list(start_indices)
        )
        if len(starts) != out.ndim:
            raise ValueError(
                "Length of `start_indices` must match rank of `inputs`. "
                f"Received start_indices={start_indices} for shape {out.shape}."
            )
        slices = []
        for ax, (s, in_d, u_d) in enumerate(zip(starts, out.shape, upd.shape)):
            if u_d > in_d:
                raise ValueError(
                    f"`updates` size ({u_d}) cannot exceed `inputs` size ({in_d}) "
                    f"along axis {ax}."
                )
            s_val = int(s) + in_d if int(s) < 0 else int(s)
            s_clamped = 0 if in_d == 0 else builtins.min(builtins.max(0, s_val), in_d - u_d)
            slices.append(builtins.slice(s_clamped, s_clamped + u_d))
        out[tuple(slices)] = upd
        return out

    from . import numpy as numpy_ops

    x_t = inputs if tracing.is_symbolic(inputs) else np.asarray(inputs)
    x_dtype = x_t.dtype if tracing.is_symbolic(x_t) else str(x_t.dtype)
    u_raw = updates if tracing.is_symbolic(updates) else np.asarray(updates)
    if u_raw.ndim != x_t.ndim:
        raise ValueError(
            "`updates` must have the same rank as `inputs`. "
            f"Received updates.shape={u_raw.shape} and inputs.shape={x_t.shape}."
        )
    ndim = x_t.ndim
    for ax, (in_d, u_d) in enumerate(zip(x_t.shape, u_raw.shape)):
        if in_d is not None and u_d is not None and u_d > in_d:
            raise ValueError(
                f"`updates` size ({u_d}) cannot exceed `inputs` size ({in_d}) "
                f"along axis {ax}."
            )

    if tracing.is_symbolic(start_indices):
        if start_indices.ndim != 1 or (
            start_indices.shape[0] is not None and start_indices.shape[0] != ndim
        ):
            raise ValueError(
                "Length of `start_indices` must match rank of `inputs`. "
                f"Received start_indices={start_indices} for shape {x_t.shape}."
            )
        start_items = [start_indices[i] for i in range(ndim)]
    else:
        start_items = (
            start_indices.tolist()
            if isinstance(start_indices, np.ndarray)
            else list(start_indices)
        )
        if len(start_items) != ndim:
            raise ValueError(
                "Length of `start_indices` must match rank of `inputs`. "
                f"Received start_indices={start_indices} for shape {x_t.shape}."
            )

    u_t = (
        cast(u_raw, x_dtype)
        if tracing.is_symbolic(u_raw)
        else tracing.constant(u_raw, x_dtype)
    )
    if ndim == 0:
        return u_t

    int64_max = np.iinfo(np.int64).max
    zero_1d = tracing.constant([0], "int64")
    max_1d = tracing.constant([int64_max], "int64")

    def _update_from_axis(cur, ax):
        if ax == ndim:
            return u_t
        s = start_items[ax]
        in_d = cur.shape[ax]
        u_d = u_t.shape[ax]
        cur_sym = cur if tracing.is_symbolic(cur) else tracing.constant(cur, x_dtype)

        if not tracing.is_symbolic(s) and in_d is not None and u_d is not None:
            s_val = int(s) + in_d if int(s) < 0 else int(s)
            s_clamped = (
                0 if in_d == 0 else builtins.min(builtins.max(0, s_val), in_d - u_d)
            )
            if s_clamped == 0 and in_d == u_d:
                return _update_from_axis(cur, ax + 1)
            s_1d = tracing.constant([s_clamped], "int64")
            u_1d = tracing.constant([u_d], "int64")
            b_dim = s_clamped
            a_dim = in_d - s_clamped - u_d
        else:
            dim_1d = (
                tracing.constant([in_d], "int64")
                if in_d is not None
                else slice(tracing.emit_shape(cur_sym), [ax], [1])
            )
            u_1d = (
                tracing.constant([u_d], "int64")
                if u_d is not None
                else slice(tracing.emit_shape(u_t), [ax], [1])
            )
            raw_s = numpy_ops.reshape(tracing.as_input(s, "int64"), (1,))
            s_pos = numpy_ops.where(
                numpy_ops.less(raw_s, zero_1d),
                numpy_ops.add(raw_s, dim_1d),
                raw_s,
            )
            max_s = numpy_ops.maximum(zero_1d, numpy_ops.subtract(dim_1d, u_1d))
            s_1d = numpy_ops.minimum(numpy_ops.maximum(s_pos, zero_1d), max_s)
            b_dim = None
            a_dim = None

        end_1d = numpy_ops.add(s_1d, u_1d)
        before_shape = list(cur_sym.shape)
        before_shape[ax] = b_dim
        before = tracing.emit_slice(
            cur_sym,
            zero_1d,
            s_1d,
            [ax],
            tracing.ONNXKerasTensor(before_shape, x_dtype),
        )
        after_shape = list(cur_sym.shape)
        after_shape[ax] = a_dim
        after = tracing.emit_slice(
            cur_sym,
            end_1d,
            max_1d,
            [ax],
            tracing.ONNXKerasTensor(after_shape, x_dtype),
        )
        if ax == ndim - 1:
            mid_updated = u_t
        else:
            mid_shape = list(cur_sym.shape)
            mid_shape[ax] = u_d
            mid = tracing.emit_slice(
                cur_sym,
                s_1d,
                end_1d,
                [ax],
                tracing.ONNXKerasTensor(mid_shape, x_dtype),
            )
            mid_updated = _update_from_axis(mid, ax + 1)
        return numpy_ops.concatenate([before, mid_updated, after], axis=ax)

    return _update_from_axis(x_t, 0)


def while_loop(cond, body, loop_vars, maximum_iterations=None):
    if tracing.any_symbolic(loop_vars, maximum_iterations):
        raise NotImplementedError(
            "Symbolic `while_loop` is not implemented yet for the "
            "onnxruntime backend."
        )
    current_iter = 0
    is_seq = isinstance(loop_vars, (tuple, list))
    cur = tuple(loop_vars) if is_seq else (loop_vars,)
    cur = tree.map_structure(convert_to_tensor, cur)
    while bool(cond(*cur)) and (
        maximum_iterations is None or current_iter < int(maximum_iterations)
    ):
        cur = body(*cur)
        if not isinstance(cur, (list, tuple)):
            cur = (cur,)
        cur = tuple(tree.map_structure(convert_to_tensor, cur))
        current_iter += 1
    return cur if is_seq else cur[0]


def cond(pred, true_fn, false_fn):
    if tracing.is_symbolic(pred):
        raise NotImplementedError(
            "Symbolic `cond` is not implemented yet for the onnxruntime backend."
        )
    return true_fn() if bool(pred) else false_fn()


def compute_output_spec(fn, *args, **kwargs):
    """Infers the output shapes and dtypes of `fn` by tracing it.

    Every `KerasTensor` argument is replaced by a placeholder, `fn` runs on
    its traced path, and the resulting tensors are turned back into
    `KerasTensor`s.
    """
    with StatelessScope(), SymbolicScope():

        def to_placeholder(x):
            if isinstance(x, KerasTensor):
                return tracing.placeholder(x.shape, x.dtype)
            return x

        def to_keras_tensor(x):
            if tracing.is_symbolic(x) or isinstance(x, np.ndarray):
                return KerasTensor(x.shape, x.dtype)
            return x

        args, kwargs = tree.map_structure(to_placeholder, (args, kwargs))
        outputs = fn(*args, **kwargs)
        return tree.map_structure(to_keras_tensor, outputs)

def random_seed_dtype():
    return "int32"


class custom_gradient:
    """Pass-through custom_gradient decorator for forward-only inference."""

    def __init__(self, fun):
        self.fun = fun

    def __call__(self, *args, **kwargs):
        outputs, _ = self.fun(*args, **kwargs)
        return outputs


def remat(f):
    return f


def unstack(x, num=None, axis=0):
    if tracing.is_symbolic(x):
        from . import numpy as numpy_ops

        ax = axis if axis >= 0 else x.ndim + axis
        n = x.shape[ax] if num is None else int(num)
        if n is None:
            raise NotImplementedError(
                "Symbolic `unstack` along an axis of unknown size requires `num`."
            )
        if n == 0:
            return []
        parts = numpy_ops.split(x, n, axis=ax)
        return [numpy_ops.squeeze(p, axis=ax) for p in parts]
    arr = convert_to_tensor(x)
    return list(np.moveaxis(arr, axis, 0))


def fori_loop(lower, upper, body_fun, init_val):
    if tracing.any_symbolic(lower, upper) or any(
        tracing.is_symbolic(v) for v in tree.flatten(init_val)
    ):
        raise NotImplementedError(
            "Symbolic `fori_loop` is not implemented yet for the onnxruntime backend."
        )
    val = init_val
    for i in range(int(lower), int(upper)):
        val = body_fun(i, val)
    return val


def scatter(indices, values, shape):
    if tracing.any_symbolic(indices, values, shape):
        raise NotImplementedError(
            "Symbolic `scatter` is not implemented yet for the onnxruntime backend."
        )
    indices = convert_to_tensor(indices)
    values = convert_to_tensor(values)
    zeros = np.zeros(shape, dtype=values.dtype)
    index_length = indices.shape[-1]
    value_shape = shape[index_length:]
    indices = np.reshape(indices, [-1, index_length])
    values = np.reshape(values, [-1] + list(value_shape))
    np.add.at(zeros, tuple(indices.T), values)
    return zeros


def scatter_update(inputs, indices, updates, reduction=None):
    red_map = {
        None: "none",
        "add": "add",
        "max": "max",
        "min": "min",
        "mul": "mul",
    }
    if reduction not in red_map:
        raise ValueError(f"Unsupported reduction: {reduction}")
    if tracing.any_symbolic(inputs, indices, updates):
        in_t = inputs if tracing.is_symbolic(inputs) else convert_to_tensor(inputs)
        dt = in_t.dtype if tracing.is_symbolic(in_t) else in_t.dtype.name
        data_in = in_t if tracing.is_symbolic(in_t) else tracing.as_input(in_t, dt)
        idx_in = tracing.as_input(indices, "int64")
        upd_in = tracing.as_input(updates, dt)
        return tracing.emit(
            "ScatterND",
            [data_in, idx_in, upd_in],
            tracing.ONNXKerasTensor(data_in.shape, dt),
            reduction=red_map[reduction],
        )
    out = np.array(convert_to_tensor(inputs), copy=True)
    idx = tuple(np.moveaxis(np.asarray(indices), -1, 0))
    upd = convert_to_tensor(updates, dtype=out.dtype)
    if reduction is None:
        out[idx] = upd
    elif reduction == "add":
        np.add.at(out, idx, upd)
    elif reduction == "max":
        np.maximum.at(out, idx, upd)
    elif reduction == "min":
        np.minimum.at(out, idx, upd)
    elif reduction == "mul":
        np.multiply.at(out, idx, upd)
    return out

def make_unimplemented_getattr(module_name):
    """Module `__getattr__` that fails loudly for ops that do not exist yet.

    Keras looks every op up on the backend module by name. Returning a
    function that raises keeps `hasattr` checks working while making a call
    to a missing op an error instead of a silent `None`.
    """

    def __getattr__(name):
        if name.startswith("__"):
            raise AttributeError(name)

        def unimplemented(*args, **kwargs):
            raise NotImplementedError(
                f"`{module_name}.{name}` is not implemented yet for the "
                "onnxruntime backend."
            )

        return unimplemented

    return __getattr__
