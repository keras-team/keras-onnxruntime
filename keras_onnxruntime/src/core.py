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
