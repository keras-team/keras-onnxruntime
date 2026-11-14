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
    if tracing.any_symbolic(start_indices, shape):
        raise NotImplementedError(
            "`slice` with symbolic `start_indices` or `shape` is not "
            "implemented yet for the onnxruntime backend."
        )
    starts = [int(start) for start in start_indices]
    # A size of -1 means "up to the end of that dimension".
    ends = [
        None if size == -1 else start + int(size)
        for start, size in zip(starts, shape)
    ]
    if tracing.is_symbolic(inputs):
        spec = tracing.keras_spec("core", "Slice", inputs, starts, shape=tuple(shape))
        return tracing.emit_slice(inputs, starts, ends, range(len(starts)), spec)
    index = tuple(builtins.slice(start, end) for start, end in zip(starts, ends))
    return np.asarray(inputs)[index]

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
