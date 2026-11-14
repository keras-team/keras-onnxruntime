"""Symbolic tensors for op-level ONNX tracing.

Every backend op has two paths. With NumPy inputs it computes eagerly. With
an `ONNXKerasTensor` input it records an ONNX node instead and returns a new
`ONNXKerasTensor`. Calling a Keras model on placeholders therefore leaves
behind the full graph of the ops it ran, whatever kind of model it is.
"""

import importlib

import numpy as np
from keras.src.backend.common import standardize_dtype
from onnx import helper


class Node:
    """One recorded ONNX node.

    `inputs` holds `ONNXKerasTensor`s (edges) and `np.ndarray`s (constants,
    which become initializers when the graph is built).
    """

    def __init__(self, op_type, inputs, attrs):
        self.op_type = op_type
        self.inputs = list(inputs)
        self.attrs = attrs
        self.outputs = []


class ONNXKerasTensor:
    """A tensor that is not computed yet.

    It is either a graph input (`node is None`) or output `index` of `node`.
    `shape` uses `None` for dimensions only known at run time.
    """

    sparse = False
    ragged = False

    def __init__(self, shape, dtype, node=None, index=0):
        self.shape = tuple(shape)
        self.dtype = standardize_dtype(dtype)
        self.node = node
        self.index = index

    @property
    def ndim(self):
        return len(self.shape)

    def __repr__(self):
        return f"<ONNXKerasTensor shape={self.shape}, dtype={self.dtype}>"

    def __array__(self, *args, **kwargs):
        raise ValueError(
            "A symbolic ONNXKerasTensor has no value and cannot be converted "
            "to a NumPy array."
        )

    def __bool__(self):
        raise TypeError(
            "A symbolic ONNXKerasTensor cannot be used as a Python bool."
        )

    # The default `==` compares identity and returns a Python bool, which a
    # model would then trace as a constant. Comparison ops do not exist yet,
    # so fail instead. `!=` is covered too: Python derives it from `==`.
    # `None` is exempt: Keras checks `None in shape`.
    def __eq__(self, other):
        if other is None:
            return NotImplemented
        raise NotImplementedError(
            "Comparing a symbolic ONNXKerasTensor with `==` or `!=` is not "
            "implemented yet for the onnxruntime backend."
        )

    __hash__ = object.__hash__

    # Without this, `ndarray + tensor` would be broadcast by NumPy element by
    # element instead of reaching `__radd__`.
    __array_ufunc__ = None

    # The op modules import this one, so they are imported lazily here.
    def _numpy_ops(self):
        from keras_onnxruntime.src import numpy as numpy_ops

        return numpy_ops

    def __add__(self, other):
        return self._numpy_ops().add(self, other)

    def __radd__(self, other):
        return self._numpy_ops().add(other, self)

    def __sub__(self, other):
        return self._numpy_ops().subtract(self, other)

    def __rsub__(self, other):
        return self._numpy_ops().subtract(other, self)

    def __mul__(self, other):
        return self._numpy_ops().multiply(self, other)

    def __rmul__(self, other):
        return self._numpy_ops().multiply(other, self)

    def __truediv__(self, other):
        return self._numpy_ops().divide(self, other)

    def __rtruediv__(self, other):
        return self._numpy_ops().divide(other, self)

    def __matmul__(self, other):
        return self._numpy_ops().matmul(self, other)

    def __rmatmul__(self, other):
        return self._numpy_ops().matmul(other, self)

    def __neg__(self):
        return self._numpy_ops().negative(self)


def placeholder(shape, dtype):
    """Creates a graph input."""
    return ONNXKerasTensor(shape, dtype)


def is_symbolic(x):
    return isinstance(x, ONNXKerasTensor)


def any_symbolic(*xs):
    """Whether any argument, or any item of a list argument, is symbolic."""
    for x in xs:
        if isinstance(x, (list, tuple)):
            if any_symbolic(*x):
                return True
        elif is_symbolic(x):
            return True
    return False


def to_onnx_dtype(dtype):
    return helper.np_dtype_to_tensor_dtype(np.dtype(standardize_dtype(dtype)))


def constant(value, dtype):
    """A NumPy constant, ready to be used as a node input."""
    return np.asarray(value, dtype=dtype)


def as_input(x, dtype):
    """Prepares `x` as a node input of exactly `dtype`.

    ONNX ops do not promote types, so a symbolic tensor of another dtype gets
    a `Cast` node and anything else is converted to a constant of `dtype`.
    """
    dtype = standardize_dtype(dtype)
    if is_symbolic(x):
        if x.dtype == dtype:
            return x
        spec = ONNXKerasTensor(x.shape, dtype)
        return emit("Cast", [x], spec, to=to_onnx_dtype(dtype))
    return constant(x, dtype)


_FLOATS = {"float16", "float32", "float64"}
_ARITHMETIC = _FLOATS | {"int32", "int64", "uint32", "uint64"}
_REDUCIBLE = _FLOATS | {"int32", "int64"}

# Input dtypes each op accepts, for the ops that are picky. This is what
# ONNX Runtime runs at opset 13, which is narrower than the ONNX spec for
# the reductions. An unsupported dtype would otherwise only fail later,
# inside ONNX Runtime. The table is checked against the runtime by
# `test_dtype_is_computed_correctly_or_rejected_while_tracing`.
_SUPPORTED_DTYPES = {
    "Relu": _FLOATS,
    "Sigmoid": _FLOATS,
    "Softmax": _FLOATS,
    "Add": _ARITHMETIC,
    "Sub": _ARITHMETIC,
    "Mul": _ARITHMETIC,
    "Div": _ARITHMETIC,
    "MatMul": _ARITHMETIC,
    "ReduceSum": _REDUCIBLE,
    "ReduceMean": _REDUCIBLE,
    "ReduceMax": _REDUCIBLE | {"int8", "uint8"},
    "ReduceMin": _REDUCIBLE | {"int8", "uint8"},
}


def emit_multi(op_type, inputs, specs, **attrs):
    """Records a node with one output per entry of `specs`.

    Each spec is anything with a `shape` and a `dtype`.
    """
    supported = _SUPPORTED_DTYPES.get(op_type)
    dtype = standardize_dtype(inputs[0].dtype)
    if supported is not None and dtype not in supported:
        raise NotImplementedError(
            f"The ONNX `{op_type}` op does not support {dtype} inputs, so "
            "this operation is not implemented yet for that dtype in the "
            "onnxruntime backend."
        )
    node = Node(op_type, inputs, attrs)
    node.outputs = [
        ONNXKerasTensor(spec.shape, spec.dtype, node=node, index=i)
        for i, spec in enumerate(specs)
    ]
    return node.outputs


def emit(op_type, inputs, spec, **attrs):
    """Records a single-output node and returns its output tensor."""
    return emit_multi(op_type, inputs, [spec], **attrs)[0]


def emit_slice(x, starts, ends, axes, spec):
    """Records `x[start:end]` along each of `axes`.

    An end of `None` means "up to the end of that dimension".
    """
    int64_max = np.iinfo(np.int64).max
    ends = [int64_max if end is None else end for end in ends]
    inputs = [x] + [constant(v, "int64") for v in (starts, ends, axes)]
    return emit("Slice", inputs, spec)


def emit_shape(x):
    """Records the run-time shape of `x` as an int64 vector."""
    return emit("Shape", [x], ONNXKerasTensor((x.ndim,), "int64"))


def keras_spec(module, op_name, *args, **init_kwargs):
    """Output shape and dtype of a Keras op, from Keras's own inference.

    Asking the Keras operation class keeps traced shapes and dtype promotion
    identical to what every other backend reports. `keras.src.ops` imports
    this backend, so it is imported lazily.
    """
    ops_module = importlib.import_module(f"keras.src.ops.{module}")
    operation = getattr(ops_module, op_name)(**init_kwargs)
    return operation.compute_output_spec(*args)
