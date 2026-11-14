import numpy as np
import scipy.special

from . import numpy as numpy_ops
from .compiler import tensor as tracing
from .core import make_unimplemented_getattr


def _activation(onnx_op, x, **attrs):
    """Traced elementwise op: the output keeps the shape and dtype of `x`."""
    return tracing.emit(onnx_op, [x], x, **attrs)


def relu(x):
    if tracing.is_symbolic(x):
        return _activation("Relu", x)
    return np.maximum(0, x)

def sigmoid(x):
    if tracing.is_symbolic(x):
        return _activation("Sigmoid", x)
    return 1 / (1 + np.exp(-x))

def softmax(x, axis=-1):
    if tracing.is_symbolic(x):
        if not isinstance(axis, int):
            raise NotImplementedError(
                "`softmax` over several axes or `axis=None` is not "
                "implemented yet for the onnxruntime backend."
            )
        return _activation("Softmax", x, axis=axis)
    max_x = np.max(x, axis=axis, keepdims=True)
    e_x = np.exp(x - max_x)
    return e_x / np.sum(e_x, axis=axis, keepdims=True)

def gelu(x, approximate=False):
    if tracing.is_symbolic(x):
        # `Gelu` only exists from opset 20, so build it from its formula.
        # Python floats take the dtype of `x`; a NumPy float64 scalar would
        # widen a float16 `x` to float32.
        if approximate:
            cubed = numpy_ops.multiply(numpy_ops.multiply(x, x), x)
            inner = float(np.sqrt(2 / np.pi)) * (x + 0.044715 * cubed)
            return 0.5 * x * (1 + _activation("Tanh", inner))
        return x * 0.5 * (1.0 + _activation("Erf", x / float(np.sqrt(2.0))))
    if approximate:
        return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * np.power(x, 3))))
    return x * 0.5 * (1.0 + scipy.special.erf(x / np.sqrt(2.0)))

__getattr__ = make_unimplemented_getattr("nn")
