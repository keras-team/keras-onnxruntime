import numpy as np

from keras.src.backend.common.variables import Variable as KerasVariable
from keras_onnxruntime.src.compiler import tracing
from keras_onnxruntime.src.compiler.tracing import pause_tracing_scope
from keras_onnxruntime.src.compiler.tracing import to_numpy_dtype
from keras_onnxruntime.src.ops.core import cap_to_32bit
from keras_onnxruntime.src.ops.core import convert_to_tensor
from keras_onnxruntime.src.tensor import ONNXTensor

# Bumped on every initialization or assignment to any variable.
_ASSIGNMENT_COUNT = 0


def assignment_count():
    return _ASSIGNMENT_COUNT


def _frozen(value, dtype):
    """A private read-only copy of `value`.

    Writing into the array a variable holds would change the weights without
    an assignment being counted, and a traced session would keep the old
    ones. Making the array read-only turns that into an error.
    """
    array = np.array(value, dtype=to_numpy_dtype(dtype))
    array.setflags(write=False)
    return array


class Variable(KerasVariable):
    """ONNX Runtime backend implementation of Keras Variable.

    It holds a read-only NumPy array that is replaced on assignment.
    """

    def __init__(self, initializer, shape=None, dtype=None, **kwargs):
        if dtype is not None:
            dtype = cap_to_32bit(dtype)
        super().__init__(initializer, shape=shape, dtype=dtype, **kwargs)

    @property
    def value(self):
        if self._value is None:
            with pause_tracing_scope():
                val = super().value
        else:
            val = super().value
        if tracing.is_symbolic(val) or isinstance(val, ONNXTensor):
            return val
        if isinstance(val, np.ndarray):
            return ONNXTensor(val, copy=False)
        return convert_to_tensor(val, dtype=self._dtype)

    def _initialize_with_initializer(self, initializer):
        with pause_tracing_scope():
            super()._initialize_with_initializer(initializer)

    def _initialize(self, value):
        global _ASSIGNMENT_COUNT
        _ASSIGNMENT_COUNT += 1
        self._version = _ASSIGNMENT_COUNT
        self._dtype = cap_to_32bit(self._dtype)
        self._value = _frozen(value, self._dtype)

    def _direct_assign(self, value):
        global _ASSIGNMENT_COUNT
        _ASSIGNMENT_COUNT += 1
        self._version = _ASSIGNMENT_COUNT
        self._dtype = cap_to_32bit(self._dtype)
        self._value = _frozen(value, self._dtype)

    def _convert_to_tensor(self, value, dtype=None):
        return convert_to_tensor(
            value, dtype=dtype or getattr(self, "_dtype", None)
        )

    def __array__(self, dtype=None, *, copy=None):
        np_dt = None if dtype is None else to_numpy_dtype(dtype)
        if copy is not None:
            return self.value.__array__(np_dt, copy=copy)
        return self.value.__array__(np_dt)
