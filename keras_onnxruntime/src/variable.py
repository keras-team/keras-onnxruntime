import numpy as np
from keras.src.backend.common.variables import Variable as KerasVariable

from .compiler.tensor import pause_tracing_scope
from .compiler.tensor import to_numpy_dtype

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
    """
    ONNX Runtime backend implementation of Keras Variable.
    It holds a read-only NumPy array that is replaced on assignment.
    """
    @property
    def value(self):
        if self._value is None:
            with pause_tracing_scope():
                return super().value
        return super().value

    def _initialize_with_initializer(self, initializer):
        with pause_tracing_scope():
            super()._initialize_with_initializer(initializer)

    def _initialize(self, value):
        global _ASSIGNMENT_COUNT
        _ASSIGNMENT_COUNT += 1
        self._version = _ASSIGNMENT_COUNT
        self._value = _frozen(value, self._dtype)

    def _direct_assign(self, value):
        global _ASSIGNMENT_COUNT
        _ASSIGNMENT_COUNT += 1
        self._version = _ASSIGNMENT_COUNT
        self._value = _frozen(value, self._dtype)

    def _convert_to_tensor(self, value, dtype=None):
        target_dtype = dtype or getattr(self, "_dtype", None)
        return np.asarray(
            value,
            dtype=None if target_dtype is None else to_numpy_dtype(target_dtype),
        )
