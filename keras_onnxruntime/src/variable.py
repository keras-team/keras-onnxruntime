import numpy as np
from keras.src.backend.common.variables import Variable as KerasVariable

# Bumped on every assignment to any variable. A traced session stores weights
# as constants, so the trainer compares this to know when its session is stale.
_ASSIGNMENT_COUNT = 0

def assignment_count():
    return _ASSIGNMENT_COUNT

def _frozen(value, dtype):
    """A private read-only copy of `value`.

    Writing into the array a variable holds would change the weights without
    an assignment being counted, and a traced session would keep the old
    ones. Making the array read-only turns that into an error.
    """
    array = np.array(value, dtype=dtype)
    array.setflags(write=False)
    return array

class Variable(KerasVariable):
    """
    ONNX Runtime backend implementation of Keras Variable.
    It holds a read-only NumPy array that is replaced on assignment.
    """
    def _initialize(self, value):
        self._value = _frozen(value, self._dtype)

    def _direct_assign(self, value):
        global _ASSIGNMENT_COUNT
        _ASSIGNMENT_COUNT += 1
        self._value = _frozen(value, self._dtype)

    def _convert_to_tensor(self, value, dtype=None):
        return np.asarray(value, dtype=dtype or getattr(self, "_dtype", None))
