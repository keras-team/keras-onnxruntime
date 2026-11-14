import numpy as np
from keras.src.backend.common.variables import Variable as KerasVariable

class Variable(KerasVariable):
    """
    ONNX Runtime backend implementation of Keras Variable.
    In eager mode, it wraps a NumPy array which can be mutated.
    """
    def _initialize(self, value):
        self._value = np.asarray(value, dtype=self._dtype)

    def _direct_assign(self, value):
        self._value = np.asarray(value, dtype=self._dtype)

    def _convert_to_tensor(self, value, dtype=None):
        return np.asarray(value, dtype=dtype or getattr(self, "_dtype", None))

    @property
    def value(self):
        return self._value

    def numpy(self):
        return np.array(self._value)

    @property
    def shape(self):
        return self._value.shape
