from keras.src.backend.common.name_scope import name_scope

from keras_onnxruntime.src import ops
from keras_onnxruntime.src import random
from keras_onnxruntime.src import rnn
from keras_onnxruntime.src.ops.core import compute_output_spec
from keras_onnxruntime.src.ops.core import device_scope
from keras_onnxruntime.src.variable import Variable

SUPPORTS_SPARSE_TENSORS = False
SUPPORTS_RAGGED_TENSORS = False
SUPPORTS_COMPLEX_DTYPES = False
SUPPORTS_GRADIENT = False
IS_THREAD_SAFE = True

distribution_lib = None

__all__ = [
    "IS_THREAD_SAFE",
    "SUPPORTS_COMPLEX_DTYPES",
    "SUPPORTS_GRADIENT",
    "SUPPORTS_RAGGED_TENSORS",
    "SUPPORTS_SPARSE_TENSORS",
    "Variable",
    "compute_output_spec",
    "device_scope",
    "distribution_lib",
    "name_scope",
    "ops",
    "random",
    "rnn",
]
