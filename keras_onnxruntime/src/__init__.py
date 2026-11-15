# Basic structures for Keras backend

from keras.src.backend.common.name_scope import name_scope

from . import distribution_lib
from . import image
from . import linalg
from . import math
from . import nn
from . import numpy
from . import ops
from . import random
from . import rnn
from .core import cast
from .core import compute_output_spec
from .core import convert_to_numpy
from .core import convert_to_tensor
from .core import is_tensor
from .core import shape
from .variable import Variable

SUPPORTS_GRADIENT = False
SUPPORTS_COMPLEX_DTYPES = False
SUPPORTS_RAGGED_TENSORS = False
SUPPORTS_SPARSE_TENSORS = False
IS_THREAD_SAFE = True


class device_scope:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args, **kwargs):
        pass


__all__ = [
    "Variable",
    "name_scope",
    "device_scope",
    "random",
    "rnn",
    "distribution_lib",
    "ops",
    "numpy",
    "nn",
    "math",
    "linalg",
    "image",
    "convert_to_tensor",
    "convert_to_numpy",
    "is_tensor",
    "shape",
    "cast",
    "compute_output_spec",
    "SUPPORTS_GRADIENT",
    "SUPPORTS_COMPLEX_DTYPES",
    "SUPPORTS_RAGGED_TENSORS",
    "SUPPORTS_SPARSE_TENSORS",
    "IS_THREAD_SAFE",
]
