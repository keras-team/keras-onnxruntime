# Basic structures for Keras backend

from . import ops
from . import random
from . import numpy
from . import nn
from . import math
from . import distribution_lib

from .core import convert_to_tensor
from .core import convert_to_numpy
from .core import is_tensor
from .core import shape
from .core import cast
from .core import compute_output_spec
from .variable import Variable

SUPPORTS_GRADIENT = False
SUPPORTS_COMPLEX_DTYPES = False
SUPPORTS_RAGGED_TENSORS = False
SUPPORTS_SPARSE_TENSORS = False
IS_THREAD_SAFE = True

class name_scope:
    def __init__(self, *args, **kwargs):
        pass
    def __enter__(self):
        return self
    def __exit__(self, *args, **kwargs):
        pass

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
    "distribution_lib",
    "ops",
    "numpy",
    "nn",
    "math",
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
