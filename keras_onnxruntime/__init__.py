# Basic structures for Keras backend

SUPPORTS_GRADIENT = False
SUPPORTS_COMPLEX_DTYPES = False
SUPPORTS_RAGGED_TENSORS = False
SUPPORTS_SPARSE_TENSORS = False
IS_THREAD_SAFE = False

class Variable:
    def __init__(self, *args, **kwargs):
        pass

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

from . import ops
from . import random
from . import numpy
from . import nn
from . import distribution_lib

__all__ = [
    "Variable",
    "name_scope",
    "device_scope",
    "random",
    "distribution_lib",
    "ops",
    "numpy",
    "nn",
    "SUPPORTS_GRADIENT",
    "SUPPORTS_COMPLEX_DTYPES",
    "SUPPORTS_RAGGED_TENSORS",
    "SUPPORTS_SPARSE_TENSORS",
    "IS_THREAD_SAFE",
]
