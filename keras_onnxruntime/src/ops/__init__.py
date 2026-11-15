from .. import math
from .. import nn
from .. import numpy
from ..core import cast
from ..core import cond
from ..core import convert_to_numpy
from ..core import convert_to_tensor
from ..core import is_tensor
from ..core import make_unimplemented_getattr
from ..core import random_seed_dtype
from ..core import shape
from ..core import slice
from ..core import slice_update
from ..core import while_loop
from . import core


class _UnimplementedModule:
    """Stands in for an op module that has no ops yet."""

    def __init__(self, name):
        self._missing = make_unimplemented_getattr(name)

    def __getattr__(self, name):
        return self._missing(name)


image = _UnimplementedModule("image")
linalg = _UnimplementedModule("linalg")

__all__ = [
    "math",
    "numpy",
    "nn",
    "core",
    "image",
    "linalg",
    "random_seed_dtype",
    "convert_to_tensor",
    "convert_to_numpy",
    "is_tensor",
    "shape",
    "cast",
    "slice",
    "slice_update",
    "while_loop",
    "cond",
]
