from .. import numpy
from .. import nn
from . import core
from ..core import make_unimplemented_getattr

class _UnimplementedModule:
    """Stands in for an op module that has no ops yet."""
    def __init__(self, name):
        self._missing = make_unimplemented_getattr(name)

    def __getattr__(self, name):
        return self._missing(name)

math = _UnimplementedModule("math")
image = _UnimplementedModule("image")
linalg = _UnimplementedModule("linalg")
from ..core import random_seed_dtype
from ..core import convert_to_tensor
from ..core import convert_to_numpy
from ..core import is_tensor
from ..core import shape
from ..core import cast
from ..core import slice
