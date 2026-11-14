from .. import numpy
from .. import nn
from . import core

class _DummyModule:
    def __getattr__(self, name):
        return _DummyModule()
    def __call__(self, *args, **kwargs):
        pass

math = _DummyModule()
image = _DummyModule()
from ..core import random_seed_dtype
from ..core import convert_to_tensor
from ..core import is_tensor
