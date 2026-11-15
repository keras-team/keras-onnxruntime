from ..core import cast
from ..core import compute_output_spec
from ..core import cond
from ..core import convert_to_numpy
from ..core import convert_to_tensor
from ..core import custom_gradient
from ..core import device_scope
from ..core import fori_loop
from ..core import is_tensor
from ..core import make_unimplemented_getattr
from ..core import random_seed_dtype
from ..core import remat
from ..core import scatter
from ..core import scatter_update
from ..core import shape
from ..core import slice
from ..core import slice_update
from ..core import stop_gradient
from ..core import switch
from ..core import unstack
from ..core import while_loop


__all__ = [
    "cast",
    "compute_output_spec",
    "cond",
    "convert_to_numpy",
    "convert_to_tensor",
    "custom_gradient",
    "device_scope",
    "fori_loop",
    "is_tensor",
    "random_seed_dtype",
    "remat",
    "scatter",
    "scatter_update",
    "shape",
    "slice",
    "slice_update",
    "stop_gradient",
    "switch",
    "unstack",
    "while_loop",
]

__getattr__ = make_unimplemented_getattr("core")
