from keras_onnxruntime.src.ops import core
from keras_onnxruntime.src.ops import image
from keras_onnxruntime.src.ops import linalg
from keras_onnxruntime.src.ops import math
from keras_onnxruntime.src.ops import nn
from keras_onnxruntime.src.ops import numpy
from keras_onnxruntime.src.tensor import wrap_module_eager_outputs

wrap_module_eager_outputs(
    core,
    exclude=(
        "cap_to_32bit",
        "is_tensor",
        "convert_to_numpy",
        "shape",
        "compute_output_spec",
        "device_scope",
        "grad",
        "custom_gradient",
        "remat",
    ),
)
for _ops_mod in (image, linalg, math, nn, numpy):
    wrap_module_eager_outputs(_ops_mod)

from keras_onnxruntime.src.ops.core import associative_scan  # noqa: E402
from keras_onnxruntime.src.ops.core import cast  # noqa: E402
from keras_onnxruntime.src.ops.core import cond  # noqa: E402
from keras_onnxruntime.src.ops.core import convert_to_numpy  # noqa: E402
from keras_onnxruntime.src.ops.core import convert_to_tensor  # noqa: E402
from keras_onnxruntime.src.ops.core import custom_gradient  # noqa: E402
from keras_onnxruntime.src.ops.core import fori_loop  # noqa: E402
from keras_onnxruntime.src.ops.core import grad  # noqa: E402
from keras_onnxruntime.src.ops.core import is_tensor  # noqa: E402
from keras_onnxruntime.src.ops.core import map  # noqa: E402
from keras_onnxruntime.src.ops.core import remat  # noqa: E402
from keras_onnxruntime.src.ops.core import scan  # noqa: E402
from keras_onnxruntime.src.ops.core import scatter  # noqa: E402
from keras_onnxruntime.src.ops.core import scatter_update  # noqa: E402
from keras_onnxruntime.src.ops.core import shape  # noqa: E402
from keras_onnxruntime.src.ops.core import slice  # noqa: E402
from keras_onnxruntime.src.ops.core import slice_update  # noqa: E402
from keras_onnxruntime.src.ops.core import stop_gradient  # noqa: E402
from keras_onnxruntime.src.ops.core import switch  # noqa: E402
from keras_onnxruntime.src.ops.core import unstack  # noqa: E402
from keras_onnxruntime.src.ops.core import vectorized_map  # noqa: E402
from keras_onnxruntime.src.ops.core import while_loop  # noqa: E402

__all__ = [
    "associative_scan",
    "cast",
    "cond",
    "convert_to_numpy",
    "convert_to_tensor",
    "core",
    "custom_gradient",
    "fori_loop",
    "grad",
    "image",
    "is_tensor",
    "linalg",
    "map",
    "math",
    "nn",
    "numpy",
    "remat",
    "scan",
    "scatter",
    "scatter_update",
    "shape",
    "slice",
    "slice_update",
    "stop_gradient",
    "switch",
    "unstack",
    "vectorized_map",
    "while_loop",
]
