import math

import numpy as np
from keras.src.backend.common import is_float_dtype
from keras.src.backend.common import standardize_dtype
from keras.src.backend.config import floatx
# Re-exported here: Keras looks `SeedGenerator` and `make_default_seed` up on `backend.random`.
from keras.src.random.seed_generator import SeedGenerator  # noqa: F401
from keras.src.random.seed_generator import draw_seed
from keras.src.random.seed_generator import make_default_seed  # noqa: F401

from . import numpy as numpy_ops
from .compiler import tensor as tracing
from .core import make_unimplemented_getattr


def _normalize_shape(shape):
    if isinstance(shape, (int, np.integer)):
        return (int(shape),)
    return tuple(int(d) for d in shape)


def normal(shape, mean=0.0, stddev=1.0, dtype=None, seed=None):
    dtype = standardize_dtype(dtype or floatx())
    if not is_float_dtype(dtype):
        raise ValueError(
            f"`normal` requires a floating point `dtype`, got {dtype}."
        )
    shape = _normalize_shape(shape)
    seed_val = draw_seed(seed)
    rng = np.random.default_rng(seed_val)
    return rng.normal(loc=mean, scale=stddev, size=shape).astype(dtype)


def truncated_normal(shape, mean=0.0, stddev=1.0, dtype=None, seed=None):
    dtype = standardize_dtype(dtype or floatx())
    if not is_float_dtype(dtype):
        raise ValueError(
            "`truncated_normal` requires a floating point `dtype`, "
            f"got {dtype}."
        )
    if stddev < 0:
        raise ValueError(f"`stddev` must be non-negative, got {stddev}.")
    shape = _normalize_shape(shape)
    seed_val = draw_seed(seed)
    rng = np.random.default_rng(seed_val)
    flat_size = math.prod(shape)
    if flat_size == 0:
        return np.empty(shape, dtype=dtype)
    if stddev == 0.0:
        return np.full(shape, mean, dtype=dtype)
    collected = []
    total = 0
    batch_size = max(flat_size * 2, 16)
    while total < flat_size:
        z = rng.normal(loc=0.0, scale=1.0, size=batch_size)
        valid = z[(z >= -2.0) & (z <= 2.0)]
        if valid.size:
            collected.append(valid)
            total += valid.size
    samples = np.concatenate(collected)[:flat_size]
    return (samples * stddev + mean).astype(dtype).reshape(shape)


def uniform(shape, minval=0.0, maxval=1.0, dtype=None, seed=None):
    dtype = standardize_dtype(dtype or floatx())
    if not is_float_dtype(dtype):
        raise ValueError(
            f"`uniform` requires a floating point `dtype`, got {dtype}."
        )
    shape = _normalize_shape(shape)
    seed_val = draw_seed(seed)
    rng = np.random.default_rng(seed_val)
    return rng.uniform(low=minval, high=maxval, size=shape).astype(dtype)


def randint(shape, minval, maxval, dtype="int32", seed=None):
    dtype = standardize_dtype(dtype or "int32")
    if "int" not in dtype:
        raise ValueError(f"`randint` requires an integer `dtype`, got {dtype}.")
    shape = _normalize_shape(shape)
    seed_val = draw_seed(seed)
    rng = np.random.default_rng(seed_val)
    return rng.integers(low=minval, high=maxval, size=shape, dtype=dtype)


def dropout(inputs, rate, noise_shape=None, seed=None):
    if rate < 0.0 or rate > 1.0:
        raise ValueError(
            f"`rate` must be in the interval [0, 1], got {rate}."
        )
    if rate == 0.0:
        return inputs if tracing.is_symbolic(inputs) else np.asarray(inputs)
    if rate == 1.0:
        return numpy_ops.zeros_like(inputs)
    if tracing.is_symbolic(inputs):
        raise NotImplementedError(
            "Symbolic `dropout` with `0 < rate < 1` is not implemented yet "
            "for the onnxruntime inference backend."
        )
    arr = np.asarray(inputs)
    seed_val = draw_seed(seed)
    rng = np.random.default_rng(seed_val)
    if noise_shape is None:
        resolved_shape = arr.shape
    else:
        resolved_shape = tuple(
            arr.shape[i] if n is None else int(n)
            for i, n in enumerate(noise_shape)
        )
    keep_prob = 1.0 - rate
    mask = np.broadcast_to(rng.uniform(size=resolved_shape) < keep_prob, arr.shape)
    scaled = (arr / np.array(keep_prob, dtype=arr.dtype)).astype(arr.dtype)
    return np.where(mask, scaled, np.zeros_like(arr))


__getattr__ = make_unimplemented_getattr("random")
