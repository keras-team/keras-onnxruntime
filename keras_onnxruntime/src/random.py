import numpy as np
from keras.src.random.seed_generator import SeedGenerator
from keras.src.random.seed_generator import draw_seed
# Not used here: Keras looks `make_default_seed` up on this module by name.
from keras.src.random.seed_generator import make_default_seed

from .core import make_unimplemented_getattr

def normal(shape, mean=0.0, stddev=1.0, dtype=None, seed=None):
    dtype = dtype or "float32"
    seed_val = draw_seed(seed)
    rng = np.random.default_rng(seed_val)
    return rng.normal(loc=mean, scale=stddev, size=shape).astype(dtype)

def uniform(shape, minval=0.0, maxval=1.0, dtype=None, seed=None):
    dtype = dtype or "float32"
    seed_val = draw_seed(seed)
    rng = np.random.default_rng(seed_val)
    return rng.uniform(low=minval, high=maxval, size=shape).astype(dtype)

def dropout(x, rate, noise_shape=None, seed=None):
    if rate == 0.0:
        return x
    seed_val = draw_seed(seed)
    rng = np.random.default_rng(seed_val)
    shape = noise_shape or x.shape
    keep_prob = 1.0 - rate
    mask = rng.binomial(1, keep_prob, size=shape)
    return (x * mask) / keep_prob

__getattr__ = make_unimplemented_getattr("random")
