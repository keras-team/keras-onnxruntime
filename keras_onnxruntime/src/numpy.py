import numpy as np

def add(x1, x2):
    return np.add(x1, x2)

def subtract(x1, x2):
    return np.subtract(x1, x2)

def multiply(x1, x2):
    return np.multiply(x1, x2)

def divide(x1, x2):
    return np.divide(x1, x2)

def log(x):
    return np.log(x)

def exp(x):
    return np.exp(x)

def sum(x, axis=None, keepdims=False):
    return np.sum(x, axis=axis, keepdims=keepdims)

def mean(x, axis=None, keepdims=False):
    return np.mean(x, axis=axis, keepdims=keepdims)

def max(x, axis=None, keepdims=False):
    return np.max(x, axis=axis, keepdims=keepdims)

def min(x, axis=None, keepdims=False):
    return np.min(x, axis=axis, keepdims=keepdims)

def reshape(x, new_shape):
    return np.reshape(x, new_shape)

def transpose(x, axes=None):
    return np.transpose(x, axes)

def expand_dims(x, axis):
    return np.expand_dims(x, axis)

def squeeze(x, axis=None):
    return np.squeeze(x, axis=axis)

def matmul(x1, x2):
    return np.matmul(x1, x2)

def __getattr__(name):
    def dummy(*args, **kwargs):
        pass
    return dummy
