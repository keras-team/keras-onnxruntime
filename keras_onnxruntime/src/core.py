import numpy as np

def _is_keras_tensor(x):
    return x.__class__.__name__ == "KerasTensor"

def convert_to_tensor(x, dtype=None, sparse=None, ragged=None):
    if sparse:
        raise ValueError("Sparse tensors are not supported by the ONNX Runtime backend.")
    if ragged:
        raise ValueError("Ragged tensors are not supported by the ONNX Runtime backend.")
    
    if _is_keras_tensor(x):
        return x
    
    tensor = np.asarray(x)
    
    if dtype is not None:
        tensor = tensor.astype(dtype)
        
    return tensor

def convert_to_numpy(x):
    if _is_keras_tensor(x):
        raise ValueError("Cannot convert a symbolic KerasTensor to a numpy array.")
    return np.asarray(x)

def is_tensor(x):
    if _is_keras_tensor(x):
        return True
    return isinstance(x, np.ndarray)

def shape(x):
    return x.shape

def cast(x, dtype):
    return convert_to_tensor(x, dtype=dtype)

def random_seed_dtype():
    return "int32"
