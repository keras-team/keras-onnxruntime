import numpy as np
import keras

def convert_to_tensor(x, dtype=None, sparse=False):
    if sparse:
        raise ValueError("Sparse tensors are not supported by the ONNX Runtime backend.")
    
    # If it's already a symbolic KerasTensor during tracing, leave it as is.
    if isinstance(x, keras.KerasTensor):
        return x
    
    # Our underlying eager tensor format is a NumPy array.
    tensor = np.asarray(x)
    
    # Apply type casting if requested.
    if dtype is not None:
        # Keras uses standard string dtypes like 'float32'
        tensor = tensor.astype(dtype)
        
    return tensor

def convert_to_numpy(x):
    if isinstance(x, keras.KerasTensor):
        raise ValueError("Cannot convert a symbolic KerasTensor to a numpy array.")
    return np.asarray(x)

def is_tensor(x):
    if isinstance(x, keras.KerasTensor):
        return True
    return isinstance(x, np.ndarray)

def shape(x):
    return x.shape

def cast(x, dtype):
    return convert_to_tensor(x, dtype=dtype)
