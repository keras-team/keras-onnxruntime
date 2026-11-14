import keras
import numpy as np

def test_convert_to_tensor():
    x = [1, 2, 3]
    tensor = keras.ops.convert_to_tensor(x)
    assert isinstance(tensor, np.ndarray)
    assert np.array_equal(tensor, np.array([1, 2, 3]))

def test_convert_to_numpy():
    x = keras.ops.convert_to_tensor([1, 2, 3])
    arr = keras.ops.convert_to_numpy(x)
    assert isinstance(arr, np.ndarray)
    assert np.array_equal(arr, np.array([1, 2, 3]))

def test_variable():
    v = keras.Variable([1.0, 2.0])
    assert v.shape == (2,)
    assert np.array_equal(v.numpy(), np.array([1.0, 2.0]))
