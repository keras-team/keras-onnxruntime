import keras
import numpy as np

def test_add():
    x = keras.ops.convert_to_tensor([1, 2])
    y = keras.ops.convert_to_tensor([3, 4])
    res = keras.ops.add(x, y)
    assert np.array_equal(res, np.array([4, 6]))

def test_matmul():
    x = keras.ops.convert_to_tensor([[1, 2]])
    y = keras.ops.convert_to_tensor([[3], [4]])
    res = keras.ops.matmul(x, y)
    assert np.array_equal(res, np.array([[11]]))

def test_reshape():
    x = keras.ops.convert_to_tensor([1, 2, 3, 4])
    res = keras.ops.reshape(x, (2, 2))
    assert res.shape == (2, 2)
    assert np.array_equal(res, np.array([[1, 2], [3, 4]]))
