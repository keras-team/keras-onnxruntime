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

def test_zeros_and_ones():
    zeros = keras.ops.zeros((2, 3))
    ones = keras.ops.ones((2, 3), dtype="int32")
    assert zeros.dtype == "float32" and ones.dtype == "int32"
    assert np.array_equal(zeros, np.zeros((2, 3)))
    assert np.array_equal(ones, np.ones((2, 3)))

def test_dense_bias_starts_as_zeros():
    dense = keras.layers.Dense(2)
    dense.build((None, 3))
    assert np.array_equal(dense.bias.numpy(), np.zeros((2,), "float32"))
