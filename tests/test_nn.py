import keras
import numpy as np
from keras_onnxruntime.src.nn import relu, sigmoid, softmax, gelu

def test_relu():
    x = keras.ops.convert_to_tensor([-1.0, 0.0, 1.0])
    res = keras.ops.relu(x)
    assert np.array_equal(res, np.array([0.0, 0.0, 1.0]))

def test_sigmoid():
    x = keras.ops.convert_to_tensor([0.0])
    res = keras.ops.sigmoid(x)
    assert np.array_equal(res, np.array([0.5]))

def test_softmax():
    x = keras.ops.convert_to_tensor([0.0, 0.0])
    res = keras.ops.softmax(x)
    assert np.allclose(res, np.array([0.5, 0.5]))
