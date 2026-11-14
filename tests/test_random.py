import keras
import numpy as np

def test_normal():
    res = keras.random.normal(shape=(2, 2), seed=42)
    assert res.shape == (2, 2)

def test_uniform():
    res = keras.random.uniform(shape=(3, 3), seed=1337)
    assert res.shape == (3, 3)

def test_dropout():
    x = keras.ops.convert_to_tensor(np.ones((100, 100)))
    res = keras.random.dropout(x, rate=0.2, seed=42)
    # Average should be roughly 1.0 because of the scaling
    assert 0.9 < np.mean(res) < 1.1
