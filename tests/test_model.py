import keras
import numpy as np

def test_sequential_predict():
    model = keras.Sequential([
        keras.layers.Dense(2, input_shape=(3,))
    ])
    
    x = np.random.uniform(size=(1, 3)).astype("float32")
    y = model.predict(x)
    
    assert y.shape == (1, 2)
