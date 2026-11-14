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

def test_variable_keeps_its_own_copy_of_assigned_arrays():
    initial = np.array([1.0, 2.0], "float32")
    v = keras.Variable(initial)
    assigned = np.array([3.0, 4.0], "float32")
    v.assign(assigned)

    # The caller's arrays stay writable and no longer affect the variable.
    initial[0] = 100.0
    assigned[0] = 100.0
    assert np.array_equal(v.numpy(), np.array([3.0, 4.0]))

    # `numpy()` hands out a copy the caller may change.
    copy = v.numpy()
    copy[0] = 100.0
    assert np.array_equal(v.numpy(), np.array([3.0, 4.0]))
