import keras
import numpy as np
import pytest

def test_sequential_predict():
    model = keras.Sequential([
        keras.layers.Dense(2, input_shape=(3,))
    ])
    
    x = np.random.uniform(size=(1, 3)).astype("float32")
    y = model.predict(x)
    
    assert y.shape == (1, 2)


def _dense(layer, x):
    kernel, bias = layer.get_weights()
    return x @ kernel + bias


def test_functional_two_inputs_two_outputs_predict():
    a = keras.Input((3,))
    b = keras.Input((2,))
    joined = keras.layers.Concatenate()([a, b])
    hidden = keras.layers.Dense(4, activation="relu")
    head = keras.layers.Dense(2)
    hidden_out = hidden(joined)
    model = keras.Model([a, b], [hidden_out, head(hidden_out)])

    xa = np.random.uniform(-1, 1, size=(5, 3)).astype("float32")
    xb = np.random.uniform(-1, 1, size=(5, 2)).astype("float32")
    y_hidden, y_head = model.predict([xa, xb])

    expected_hidden = np.maximum(_dense(hidden, np.concatenate([xa, xb], 1)), 0)
    np.testing.assert_allclose(y_hidden, expected_hidden, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        y_head, _dense(head, expected_hidden), rtol=1e-5, atol=1e-6
    )


def test_functional_true_divide_and_negative_and_variable_division():
    inp = keras.Input((3,))
    model = keras.Model(inp, [inp / 2.0, 2.0 / (inp + 4.0), -inp])
    x = np.array([[2.0, -4.0, 6.0], [1.0, 0.0, -3.0]], "float32")
    y_div, y_rdiv, y_neg = model.predict(x)
    np.testing.assert_allclose(y_div, x / 2.0, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y_rdiv, 2.0 / (x + 4.0), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y_neg, -x, rtol=1e-6, atol=1e-6)

    v = keras.Variable([2.0, 4.0, 6.0])
    denom = np.array([1.0, 2.0, 3.0], "float32")
    np.testing.assert_allclose(v / denom, np.array([2.0, 2.0, 2.0], "float32"))
    np.testing.assert_allclose(12.0 / v, np.array([6.0, 3.0, 2.0], "float32"))


def test_subclassed_model_predict_matches_eager_call():
    class Subclassed(keras.Model):
        def __init__(self):
            super().__init__()
            self.dense = keras.layers.Dense(3, activation="sigmoid")

        def call(self, x):
            pair = keras.ops.stack([x, x * 2.0], axis=1)
            tiled = keras.ops.tile(pair, (1, 1, 2))
            return self.dense(keras.ops.concatenate([pair, tiled], axis=-1))

    model = Subclassed()
    x = np.random.uniform(-1, 1, size=(4, 2)).astype("float32")
    eager = model(x)
    assert isinstance(eager, np.ndarray)
    np.testing.assert_allclose(model.predict(x), eager, rtol=1e-5, atol=1e-6)


def test_layer_without_shape_inference_is_traced_for_its_output_spec():
    class Doubler(keras.layers.Layer):
        def call(self, x):
            return keras.ops.concatenate([x, x], axis=-1)

    inputs = keras.Input((3,))
    doubled = Doubler()(inputs)
    assert doubled.shape == (None, 6)
    dense = keras.layers.Dense(2)
    model = keras.Model(inputs, dense(doubled))

    x = np.random.uniform(-1, 1, size=(2, 3)).astype("float32")
    expected = _dense(dense, np.concatenate([x, x], axis=-1))
    np.testing.assert_allclose(model.predict(x), expected, rtol=1e-5, atol=1e-6)


def test_predict_reuses_session_across_batch_sizes():
    dense = keras.layers.Dense(2)
    model = keras.Sequential([keras.Input((3,)), dense])
    one = np.random.uniform(size=(1, 3)).astype("float32")
    many = np.random.uniform(size=(7, 3)).astype("float32")

    np.testing.assert_allclose(model.predict(one), _dense(dense, one), rtol=1e-5, atol=1e-6)
    session = model._ort_session
    np.testing.assert_allclose(model.predict(many), _dense(dense, many), rtol=1e-5, atol=1e-6)
    assert model._ort_session is session


def test_predict_uses_new_weights_after_they_change():
    dense = keras.layers.Dense(2)
    model = keras.Sequential([keras.Input((3,)), dense])
    x = np.random.uniform(size=(2, 3)).astype("float32")
    before = model.predict(x)

    kernel, bias = dense.get_weights()
    dense.set_weights([kernel * 2.0, bias + 1.0])

    after = model.predict(x)
    np.testing.assert_allclose(after, _dense(dense, x), rtol=1e-5, atol=1e-6)
    assert not np.allclose(after, before)


def _model_from(fn):
    """A subclassed model without weights whose `call` is `fn`."""

    class FunctionModel(keras.Model):
        def call(self, inputs):
            return fn(inputs)

    return FunctionModel()


def _uniform(*shape):
    return np.random.uniform(0.5, 1.5, size=shape).astype("float32")


def test_predict_accepts_float64_input():
    dense = keras.layers.Dense(2)
    model = keras.Sequential([keras.Input((3,)), dense])
    x = np.random.uniform(size=(4, 3))
    assert x.dtype == "float64"

    y = model.predict(x)

    assert y.dtype == "float32"
    np.testing.assert_allclose(y, _dense(dense, x.astype("float32")), rtol=1e-5, atol=1e-6)


def test_flatten_and_reshape_layers_predict():
    dense = keras.layers.Dense(2)
    model = keras.Sequential(
        [
            keras.Input((3, 4)),
            keras.layers.Reshape((2, 6)),
            keras.layers.Flatten(),
            dense,
        ]
    )
    for batch in (1, 5):
        x = _uniform(batch, 3, 4)
        np.testing.assert_allclose(
            model.predict(x), _dense(dense, x.reshape(batch, 12)), rtol=1e-5, atol=1e-6
        )


def test_comparisons_where_and_indexing_in_model_predict():
    def call(x):
        cls = x[:, 0, :]
        positive = (cls > 0.0) & (cls != -1.0)
        clipped = keras.ops.where(positive, cls ** 2.0, keras.ops.abs(cls))
        eq_zero = keras.ops.cast(cls == 0.0, "float32")
        return clipped + eq_zero

    model = _model_from(call)
    x = np.array(
        [[[0.0, 2.0, -3.0], [9.0, 9.0, 9.0]], [[-1.0, -4.0, 0.5], [1.0, 2.0, 3.0]]],
        dtype="float32",
    )
    cls = x[:, 0, :]
    expected = np.where((cls > 0.0) & (cls != -1.0), cls ** 2.0, np.abs(cls)) + (
        cls == 0.0
    ).astype("float32")
    np.testing.assert_allclose(model.predict(x), expected, rtol=1e-5, atol=1e-6)


def test_functional_einsum_dense_masked_softmax_and_top_k():
    tokens = keras.Input((4, 6))
    mask = keras.Input((4,), dtype="int32")
    einsum_dense = keras.layers.EinsumDense("bsd,dh->bsh", output_shape=(4, 5), bias_axes="h")
    projected = einsum_dense(tokens)
    scores = keras.ops.einsum("bsh,bth->bst", projected, projected)
    attn_mask = mask[:, None, :] > 0
    probs = keras.layers.Softmax(axis=-1)(scores, mask=attn_mask)
    top_vals, top_idx = keras.ops.top_k(probs, k=2)
    model = keras.Model([tokens, mask], [probs, top_vals, top_idx])

    for batch in (1, 3):
        x = _uniform(batch, 4, 6)
        m = np.ones((batch, 4), dtype="int32")
        m[:, -1] = 0
        y_probs, y_vals, y_idx = model.predict([x, m])

        w, b = einsum_dense.get_weights()
        proj_np = np.einsum("bsd,dh->bsh", x, w) + b
        scores_np = np.einsum("bsh,bth->bst", proj_np, proj_np)
        masked_np = np.where(m[:, None, :] > 0, scores_np, -1e9)
        exp_np = np.exp(masked_np - np.max(masked_np, axis=-1, keepdims=True))
        probs_np = exp_np / np.sum(exp_np, axis=-1, keepdims=True)
        np.testing.assert_allclose(y_probs, probs_np, rtol=1e-5, atol=1e-6)
        assert y_idx.dtype == np.int32
        np.testing.assert_allclose(
            y_vals, np.sort(probs_np, axis=-1)[..., ::-1][..., :2], rtol=1e-5, atol=1e-6
        )


def test_predict_retraces_when_dict_keys_change():
    def call(inputs):
        if "scale" in inputs:
            return inputs["x"] * inputs["scale"]
        return inputs["x"] + inputs["offset"]

    model = _model_from(call)
    a, b = _uniform(2, 3), _uniform(2, 3)
    np.testing.assert_allclose(model.predict({"x": a, "scale": b}), a * b, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(model.predict({"x": a, "offset": b}), a + b, rtol=1e-6, atol=1e-6)


def test_predict_retraces_when_input_nesting_changes():
    def call(inputs):
        if len(inputs) == 2:
            (a, b), c = inputs
            return a - b + c
        a, b, c = inputs
        return a * b * c

    model = _model_from(call)
    a, b, c = _uniform(2, 3), _uniform(2, 3), _uniform(2, 3)
    np.testing.assert_allclose(model.predict(((a, b), c)), a - b + c, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(model.predict((a, b, c)), a * b * c, rtol=1e-6, atol=1e-6)


def test_predict_retraces_when_input_shape_dtype_or_rank_changes():
    # Each call differs from the one before it in exactly one respect.
    model = _model_from(lambda x: keras.ops.sum(x * 2, axis=-1))

    narrow, wide = _uniform(2, 3), _uniform(2, 5)
    np.testing.assert_allclose(model.predict(narrow), (narrow * 2).sum(-1), rtol=1e-6, atol=1e-6)
    # Shape only.
    np.testing.assert_allclose(model.predict(wide), (wide * 2).sum(-1), rtol=1e-6, atol=1e-6)
    # Dtype only.
    ints = np.arange(10, dtype="int32").reshape(2, 5)
    y = model.predict(ints)
    assert y.dtype == "int32"
    np.testing.assert_array_equal(y, (ints * 2).sum(-1))

    # Rank only: a vector and a scalar have the same dtype and the same
    # (empty) non-batch dimensions.
    doubling = _model_from(lambda x: x * 2.0)
    vector = np.array([1.0, 2.0, 3.0], "float32")
    np.testing.assert_allclose(doubling.predict(vector), vector * 2)
    np.testing.assert_allclose(doubling.predict(np.float32(3.0)), 6.0)


def test_predict_follows_layers_added_and_removed():
    first, second = keras.layers.Dense(4), keras.layers.Dense(2)
    model = keras.Sequential([keras.Input((3,)), first])
    x = _uniform(2, 3)
    np.testing.assert_allclose(model.predict(x), _dense(first, x), rtol=1e-5, atol=1e-6)

    model.add(second)
    np.testing.assert_allclose(
        model.predict(x), _dense(second, _dense(first, x)), rtol=1e-5, atol=1e-6
    )

    model.pop()
    np.testing.assert_allclose(model.predict(x), _dense(first, x), rtol=1e-5, atol=1e-6)


def test_predict_follows_layers_added_to_a_nested_model():
    first, second = keras.layers.Dense(4), keras.layers.Dense(2)
    inner = keras.Sequential([keras.Input((3,)), first])
    model = keras.Sequential([keras.Input((3,)), inner])
    x = _uniform(2, 3)
    np.testing.assert_allclose(model.predict(x), _dense(first, x), rtol=1e-5, atol=1e-6)

    inner.add(second)
    np.testing.assert_allclose(
        model.predict(x), _dense(second, _dense(first, x)), rtol=1e-5, atol=1e-6
    )


def test_predict_traces_in_inference_mode():
    model = keras.Sequential([keras.Input((3,)), keras.layers.Dropout(0.9)])
    x = _uniform(4, 3)
    np.testing.assert_array_equal(model.predict(x), x)


def test_predict_keeps_output_structure_and_none_outputs():
    model = _model_from(
        lambda x: {"double": x * 2.0, "nothing": None, "pair": (x, x + 1.0)}
    )
    x = _uniform(2, 3)

    y = model.predict(x)

    assert set(y) == {"double", "nothing", "pair"}
    assert y["nothing"] is None
    np.testing.assert_allclose(y["double"], x * 2.0, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y["pair"][0], x, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y["pair"][1], x + 1.0, rtol=1e-6, atol=1e-6)


def test_weights_cannot_be_changed_in_place():
    dense = keras.layers.Dense(2)
    model = keras.Sequential([keras.Input((3,)), dense])
    x = _uniform(2, 3)
    model.predict(x)

    # A write into the array would bypass the session cache, so it is an error.
    with pytest.raises(ValueError, match="read-only"):
        dense.kernel.value[...] = 0.0
    with pytest.raises(ValueError, match="read-only"):
        np.multiply(dense.kernel.value, 2.0, out=dense.kernel.value)

    dense.kernel.assign(np.zeros((3, 2), "float32"))
    np.testing.assert_allclose(
        model.predict(x), np.broadcast_to(dense.bias.numpy(), (2, 2))
    )
