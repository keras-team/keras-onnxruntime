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


def test_cnn_deconv_pooling_and_batchnorm_model_predict():
    inp = keras.Input((12, 12, 3))
    h = keras.layers.ZeroPadding2D(padding=((1, 2), (2, 1)))(inp)
    h = keras.layers.Conv2D(6, kernel_size=3, strides=2, padding="same", activation="silu")(h)
    h = keras.layers.BatchNormalization()(h)
    h = keras.layers.DepthwiseConv2D(kernel_size=3, depth_multiplier=2, padding="same")(h)
    h = keras.layers.SeparableConv2D(8, kernel_size=3, padding="valid", activation="leaky_relu")(h)
    h = keras.layers.MaxPooling2D(pool_size=2, padding="same")(h)
    h = keras.layers.Conv2DTranspose(4, kernel_size=3, strides=2, padding="same", activation="elu")(h)
    h = keras.layers.AveragePooling2D(pool_size=2, padding="valid")(h)
    out = keras.layers.GlobalAveragePooling2D()(h)
    model = keras.Model(inp, out)

    bn = next(layer for layer in model.layers if isinstance(layer, keras.layers.BatchNormalization))
    bn.moving_mean.assign(np.linspace(-0.5, 0.5, 6, dtype="float32"))
    bn.moving_variance.assign(np.linspace(0.5, 1.5, 6, dtype="float32"))

    for batch in (1, 4, 0):
        img = np.random.default_rng(batch + 7).normal(size=(batch, 12, 12, 3)).astype("float32")
        predicted = model.predict(img)
        expected = np.asarray(model(img, training=False))
        assert predicted.shape == expected.shape == (batch, 4)
        np.testing.assert_allclose(predicted, expected, rtol=1e-5, atol=1e-5)


def test_bert_style_encoder_transformer_model_predict():
    vocab_size, max_len, dim, heads = 24, 10, 12, 3

    class DynamicPositionalEmbedding(keras.layers.Layer):
        def __init__(self):
            super().__init__()
            self.pos_emb = keras.layers.Embedding(max_len, dim)

        def call(self, tok_emb):
            seq_len = keras.ops.shape(tok_emb)[1]
            pos_idx = keras.ops.arange(0, seq_len, dtype="int32")
            return tok_emb + self.pos_emb(pos_idx)

    token_ids = keras.Input((None,), dtype="int32")
    padding_mask = keras.Input((None,), dtype="bool")

    tok_emb = keras.layers.Embedding(vocab_size, dim)(token_ids)
    x = keras.layers.LayerNormalization(epsilon=1e-5)(
        DynamicPositionalEmbedding()(tok_emb)
    )

    attn_mask = keras.ops.logical_and(
        padding_mask[:, :, None], padding_mask[:, None, :]
    )
    attn_out = keras.layers.MultiHeadAttention(num_heads=heads, key_dim=dim // heads)(
        x, x, attention_mask=attn_mask
    )
    x = keras.layers.LayerNormalization(epsilon=1e-5)(x + attn_out)
    ffn = keras.layers.Dense(dim * 2, activation="gelu")(x)
    x = keras.layers.LayerNormalization(epsilon=1e-5)(x + keras.layers.Dense(dim)(ffn))
    cls_logits = keras.layers.Dense(2)(x[:, 0, :])
    model = keras.Model([token_ids, padding_mask], cls_logits)

    rng = np.random.default_rng(19)
    for batch, length in ((2, 6), (3, 9), (0, 5)):
        ids = rng.integers(0, vocab_size, size=(batch, length), dtype="int32")
        mask = np.ones((batch, length), dtype=bool)
        if batch > 0:
            mask[:, -1] = False
        pred = model.predict([ids, mask])
        eager = np.asarray(model([ids, mask], training=False))
        assert pred.shape == eager.shape == (batch, 2)
        np.testing.assert_allclose(pred, eager, rtol=1e-5, atol=1e-5)


def test_gemma_style_gqa_rope_rmsnorm_decoder_model_predict():
    vocab_size, dim, q_heads, kv_heads, head_dim = 20, 16, 4, 2, 4

    class GemmaTinyBlock(keras.Model):
        def __init__(self):
            super().__init__()
            self.embed = keras.layers.Embedding(vocab_size, dim)
            self.norm1 = keras.layers.RMSNormalization(epsilon=1e-6)
            self.q_proj = keras.layers.EinsumDense("btd,dnh->btnh", output_shape=(None, q_heads, head_dim))
            self.k_proj = keras.layers.EinsumDense("btd,dkh->btkh", output_shape=(None, kv_heads, head_dim))
            self.v_proj = keras.layers.EinsumDense("btd,dkh->btkh", output_shape=(None, kv_heads, head_dim))
            self.o_proj = keras.layers.EinsumDense("btnh,nhd->btd", output_shape=(None, dim))
            self.norm2 = keras.layers.RMSNormalization(epsilon=1e-6)
            self.gate = keras.layers.Dense(dim * 2)
            self.up = keras.layers.Dense(dim * 2)
            self.down = keras.layers.Dense(dim)

        def _rope(self, x):
            seq_len = keras.ops.shape(x)[1]
            positions = keras.ops.cast(keras.ops.arange(0, seq_len, dtype="int32"), "float32")
            angles = positions[None, :, None, None] * 0.1
            first, second = keras.ops.split(x, 2, axis=-1)
            cos_a, sin_a = keras.ops.cos(angles), keras.ops.sin(angles)
            return keras.ops.concatenate(
                [first * cos_a - second * sin_a, second * cos_a + first * sin_a],
                axis=-1,
            )

        def call(self, token_ids):
            x = self.embed(token_ids)
            h = self.norm1(x)
            q = self._rope(self.q_proj(h))
            k = self._rope(self.k_proj(h))
            v = self.v_proj(h)
            attn = keras.ops.dot_product_attention(q, k, v, is_causal=True)
            x = x + self.o_proj(attn)
            h2 = self.norm2(x)
            ffn = self.down(keras.ops.silu(self.gate(h2)) * self.up(h2))
            return x + ffn

    model = GemmaTinyBlock()
    rng = np.random.default_rng(29)
    for batch, length in ((2, 5), (3, 8)):
        ids = rng.integers(0, vocab_size, size=(batch, length), dtype="int32")
        pred = model.predict(ids)
        eager = np.asarray(model(ids, training=False))
        assert pred.shape == eager.shape == (batch, length, dim)
        np.testing.assert_allclose(pred, eager, rtol=1e-5, atol=1e-5)


def test_predict_supports_batch_size_steps_callbacks_and_predict_step():
    dense = keras.layers.Dense(3)
    dense(np.zeros((1, 4), dtype="float32"))
    model = _model_from(lambda t: {"out": dense(t), "empty": None})

    x = _uniform(7, 4)
    seen_batches = []

    class RecordCallback(keras.callbacks.Callback):
        def on_predict_batch_end(self, batch, logs=None):
            seen_batches.append((batch, logs["out"].shape[0]))

    res = model.predict(x, batch_size=3, verbose=0, callbacks=[RecordCallback()])
    assert seen_batches == [(0, 3), (1, 3), (2, 1)]
    assert res["empty"] is None
    np.testing.assert_allclose(res["out"], _dense(dense, x), rtol=1e-5, atol=1e-6)

    partial = model.predict(x, batch_size=2, steps=2, verbose=0)
    np.testing.assert_allclose(
        partial["out"], _dense(dense, x[:4]), rtol=1e-5, atol=1e-6
    )

    empty_res = model.predict(np.zeros((0, 4), dtype="float32"), batch_size=2, verbose=0)
    assert empty_res["out"].shape == (0, 3) and empty_res["empty"] is None

    class ScaledPredictModel(keras.Model):
        def __init__(self):
            super().__init__()
            self.linear = keras.layers.Dense(2)

        def call(self, inputs):
            return self.linear(inputs)

        def predict_step(self, data):
            return {"scaled": super().predict_step(data) * 3.0}

    sub = ScaledPredictModel()
    xs = _uniform(5, 4)
    np.testing.assert_allclose(
        sub.predict(xs, batch_size=2, verbose=0)["scaled"],
        np.asarray(sub(xs)) * 3.0,
        rtol=1e-5,
        atol=1e-6,
    )
    sub_empty = sub.predict(np.zeros((0, 4), dtype="float32"), batch_size=2, verbose=0)
    assert set(sub_empty) == {"scaled"} and sub_empty["scaled"].shape == (0, 2)

    # Nested Python lists must reach EpochIterator (raising ValueError) rather than flattening to scalars.
    single_inp_model = keras.Sequential([keras.Input((3,)), keras.layers.Dense(2)])
    with pytest.raises(ValueError):
        single_inp_model.predict([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], verbose=0)

    # 0-D scalar outputs per batch concatenate cleanly across multiple batches.
    scalar_out_model = _model_from(lambda t: keras.ops.sum(t))
    xb = np.arange(12, dtype="float32").reshape(6, 2)
    got_scalars = scalar_out_model.predict(xb, batch_size=2, verbose=0)
    np.testing.assert_allclose(
        got_scalars,
        np.array([xb[:2].sum(), xb[2:4].sum(), xb[4:].sum()], dtype="float32"),
        rtol=1e-6,
        atol=1e-6,
    )


def test_external_initializers_zero_copy_non_contiguous_and_reassignment():
    import os

    from onnx import TensorProto

    from keras_onnxruntime.src.compiler.builder import _build_model
    from keras_onnxruntime.src.compiler.tensor import placeholder

    # 1. Weight >= 1 KB uses TensorProto.EXTERNAL; bias < 1 KB stays inline.
    dense = keras.layers.Dense(64, input_shape=(64,))
    model = keras.Sequential([dense])
    x = _uniform(3, 64)
    eager = np.asarray(model(x))

    ph = placeholder((None, 64), "float32")
    proto, _, ext_names, ext_arrays = _build_model(
        [ph], [model(ph)], externalize_min_bytes=1024
    )
    assert len(ext_names) == 1 and len(ext_arrays) == 1
    # 64x64 float32 is 16 KB, yet serialized ModelProto carries zero weight bytes.
    assert len(proto.SerializeToString()) < 2048
    by_name = {init.name: init for init in proto.graph.initializer}
    assert by_name[ext_names[0]].data_location == TensorProto.EXTERNAL
    assert len(by_name[ext_names[0]].raw_data) == 0
    inline_inits = [
        init for name, init in by_name.items() if name not in ext_names
    ]
    assert inline_inits and all(
        init.data_location == TensorProto.DEFAULT for init in inline_inits
    )

    # 2. build_session shares the underlying Variable memory pointer zero-copy.
    pred = model.predict(x, verbose=0)
    np.testing.assert_allclose(pred, eager, rtol=1e-5, atol=1e-6)
    kept_arrays, kept_ort_values = model._ort_session._external_buffers
    assert len(kept_ort_values) == 1
    assert kept_ort_values[0].data_ptr() == dense.kernel._value.ctypes.data

    # 3. Variable reassignment invalidates cache and binds the new buffer.
    dense.kernel.assign(dense.kernel._value * -2.0)
    pred_updated = model.predict(x, verbose=0)
    np.testing.assert_allclose(
        pred_updated, np.asarray(model(x)), rtol=1e-5, atol=1e-6
    )
    assert (
        model._ort_session._external_buffers[1][0].data_ptr()
        == dense.kernel._value.ctypes.data
    )

    # 4. Non-contiguous Fortran-ordered constant >= 1 KB is contiguous-packed.
    base = _uniform(48, 32)
    non_contig = base.T  # shape (32, 48), Fortran-contiguous, 6144 bytes
    assert not non_contig.flags.c_contiguous and non_contig.nbytes >= 1024
    nc_model = _model_from(lambda t: keras.ops.matmul(t, non_contig))
    x_nc = _uniform(4, 32)
    np.testing.assert_allclose(
        nc_model.predict(x_nc, verbose=0),
        x_nc @ non_contig,
        rtol=1e-5,
        atol=1e-5,
    )

    # 5. No temporary weight file was written anywhere in cwd.
    assert not os.path.exists("in_memory_external_weights")


@pytest.mark.large
@pytest.mark.skipif(
    __import__("os").environ.get("RUN_LARGE_TESTS") != "1",
    reason="Set RUN_LARGE_TESTS=1 to allocate >2.14 GiB weight matrix.",
)
def test_over_2gb_protobuf_limit_model_predict():
    inp = keras.Input(shape=(20480,), dtype="float32")
    dense = keras.layers.Dense(28000, use_bias=False, kernel_initializer="zeros")
    model = keras.Model(inp, dense(inp))

    w = np.zeros((20480, 28000), dtype="float32")
    diag = np.arange(20480)
    scales = np.linspace(0.25, 1.75, 20480, dtype="float32")
    w[diag, diag] = scales
    assert w.nbytes > (1 << 31)
    dense.kernel.assign(w)
    del w

    x = np.ones((2, 20480), dtype="float32")
    out = model.predict(x, verbose=0)
    assert out.shape == (2, 28000)
    np.testing.assert_allclose(out[0, :20480], scales, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out[0, 20480:], 0.0, atol=1e-6)


def test_evaluate_test_on_batch_run_eagerly_and_fit_not_implemented():
    inputs = keras.Input((4,))
    outputs = keras.layers.Dense(2)(inputs)
    model = keras.Model(inputs, outputs)
    model.compile(loss="mse", metrics=["mae"])

    x = _uniform(6, 4)
    y = _uniform(6, 2)
    expected_pred = np.asarray(model(x, training=False))
    expected_mse = float(np.mean((y - expected_pred) ** 2))
    expected_mae = float(np.mean(np.abs(y - expected_pred)))

    loss_val, mae_val = model.evaluate(x, y, batch_size=2, verbose=0)
    np.testing.assert_allclose(loss_val, expected_mse, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(mae_val, expected_mae, rtol=1e-5, atol=1e-6)

    as_dict = model.evaluate(x[:2], y[:2], batch_size=2, verbose=0, return_dict=True)
    np.testing.assert_allclose(
        as_dict["loss"],
        float(np.mean((y[:2] - expected_pred[:2]) ** 2)),
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        as_dict["mae"],
        float(np.mean(np.abs(y[:2] - expected_pred[:2]))),
        rtol=1e-5,
        atol=1e-6,
    )

    batch_metrics = model.test_on_batch(x[2:5], y[2:5], return_dict=True)
    np.testing.assert_allclose(
        batch_metrics["loss"],
        float(np.mean((y[2:5] - expected_pred[2:5]) ** 2)),
        rtol=1e-5,
        atol=1e-6,
    )

    # run_eagerly=True executes without building or caching an ORT session.
    eager_model = keras.Sequential([keras.Input((4,)), keras.layers.Dense(2)])
    eager_model.compile(loss="mse", run_eagerly=True)
    eager_out = eager_model.predict(x, verbose=0)
    assert eager_model._ort_session is None
    np.testing.assert_allclose(
        eager_out, np.asarray(eager_model(x)), rtol=1e-5, atol=1e-6
    )
    eager_loss = eager_model.evaluate(x, y, verbose=0)
    np.testing.assert_allclose(
        eager_loss, float(np.mean((y - eager_out) ** 2)), rtol=1e-5, atol=1e-6
    )

    with pytest.raises(NotImplementedError):
        model.fit(x, y, epochs=1, verbose=0)
    with pytest.raises(NotImplementedError):
        model.train_on_batch(x[:2], y[:2])


def test_rnn_lstm_gru_bidirectional_and_masking_predict():
    x = _uniform(3, 5, 4)
    for layer_fn in (
        lambda: keras.layers.SimpleRNN(6, return_sequences=True),
        lambda: keras.layers.SimpleRNN(6, go_backwards=True, unroll=True),
        lambda: keras.layers.LSTM(6, return_sequences=True),
        lambda: keras.layers.GRU(6, return_sequences=False, unroll=True),
        lambda: keras.layers.Bidirectional(
            keras.layers.LSTM(4, return_sequences=True)
        ),
    ):
        inp = keras.Input((5, 4))
        model = keras.Model(inp, layer_fn()(inp))
        eager = np.asarray(model(x, training=False))
        pred = model.predict(x, verbose=0)
        np.testing.assert_allclose(pred, eager, rtol=1e-5, atol=1e-5)

    # Pin go_backwards=True against forward recurrence on time-reversed input.
    inp_f = keras.Input((5, 4))
    fwd_rnn = keras.layers.SimpleRNN(6, go_backwards=False)
    fwd_model = keras.Model(inp_f, fwd_rnn(inp_f))
    inp_b = keras.Input((5, 4))
    bwd_rnn = keras.layers.SimpleRNN(6, go_backwards=True, unroll=True)
    bwd_model = keras.Model(inp_b, bwd_rnn(inp_b))
    bwd_rnn.set_weights(fwd_rnn.get_weights())
    np.testing.assert_allclose(
        bwd_model.predict(x, verbose=0),
        fwd_model.predict(x[:, ::-1, :], verbose=0),
        rtol=1e-5,
        atol=1e-5,
    )

    # Masked sequence RNN (both zero_output_for_mask=False and True).
    x_masked = x.copy()
    x_masked[0, 3:, :] = 0.0
    x_masked[2, 4:, :] = 0.0
    for zero_out in (False, True):
        inp_m = keras.Input((5, 4))
        masked = keras.layers.Masking(mask_value=0.0)(inp_m)
        out_m = keras.layers.GRU(
            5, return_sequences=True, zero_output_for_mask=zero_out
        )(masked)
        m_model = keras.Model(inp_m, out_m)
        pred_m = m_model.predict(x_masked, verbose=0)
        np.testing.assert_allclose(
            pred_m,
            np.asarray(m_model(x_masked, training=False)),
            rtol=1e-5,
            atol=1e-5,
        )
        if zero_out:
            np.testing.assert_allclose(pred_m[0, 3:], 0.0, atol=1e-6)
            np.testing.assert_allclose(pred_m[2, 4:], 0.0, atol=1e-6)
        else:
            np.testing.assert_allclose(pred_m[0, 3], pred_m[0, 2], atol=1e-6)
            np.testing.assert_allclose(pred_m[0, 4], pred_m[0, 2], atol=1e-6)
            np.testing.assert_allclose(pred_m[2, 4], pred_m[2, 3], atol=1e-6)


def test_package_version_and_name_scope():
    import keras_onnxruntime

    assert keras_onnxruntime.__version__ == "0.1.0"
    with keras.name_scope("outer"):
        with keras.name_scope("inner"):
            v = keras.Variable([1.0, 2.0], name="w")
    assert v.path == "outer/inner/w"


def test_new_ops_symbolic_and_eager_onnx_parity():
    import onnx
    from keras import ops

    from keras_onnxruntime.src.compiler.tensor import placeholder

    from .tracing import run_graph

    # 1. prod, divide_no_nan, flip, floor/ceil/round, isnan/isinf/isfinite, diag
    x = np.array([[1.2, -2.5, 0.0], [3.7, -0.5, 4.0]], dtype="float32")
    y = np.array([[2.0, 0.0, 5.0], [0.0, -2.0, 2.0]], dtype="float32")
    ph_x = placeholder((None, 3), "float32")
    ph_y = placeholder((None, 3), "float32")

    for fn in (
        lambda a, b: ops.prod(a, axis=-1),
        lambda a, b: ops.divide_no_nan(a, b),
        lambda a, b: ops.flip(a, axis=-1),
        lambda a, b: ops.floor(a) + ops.ceil(a) + ops.round(a),
        lambda a, b: ops.take_along_axis(
            a, np.array([[2, 0], [1, 2]], dtype="int32"), axis=1
        ),
        lambda a, b: ops.sort(a, axis=-1),
        lambda a, b: ops.argsort(a, axis=-1),
        lambda a, b: ops.linspace(a[:, 0], a[:, 1], num=4, axis=-1),
        lambda a, b: ops.logspace(a[:, 0], a[:, 2], num=3, axis=-1),
        lambda a, b: ops.geomspace(
            ops.abs(a[:, 0]) + 0.5, ops.abs(a[:, 2]) + 1.5, num=4, axis=-1
        ),
    ):
        got, proto = run_graph([ph_x, ph_y], fn(ph_x, ph_y), [x, y])
        onnx.checker.check_model(proto, full_check=True)
        np.testing.assert_allclose(got[0], fn(x, y), rtol=1e-5, atol=1e-5)

    # 2. Signed integer floor_divide & mod (Python floor semantics on negatives) + bitwise shifts
    ia = np.array([[-7, 7, -6], [8, -9, 0]], dtype="int32")
    ib = np.array([[3, -3, 3], [2, 4, 5]], dtype="int32")
    ph_ia = placeholder((None, 3), "int32")
    ph_ib = placeholder((None, 3), "int32")
    for int_fn in (
        lambda a, b: a // b,
        lambda a, b: a % b,
        lambda a, b: ops.bitwise_and(a, b),
        lambda a, b: ops.bitwise_or(a, b),
        lambda a, b: ops.bitwise_xor(a, b),
        lambda a, b: ops.bitwise_left_shift(ops.abs(a), np.array([1, 2, 0], "int32")),
        lambda a, b: ops.bitwise_right_shift(a, np.array([1, 2, 1], "int32")),
    ):
        got_i, proto_i = run_graph([ph_ia, ph_ib], int_fn(ph_ia, ph_ib), [ia, ib])
        onnx.checker.check_model(proto_i, full_check=True)
        np.testing.assert_array_equal(got_i[0], int_fn(ia, ib))

    # 3. Symbolic scatter_update (ScatterND) & custom_gradient & unstack
    base = np.zeros((2, 4, 3), dtype="float32")
    idx = np.array([[0, 1], [1, 3]], dtype="int32")
    upd = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="float32")
    ph_base = placeholder((None, 4, 3), "float32")
    ph_idx = placeholder((2, 2), "int32")
    ph_upd = placeholder((2, 3), "float32")

    @ops.custom_gradient
    def ste_scatter(b_in, i_in, u_in):
        out = ops.scatter_update(b_in, i_in, u_in)
        return out, lambda dy: (dy, None, None)

    got_sc, proto_sc = run_graph(
        [ph_base, ph_idx, ph_upd],
        ops.stack(ops.unstack(ste_scatter(ph_base, ph_idx, ph_upd), num=4, axis=1), axis=1),
        [base, idx, upd],
    )
    onnx.checker.check_model(proto_sc, full_check=True)
    np.testing.assert_allclose(got_sc[0], ste_scatter(base, idx, upd), rtol=1e-6, atol=1e-6)

    # 4. image.resize (bilinear & nearest) + image.rgb_to_grayscale + linalg.norm/qr
    imgs = _uniform(2, 6, 6, 3)
    ph_img = placeholder((None, 6, 6, 3), "float32")
    for interp in ("bilinear", "nearest"):
        got_im, proto_im = run_graph(
            [ph_img],
            ops.image.rgb_to_grayscale(
                ops.image.resize(ph_img, (4, 5), interpolation=interp)
            ),
            [imgs],
        )
        onnx.checker.check_model(proto_im, full_check=True)
        np.testing.assert_allclose(
            got_im[0],
            ops.image.rgb_to_grayscale(
                ops.image.resize(imgs, (4, 5), interpolation=interp)
            ),
            rtol=1e-5,
            atol=1e-5,
        )

    # Analytical half_pixel check: 2x2 ramp resized to 4x4 at (1, 1) samples
    # source coord (1.5 * 2/4 - 0.5) = 0.25 -> 0.75*0.25 + 0.25*2.25 = 0.75.
    ramp = np.array([[[[0.0], [1.0]], [[2.0], [3.0]]]], dtype="float32")
    ph_ramp = placeholder((None, 2, 2, 1), "float32")
    got_ramp, _ = run_graph(
        [ph_ramp], ops.image.resize(ph_ramp, (4, 4), interpolation="bilinear"), [ramp]
    )
    np.testing.assert_allclose(got_ramp[0][0, 1, 1, 0], 0.75, rtol=1e-5, atol=1e-6)

    q, r = ops.linalg.qr(_uniform(4, 4))
    np.testing.assert_allclose(q.T @ q, np.eye(4), atol=1e-5)
    assert r.shape == (4, 4)

    # 5. Dynamic/rank-broadcasted linspace, logspace, and signed geomspace
    stop_pos = np.array([[2.0, 4.0, 6.0], [3.0, 5.0, 7.0]], dtype="float32")
    ph_stop = placeholder((None, 3), "float32")
    for ax_case in (0, 1, -1):
        for n_case in (0, 1, 2, 4):
            got_ls, _ = run_graph(
                [ph_stop],
                ops.linspace(1.0, ph_stop, num=n_case, axis=ax_case),
                [stop_pos],
            )
            np.testing.assert_allclose(
                got_ls[0],
                np.linspace(1.0, stop_pos, num=n_case, axis=ax_case, dtype="float32"),
                rtol=1e-5,
                atol=1e-5,
            )
            got_lg, _ = run_graph(
                [ph_stop],
                ops.logspace(0.5, ph_stop, num=n_case, axis=ax_case),
                [stop_pos],
            )
            np.testing.assert_allclose(
                got_lg[0],
                np.logspace(0.5, stop_pos, num=n_case, axis=ax_case, dtype="float32"),
                rtol=1e-4,
                atol=1e-4,
            )

    signed_start = np.array([-1.0, 2.0, -0.5], dtype="float32")
    signed_stop = np.array(
        [[-10.0, 20.0, -5.0], [-4.0, 8.0, -2.0], [-100.0, 200.0, -50.0]],
        dtype="float32",
    )
    for ax_case in (0, 1, -1):
        for n_case in (0, 1, 2, 4):
            got_gm, _ = run_graph(
                [ph_stop],
                ops.geomspace(signed_start, ph_stop, num=n_case, axis=ax_case),
                [signed_stop],
            )
            np.testing.assert_allclose(
                got_gm[0],
                np.geomspace(
                    signed_start, signed_stop, num=n_case, axis=ax_case, dtype="float32"
                ),
                rtol=1e-4,
                atol=1e-4,
            )

    # 6. 3D indices in scatter_update (eager and symbolic against ground truth)
    sc_in = np.zeros((4, 5, 3), dtype="float32")
    sc_idx = np.array(
        [[[0, 1], [1, 3], [2, 0]], [[3, 4], [0, 2], [2, 4]]], dtype="int32"
    )
    sc_upd = np.arange(18, dtype="float32").reshape((2, 3, 3)) + 1.0
    sc_ref = sc_in.copy()
    for i0 in range(2):
        for i1 in range(3):
            r_idx, c_idx = sc_idx[i0, i1]
            sc_ref[r_idx, c_idx] = sc_upd[i0, i1]
    np.testing.assert_allclose(ops.scatter_update(sc_in, sc_idx, sc_upd), sc_ref)
    ph_sc_in = placeholder((None, 5, 3), "float32")
    ph_sc_idx = placeholder((2, 3, 2), "int32")
    ph_sc_upd = placeholder((2, 3, 3), "float32")
    got_sc3d, _ = run_graph(
        [ph_sc_in, ph_sc_idx, ph_sc_upd],
        ops.scatter_update(ph_sc_in, ph_sc_idx, ph_sc_upd),
        [sc_in, sc_idx, sc_upd],
    )
    np.testing.assert_allclose(got_sc3d[0], sc_ref)

    # 7. Dynamic-batch broadcast in take_along_axis when both inputs have None batch
    ph_ta_x = placeholder((None, 3), "float32")
    ph_ta_i = placeholder((None, 2), "int32")
    ta_x4 = np.arange(12, dtype="float32").reshape((4, 3))
    ta_i1 = np.array([[2, 0]], dtype="int32")
    got_ta1, _ = run_graph(
        [ph_ta_x, ph_ta_i],
        ops.take_along_axis(ph_ta_x, ph_ta_i, axis=1),
        [ta_x4, ta_i1],
    )
    np.testing.assert_allclose(got_ta1[0], np.take_along_axis(ta_x4, ta_i1, axis=1))
    ta_x1 = np.array([[10.0, 20.0, 30.0]], dtype="float32")
    ta_i4 = np.array([[2, 0], [1, 2], [0, 1], [2, 2]], dtype="int32")
    got_ta2, _ = run_graph(
        [ph_ta_x, ph_ta_i],
        ops.take_along_axis(ph_ta_x, ph_ta_i, axis=1),
        [ta_x1, ta_i4],
    )
    np.testing.assert_allclose(got_ta2[0], np.take_along_axis(ta_x1, ta_i4, axis=1))
