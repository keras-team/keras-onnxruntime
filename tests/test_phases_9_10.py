"""Phase 9 and 10 op-level eager, traced, dynamic-shape, and initializer tests."""

import keras
import numpy as np
import onnx
import pytest
from keras import ops

from keras_onnxruntime.src import nn as nn_ops
from keras_onnxruntime.src import numpy as numpy_ops
from keras_onnxruntime.src import random as random_ops
from keras_onnxruntime.src.compiler.builder import build_model
from keras_onnxruntime.src.compiler.tensor import placeholder

from .tracing import run_graph

RNG = np.random.default_rng(910)
ACT_VEC = np.array([[-3.5, -1.0, -0.2, 0.0, 0.3, 1.5, 4.0, 7.5]], dtype="float32")
IMG_1D = RNG.normal(size=(2, 7, 4)).astype("float32")
IMG_2D = RNG.normal(size=(2, 6, 7, 4)).astype("float32")
IMG_3D = RNG.normal(size=(2, 5, 6, 5, 4)).astype("float32")
NORM_3D = RNG.normal(size=(2, 4, 6)).astype("float32")
GAMMA_6 = RNG.normal(size=(6,)).astype("float32")
BETA_6 = RNG.normal(size=(6,)).astype("float32")


PHASE_9_10_CASES = {
    # Activations & log-probabilities
    "relu6": (ops.relu6, (ACT_VEC,)),
    "silu": (ops.silu, (ACT_VEC,)),
    "swish": (ops.swish, (ACT_VEC,)),
    "elu_default": (ops.elu, (ACT_VEC,)),
    "elu_alpha": (lambda a: ops.elu(a, alpha=0.4), (ACT_VEC,)),
    "selu": (ops.selu, (ACT_VEC,)),
    "leaky_relu_default": (ops.leaky_relu, (ACT_VEC,)),
    "leaky_relu_custom": (lambda a: ops.leaky_relu(a, negative_slope=0.05), (ACT_VEC,)),
    "leaky_relu_negative_slope": (
        lambda a: ops.leaky_relu(a, negative_slope=-0.2),
        (ACT_VEC,),
    ),
    "softplus": (ops.softplus, (ACT_VEC,)),
    "log_sigmoid": (ops.log_sigmoid, (ACT_VEC,)),
    "hard_sigmoid": (ops.hard_sigmoid, (ACT_VEC,)),
    "hard_silu": (ops.hard_silu, (ACT_VEC,)),
    "squareplus": (lambda a: ops.squareplus(a, b=2.5), (ACT_VEC,)),
    "gelu_default": (ops.gelu, (ACT_VEC,)),
    "softmax_tuple_axes": (lambda a: ops.softmax(a, axis=(1, 2)), (NORM_3D,)),
    "softmax_axis_none": (lambda a: nn_ops.softmax(a, axis=None), (NORM_3D,)),
    "log_softmax_last": (lambda a: ops.log_softmax(a, axis=-1), (NORM_3D,)),
    "log_softmax_middle": (lambda a: ops.log_softmax(a, axis=1), (NORM_3D,)),
    "log_softmax_tuple_axes": (
        lambda a: ops.log_softmax(a, axis=(1, 2)),
        (NORM_3D,),
    ),
    "log_softmax_axis_none": (
        lambda a: nn_ops.log_softmax(a, axis=None),
        (NORM_3D,),
    ),
    # Take, Pad, OneHot
    "take_axis0_negative_idx": (
        lambda w, idx: ops.take(w, idx, axis=0),
        (
            RNG.normal(size=(5, 4)).astype("float32"),
            np.array([[0, 2, -1], [4, -5, 1]], dtype="int32"),
        ),
    ),
    "take_axis1": (
        lambda w, idx: ops.take(w, idx, axis=1),
        (
            RNG.normal(size=(3, 5, 2)).astype("float32"),
            np.array([0, -1, 3], dtype="int64"),
        ),
    ),
    "pad_constant_default": (
        lambda a: ops.pad(a, ((0, 0), (1, 2), (2, 1))),
        (NORM_3D,),
    ),
    "pad_constant_value": (
        lambda a: ops.pad(a, ((1, 0), (0, 2), (1, 1)), constant_values=-3.25),
        (NORM_3D,),
    ),
    "pad_reflect": (
        lambda a: ops.pad(a, ((0, 0), (1, 2), (2, 1)), mode="reflect"),
        (NORM_3D,),
    ),
    "pad_edge": (
        lambda a: ops.pad(a, ((0, 0), (2, 1), (1, 2)), mode="edge"),
        (NORM_3D,),
    ),
    "one_hot_neg_and_oob_f32": (
        lambda idx: ops.one_hot(idx, 5, axis=-1, dtype="float32"),
        (np.array([[-1, 0, 2, 5], [4, -3, 1, 9]], dtype="int32"),),
    ),
    "one_hot_axis1_i32": (
        lambda idx: ops.one_hot(idx, 4, axis=1, dtype="int32"),
        (np.array([[-2, 0, 3], [1, 4, 2]], dtype="int64"),),
    ),
    "one_hot_bool": (
        lambda idx: ops.one_hot(idx, 3, axis=-1, dtype="bool"),
        (np.array([[-1, 0, 2, 3]], dtype="int32"),),
    ),
    "one_hot_f64": (
        lambda idx: ops.one_hot(idx, 3, axis=-1, dtype="float64"),
        (np.array([[0, 1, -1]], dtype="int32"),),
    ),
    # Convolutions (1D / 2D / 3D, valid & same, channels_last & channels_first, dilation, groups)
    "conv1d_valid_cl": (
        lambda a, k: ops.conv(a, k, strides=2, padding="valid"),
        (IMG_1D, RNG.normal(size=(3, 4, 5)).astype("float32")),
    ),
    "conv1d_same_dilated": (
        lambda a, k: ops.conv(a, k, strides=1, padding="same", dilation_rate=2),
        (IMG_1D, RNG.normal(size=(3, 4, 5)).astype("float32")),
    ),
    "conv2d_same_s2_cl": (
        lambda a, k: ops.conv(a, k, strides=(2, 1), padding="same"),
        (IMG_2D, RNG.normal(size=(3, 2, 4, 6)).astype("float32")),
    ),
    "conv2d_same_cf": (
        lambda a, k: ops.conv(
            a, k, strides=2, padding="same", data_format="channels_first"
        ),
        (
            np.moveaxis(IMG_2D, -1, 1),
            RNG.normal(size=(3, 3, 4, 5)).astype("float32"),
        ),
    ),
    "conv2d_grouped": (
        lambda a, k: ops.conv(a, k, strides=1, padding="same"),
        (IMG_2D, RNG.normal(size=(3, 3, 2, 6)).astype("float32")),
    ),
    "conv3d_same_cl": (
        lambda a, k: ops.conv(a, k, strides=2, padding="same"),
        (IMG_3D, RNG.normal(size=(2, 3, 2, 4, 3)).astype("float32")),
    ),
    "depthwise_conv1d_same": (
        lambda a, k: ops.depthwise_conv(a, k, strides=2, padding="same"),
        (IMG_1D, RNG.normal(size=(3, 4, 2)).astype("float32")),
    ),
    "depthwise_conv2d_valid_cf": (
        lambda a, k: ops.depthwise_conv(
            a, k, strides=1, padding="valid", data_format="channels_first"
        ),
        (
            np.moveaxis(IMG_2D, -1, 1),
            RNG.normal(size=(3, 3, 4, 2)).astype("float32"),
        ),
    ),
    "separable_conv2d_same": (
        lambda a, dw, pw: ops.separable_conv(a, dw, pw, strides=2, padding="same"),
        (
            IMG_2D,
            RNG.normal(size=(3, 3, 4, 2)).astype("float32"),
            RNG.normal(size=(1, 1, 8, 5)).astype("float32"),
        ),
    ),
    # ConvTranspose (1D / 2D / 3D, output_padding, dilations, channels_first)
    "conv_transpose1d_same_s2": (
        lambda a, k: ops.conv_transpose(a, k, strides=2, padding="same"),
        (IMG_1D, RNG.normal(size=(3, 5, 4)).astype("float32")),
    ),
    "conv_transpose2d_same_s2_op1": (
        lambda a, k: ops.conv_transpose(
            a, k, strides=2, padding="same", output_padding=1
        ),
        (IMG_2D, RNG.normal(size=(3, 3, 5, 4)).astype("float32")),
    ),
    "conv_transpose2d_valid_dil2_cf": (
        lambda a, k: ops.conv_transpose(
            a, k, strides=1, padding="valid", dilation_rate=2, data_format="channels_first"
        ),
        (
            np.moveaxis(IMG_2D, -1, 1),
            RNG.normal(size=(3, 2, 5, 4)).astype("float32"),
        ),
    ),
    "conv_transpose3d_same_s2": (
        lambda a, k: ops.conv_transpose(a, k, strides=2, padding="same"),
        (IMG_3D, RNG.normal(size=(2, 2, 2, 3, 4)).astype("float32")),
    ),
    # Pooling (1D / 2D / 3D, valid & same, channels_last & channels_first)
    "max_pool1d_same": (
        lambda a: ops.max_pool(a, pool_size=3, strides=2, padding="same"),
        (IMG_1D,),
    ),
    "max_pool2d_valid_cf": (
        lambda a: ops.max_pool(
            a, pool_size=(2, 3), strides=2, padding="valid", data_format="channels_first"
        ),
        (np.moveaxis(IMG_2D, -1, 1),),
    ),
    "max_pool3d_same": (
        lambda a: ops.max_pool(a, pool_size=2, strides=2, padding="same"),
        (IMG_3D,),
    ),
    "average_pool1d_same": (
        lambda a: ops.average_pool(a, pool_size=3, strides=2, padding="same"),
        (IMG_1D,),
    ),
    "average_pool2d_same_cl": (
        lambda a: ops.average_pool(a, pool_size=3, strides=2, padding="same"),
        (IMG_2D,),
    ),
    "average_pool2d_same_cf": (
        lambda a: ops.average_pool(
            a, pool_size=3, strides=2, padding="same", data_format="channels_first"
        ),
        (np.moveaxis(IMG_2D, -1, 1),),
    ),
    "average_pool3d_valid": (
        lambda a: ops.average_pool(a, pool_size=2, strides=2, padding="valid"),
        (IMG_3D,),
    ),
    # Normalization
    "moments_keepdims": (
        lambda a: ops.moments(a, axes=[-1], keepdims=True),
        (NORM_3D,),
    ),
    "moments_multi_axis_f16": (
        lambda a: ops.moments(a, axes=[1, 2], keepdims=False),
        (NORM_3D.astype("float16"),),
    ),
    "layer_norm_fused_last": (
        lambda a, g, b: ops.layer_normalization(a, gamma=g, beta=b, axis=-1),
        (NORM_3D, GAMMA_6, BETA_6),
    ),
    "layer_norm_no_affine": (
        lambda a: ops.layer_normalization(a, axis=-1),
        (NORM_3D,),
    ),
    "layer_norm_constant_row": (
        lambda a, g, b: ops.layer_normalization(a, gamma=g, beta=b, axis=-1),
        (np.full((2, 6), 42.0, dtype="float32"), GAMMA_6, BETA_6),
    ),
    "layer_norm_axis1": (
        lambda a, g, b: ops.layer_normalization(a, gamma=g, beta=b, axis=1),
        (
            NORM_3D,
            RNG.normal(size=(4,)).astype("float32"),
            RNG.normal(size=(4,)).astype("float32"),
        ),
    ),
    "layer_norm_multi_axis": (
        lambda a, g, b: ops.layer_normalization(a, gamma=g, beta=b, axis=(1, 2)),
        (
            NORM_3D,
            RNG.normal(size=(4, 6)).astype("float32"),
            RNG.normal(size=(4, 6)).astype("float32"),
        ),
    ),
    "rms_norm_with_scale": (
        lambda a, s: ops.rms_normalization(a, scale=s, axis=-1),
        (NORM_3D, GAMMA_6),
    ),
    "rms_norm_f16_no_scale": (
        lambda a: ops.rms_normalization(a, axis=-1),
        (NORM_3D.astype("float16"),),
    ),
    "batch_norm_4d_last": (
        lambda a, m, v, o, s: ops.batch_normalization(
            a, m, v, axis=-1, offset=o, scale=s, epsilon=1e-4
        ),
        (
            IMG_2D,
            RNG.normal(size=(4,)).astype("float32"),
            np.abs(RNG.normal(size=(4,)).astype("float32")) + 0.2,
            RNG.normal(size=(4,)).astype("float32"),
            RNG.normal(size=(4,)).astype("float32"),
        ),
    ),
    "batch_norm_4d_axis1_no_affine": (
        lambda a, m, v: ops.batch_normalization(a, m, v, axis=1),
        (
            np.moveaxis(IMG_2D, -1, 1),
            RNG.normal(size=(4,)).astype("float32"),
            np.abs(RNG.normal(size=(4,)).astype("float32")) + 0.2,
        ),
    ),
    # Scaled dot-product attention (MHA, GQA, MQA, causal, mask, bias, float16)
    "dpa_mha": (
        lambda q, k, v: ops.dot_product_attention(q, k, v),
        (
            RNG.normal(size=(2, 4, 4, 8)).astype("float32"),
            RNG.normal(size=(2, 6, 4, 8)).astype("float32"),
            RNG.normal(size=(2, 6, 4, 8)).astype("float32"),
        ),
    ),
    "dpa_mha_mask_and_bias": (
        lambda q, k, v, m, b: ops.dot_product_attention(
            q, k, v, bias=b, mask=m, scale=0.25
        ),
        (
            RNG.normal(size=(2, 4, 4, 8)).astype("float32"),
            RNG.normal(size=(2, 6, 4, 8)).astype("float32"),
            RNG.normal(size=(2, 6, 4, 8)).astype("float32"),
            np.array(
                [[[[True, True, True, False, True, False]]]], dtype=bool
            ),
            RNG.normal(size=(1, 4, 4, 6)).astype("float32") * 0.2,
        ),
    ),
    "dpa_gqa_causal": (
        lambda q, k, v: ops.dot_product_attention(q, k, v, is_causal=True),
        (
            RNG.normal(size=(2, 5, 6, 8)).astype("float32"),
            RNG.normal(size=(2, 5, 2, 8)).astype("float32"),
            RNG.normal(size=(2, 5, 2, 8)).astype("float32"),
        ),
    ),
    "dpa_mqa_f16_causal": (
        lambda q, k, v: ops.dot_product_attention(q, k, v, is_causal=True),
        (
            RNG.normal(size=(2, 4, 4, 8)).astype("float16"),
            RNG.normal(size=(2, 4, 1, 8)).astype("float16"),
            RNG.normal(size=(2, 4, 1, 8)).astype("float16"),
        ),
    ),
    "var_keepdims": (
        lambda a: ops.var(a, axis=(1, 2), keepdims=True),
        (NORM_3D,),
    ),
    "std_axis_last": (
        lambda a: ops.std(a, axis=-1),
        (NORM_3D,),
    ),
}


def _assert_match(got_list, expected_list):
    assert len(got_list) == len(expected_list)
    for got, exp in zip(got_list, expected_list):
        exp_arr = np.asarray(exp)
        assert got.dtype == exp_arr.dtype
        assert got.shape == exp_arr.shape
        if exp_arr.dtype == np.bool_ or np.issubdtype(exp_arr.dtype, np.integer):
            np.testing.assert_array_equal(got, exp_arr)
        elif exp_arr.dtype == np.float16:
            np.testing.assert_allclose(got, exp_arr, rtol=3e-3, atol=3e-3)
        else:
            np.testing.assert_allclose(got, exp_arr, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "fn, arrays", PHASE_9_10_CASES.values(), ids=PHASE_9_10_CASES.keys()
)
def test_phases_9_10_op_eager_traced_and_onnx_valid(fn, arrays):
    eager = fn(*arrays)
    phs = [
        placeholder(((None,) + a.shape[1:]) if i == 0 else a.shape, a.dtype)
        for i, a in enumerate(arrays)
    ]
    traced, model = run_graph(phs, fn(*phs), arrays)
    onnx.checker.check_model(model, full_check=True)
    expected = list(eager) if isinstance(eager, (tuple, list)) else [eager]
    _assert_match(traced, expected)


def test_layer_norm_emits_single_fused_onnx_op_for_trailing_axis():
    x = placeholder((None, None, 6), "float32")
    y = ops.layer_normalization(x, gamma=GAMMA_6, beta=BETA_6, axis=-1)
    model, _ = build_model([x], [y])
    onnx.checker.check_model(model, full_check=True)
    op_types = [n.op_type for n in model.graph.node]
    assert op_types == ["LayerNormalization", "Identity"]


def test_dilated_same_conv_supports_dynamic_spatial_dimensions():
    x = placeholder((None, None, None, 4), "float32")
    k = RNG.normal(size=(3, 3, 4, 5)).astype("float32")
    y = ops.conv(x, k, strides=1, padding="same", dilation_rate=2)
    assert y.shape == (None, None, None, 5)
    for h, w in ((5, 6), (8, 7)):
        feed = RNG.normal(size=(2, h, w, 4)).astype("float32")
        got, model = run_graph([x], y, [feed])
        onnx.checker.check_model(model, full_check=True)
        _assert_match(got, [ops.conv(feed, k, strides=1, padding="same", dilation_rate=2)])


def test_dynamic_seq_gqa_causal_attention_and_take_axis_none():
    q = placeholder((None, None, 4, 6), "float32")
    k = placeholder((None, None, 2, 6), "float32")
    v = placeholder((None, None, 2, 6), "float32")
    attn = ops.dot_product_attention(q, k, v, is_causal=True)
    assert attn.shape == (None, None, 4, 6)

    for seq_len in (3, 7):
        qf = RNG.normal(size=(2, seq_len, 4, 6)).astype("float32")
        kf = RNG.normal(size=(2, seq_len, 2, 6)).astype("float32")
        vf = RNG.normal(size=(2, seq_len, 2, 6)).astype("float32")
        got, model = run_graph([q, k, v], attn, [qf, kf, vf])
        onnx.checker.check_model(model, full_check=True)
        _assert_match(got, [ops.dot_product_attention(qf, kf, vf, is_causal=True)])

    table = placeholder((4, 3), "float32")
    flat_idx = np.array([[0, 11], [-1, 5]], dtype="int32")
    taken = ops.take(table, flat_idx, axis=None)
    assert taken.shape == (2, 2)
    tbl_np = np.arange(12, dtype="float32").reshape(4, 3)
    got_take, _ = run_graph([table], taken, [tbl_np])
    _assert_match(got_take, [np.take(tbl_np, flat_idx, axis=None)])


def test_batch_norm_1d_and_axis0_and_rms_scaling_layer_norm():
    x1 = placeholder((4,), "float32")
    m4 = np.array([1.0, 2.0, -1.0, 0.5], dtype="float32")
    v4 = np.array([0.5, 1.5, 2.0, 0.25], dtype="float32")
    s4 = np.array([2.0, 0.5, 1.0, 1.5], dtype="float32")
    o4 = np.array([0.1, -0.2, 0.3, -0.4], dtype="float32")
    feed1 = np.array([2.0, 4.0, 1.0, -0.5], dtype="float32")
    got1, m_1d = run_graph(
        [x1], ops.batch_normalization(x1, m4, v4, axis=0, offset=o4, scale=s4), [feed1]
    )
    onnx.checker.check_model(m_1d, full_check=True)
    _assert_match(
        got1,
        [ops.batch_normalization(feed1, m4, v4, axis=0, offset=o4, scale=s4)],
    )

    x2 = placeholder((4, 3), "float32")
    feed2 = RNG.normal(size=(4, 3)).astype("float32")
    got2, m_ax0 = run_graph(
        [x2], ops.batch_normalization(x2, m4, v4, axis=0, offset=o4, scale=s4), [feed2]
    )
    onnx.checker.check_model(m_ax0, full_check=True)
    _assert_match(
        got2,
        [ops.batch_normalization(feed2, m4, v4, axis=0, offset=o4, scale=s4)],
    )

    with pytest.warns(UserWarning, match="rms_scaling"):
        eager_rms_ln = ops.layer_normalization(
            NORM_3D, gamma=GAMMA_6, axis=-1, rms_scaling=True
        )
    x_ln = placeholder((None, 4, 6), "float32")
    with pytest.warns(UserWarning, match="rms_scaling"):
        sym_rms_ln = ops.layer_normalization(
            x_ln, gamma=GAMMA_6, axis=-1, rms_scaling=True
        )
    got_rms_ln, _ = run_graph([x_ln], sym_rms_ln, [NORM_3D])
    _assert_match(got_rms_ln, [eager_rms_ln])


def test_random_truncated_normal_randint_dropout_and_initializers():
    samples = keras.random.truncated_normal((500, 4), mean=3.0, stddev=0.5, seed=42)
    assert samples.shape == (500, 4) and samples.dtype == np.float32
    assert np.all(samples >= 2.0) and np.all(samples <= 4.0)
    np.testing.assert_array_equal(
        samples,
        keras.random.truncated_normal((500, 4), mean=3.0, stddev=0.5, seed=42),
    )

    f16_samples = keras.random.truncated_normal(6, dtype="float16", seed=7)
    assert f16_samples.shape == (6,) and f16_samples.dtype == np.float16
    empty_tn = keras.random.truncated_normal((0, 3), seed=7)
    assert empty_tn.shape == (0, 3) and empty_tn.dtype == np.float32
    zero_std = keras.random.truncated_normal((2, 2), mean=1.25, stddev=0.0, seed=7)
    np.testing.assert_array_equal(zero_std, np.full((2, 2), 1.25, dtype="float32"))

    ints = keras.random.randint((30, 5), minval=-4, maxval=7, dtype="int64", seed=11)
    assert ints.shape == (30, 5) and ints.dtype == np.int64
    assert np.all(ints >= -4) and np.all(ints < 7)
    np.testing.assert_array_equal(
        ints,
        keras.random.randint((30, 5), minval=-4, maxval=7, dtype="int64", seed=11),
    )

    x_f16 = np.ones((4, 6), dtype="float16")
    d_zero = keras.random.dropout(x_f16, rate=0.0, seed=3)
    assert d_zero.dtype == np.float16 and np.array_equal(d_zero, x_f16)
    d_one = keras.random.dropout(x_f16, rate=1.0, seed=3)
    assert d_one.dtype == np.float16 and np.array_equal(d_one, np.zeros_like(x_f16))
    d_half = keras.random.dropout(x_f16, rate=0.5, noise_shape=(None, 1), seed=3)
    assert d_half.shape == (4, 6) and d_half.dtype == np.float16
    for row in d_half:
        assert np.all(row == 0.0) or np.all(row == 2.0)

    sym = placeholder((None, 4), "float32")
    assert random_ops.dropout(sym, 0.0) is sym
    zeros_sym = random_ops.dropout(sym, 1.0)
    got_z, _ = run_graph([sym], zeros_sym, [np.ones((2, 4), "float32")])
    _assert_match(got_z, [np.zeros((2, 4), "float32")])

    for init in (
        keras.initializers.TruncatedNormal(stddev=0.02, seed=1),
        keras.initializers.GlorotNormal(seed=2),
        keras.initializers.HeNormal(seed=3),
    ):
        w = np.asarray(init((8, 6), dtype="float32"))
        assert w.shape == (8, 6) and w.dtype == np.float32


def test_phases_9_10_validation_errors():
    with pytest.raises(TypeError, match="integer dtype"):
        numpy_ops.take(np.ones((3, 2), "float32"), np.array([0.5], "float32"), axis=0)
    with pytest.raises(ValueError, match="out of bounds"):
        numpy_ops.take(placeholder((3, 2), "float32"), np.array([0], "int32"), axis=2)
    with pytest.raises(ValueError, match="constant_values"):
        numpy_ops.pad(NORM_3D, 1, mode="reflect", constant_values=0.0)
    with pytest.raises(ValueError, match="negative"):
        numpy_ops.pad(NORM_3D, ((-1, 1), (0, 0), (0, 0)))
    with pytest.raises(ValueError, match="sparse=True"):
        nn_ops.one_hot(np.array([0, 1], "int32"), 3, sparse=True)
    with pytest.raises(ValueError, match="zero or negative"):
        nn_ops.conv(
            np.ones((1, 2, 2, 3), "float32"),
            np.ones((4, 4, 3, 2), "float32"),
            padding="valid",
        )
    with pytest.raises(ValueError, match="evenly divisible"):
        nn_ops.conv(
            placeholder((None, 5, 5, 5), "float32"),
            np.ones((3, 3, 2, 4), "float32"),
        )
    with pytest.raises(ValueError, match="output_padding"):
        nn_ops.conv_transpose(
            placeholder((None, 4, 4, 3), "float32"),
            np.ones((3, 3, 2, 3), "float32"),
            strides=2,
            output_padding=2,
        )
    with pytest.raises(ValueError, match="1D vector"):
        nn_ops.batch_normalization(
            placeholder((None, 4), "float32"),
            np.zeros((3,), "float32"),
            np.ones((4,), "float32"),
            axis=-1,
        )
    with pytest.raises(ValueError, match="attn_logits_soft_cap"):
        nn_ops.dot_product_attention(
            np.ones((1, 2, 2, 4), "float32"),
            np.ones((1, 2, 2, 4), "float32"),
            np.ones((1, 2, 2, 4), "float32"),
            attn_logits_soft_cap=30.0,
        )
    with pytest.raises(ValueError, match="positive multiple"):
        nn_ops.dot_product_attention(
            placeholder((None, 4, 5, 8), "float32"),
            placeholder((None, 4, 2, 8), "float32"),
            placeholder((None, 4, 2, 8), "float32"),
        )
    with pytest.raises(ValueError, match="non-negative"):
        random_ops.truncated_normal((3,), stddev=-1.0)
    with pytest.raises(ValueError, match="integer `dtype`"):
        random_ops.randint((3,), 0, 5, dtype="float32")
    with pytest.raises(ValueError, match="interval"):
        random_ops.dropout(np.ones((3,), "float32"), rate=1.5)


def test_independent_ground_truth_references_for_shared_path_ops():
    # 1. `var`, `std`, and `moments` against NumPy ground truth.
    x_ph = placeholder((None, 4, 6), "float32")
    got_var, _ = run_graph([x_ph], ops.var(x_ph, axis=(1, 2), keepdims=True), [NORM_3D])
    _assert_match(got_var, [np.var(NORM_3D, axis=(1, 2), keepdims=True)])
    got_std, _ = run_graph([x_ph], ops.std(x_ph, axis=-1), [NORM_3D])
    _assert_match(got_std, [np.std(NORM_3D, axis=-1)])
    got_mom, _ = run_graph([x_ph], ops.moments(x_ph, axes=[1, 2]), [NORM_3D])
    _assert_match(got_mom, [np.mean(NORM_3D, axis=(1, 2)), np.var(NORM_3D, axis=(1, 2))])

    # 2. `rms_normalization` against closed-form formula `x * rsqrt(mean(x^2) + eps) * scale`.
    ref_rms = (
        NORM_3D
        / np.sqrt(np.mean(NORM_3D ** 2, axis=-1, keepdims=True) + 1e-6)
        * GAMMA_6
    )
    got_rms, _ = run_graph(
        [x_ph], ops.rms_normalization(x_ph, scale=GAMMA_6, axis=-1, epsilon=1e-6), [NORM_3D]
    )
    _assert_match(got_rms, [ref_rms.astype("float32")])

    # 3. `depthwise_conv` against an explicit per-channel 1D correlation loop.
    dw_k = RNG.normal(size=(3, 4, 2)).astype("float32")
    ref_dw = np.zeros((2, 5, 8), dtype="float32")
    for c in range(4):
        for m in range(2):
            for t in range(5):
                ref_dw[:, t, c * 2 + m] = np.sum(
                    IMG_1D[:, t : t + 3, c] * dw_k[:, c, m], axis=-1
                )
    x1d_ph = placeholder((None, 7, 4), "float32")
    got_dw, _ = run_graph([x1d_ph], ops.depthwise_conv(x1d_ph, dw_k, padding="valid"), [IMG_1D])
    _assert_match(got_dw, [ref_dw])

    # 4. `conv_transpose` with `strides=3, k=2, output_padding=2` (exercises `onnx_opad > 0`).
    ct_in = RNG.normal(size=(2, 4, 4, 3)).astype("float32")
    ct_k = RNG.normal(size=(2, 2, 2, 3)).astype("float32")
    ct_ph = placeholder((None, 4, 4, 3), "float32")
    got_ct, m_ct = run_graph(
        [ct_ph],
        ops.conv_transpose(ct_ph, ct_k, strides=3, padding="valid", output_padding=2),
        [ct_in],
    )
    onnx.checker.check_model(m_ct, full_check=True)
    assert got_ct[0].shape == (2, 13, 13, 2)
    _assert_match(
        got_ct,
        [ops.conv_transpose(ct_in, ct_k, strides=3, padding="valid", output_padding=2)],
    )

    # 5. `dot_product_attention` GQA + causal against explicit NumPy reference.
    q_np = RNG.normal(size=(2, 5, 6, 8)).astype("float32")
    k_np = RNG.normal(size=(2, 5, 2, 8)).astype("float32")
    v_np = RNG.normal(size=(2, 5, 2, 8)).astype("float32")
    k_rep = np.repeat(k_np, 3, axis=2)
    v_rep = np.repeat(v_np, 3, axis=2)
    scores = np.einsum("btnh,bsnh->bnts", q_np, k_rep) / np.sqrt(8.0)
    causal = np.tril(np.ones((5, 5), dtype=bool))[None, None, :, :]
    scores = np.where(causal, scores, -1e30)
    probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    ref_dpa = np.einsum("bnts,bsnh->btnh", probs, v_rep).astype("float32")

    q_ph = placeholder((None, 5, 6, 8), "float32")
    k_ph = placeholder((None, 5, 2, 8), "float32")
    v_ph = placeholder((None, 5, 2, 8), "float32")
    got_dpa, _ = run_graph(
        [q_ph, k_ph, v_ph],
        ops.dot_product_attention(q_ph, k_ph, v_ph, is_causal=True),
        [q_np, k_np, v_np],
    )
    _assert_match(got_dpa, [ref_dpa])
    # First causal position `t=0` must equal `v_rep[:, 0]` exactly regardless of later tokens.
    np.testing.assert_allclose(got_dpa[0][:, 0], v_rep[:, 0], rtol=1e-5, atol=1e-5)

    # 6. `reshape` inferring a single `None` target dim from static input shape.
    r_ph = placeholder((4, 3), "float32")
    r_out = ops.reshape(r_ph, (2, None))
    assert r_out.shape == (2, 6)
    r_np = np.arange(12, dtype="float32").reshape(4, 3)
    got_r, _ = run_graph([r_ph], r_out, [r_np])
    _assert_match(got_r, [r_np.reshape(2, 6)])

    # 7. Closed-form NumPy ground truth for every Phase 10 activation (both eager and traced).
    x64 = ACT_VEC.astype("float64")
    sig64 = 1.0 / (1.0 + np.exp(-x64))
    hsig64 = np.clip(x64 / 6.0 + 0.5, 0.0, 1.0)
    selu_alpha = 1.6732632423543772848170429916717
    selu_scale = 1.0507009873554804934193349852946
    act_refs = [
        (ops.relu6, np.clip(x64, 0.0, 6.0)),
        (ops.silu, x64 * sig64),
        (ops.swish, x64 * sig64),
        (lambda a: ops.elu(a, alpha=0.4), np.where(x64 >= 0.0, x64, 0.4 * np.expm1(x64))),
        (ops.selu, selu_scale * np.where(x64 >= 0.0, x64, selu_alpha * np.expm1(x64))),
        (lambda a: ops.leaky_relu(a, negative_slope=0.05), np.where(x64 >= 0.0, x64, 0.05 * x64)),
        (ops.softplus, np.logaddexp(x64, 0.0)),
        (ops.log_sigmoid, -np.logaddexp(-x64, 0.0)),
        (ops.hard_sigmoid, hsig64),
        (ops.hard_silu, x64 * hsig64),
        (lambda a: ops.squareplus(a, b=2.5), 0.5 * (x64 + np.sqrt(x64 * x64 + 2.5))),
        (
            lambda a: ops.log_softmax(a, axis=-1),
            x64 - np.log(np.sum(np.exp(x64 - np.max(x64, axis=-1, keepdims=True)), axis=-1, keepdims=True))
            - np.max(x64, axis=-1, keepdims=True),
        ),
    ]
    act_ph = placeholder((None, ACT_VEC.shape[1]), "float32")
    for act_fn, ref64 in act_refs:
        ref32 = ref64.astype("float32")
        _assert_match([act_fn(ACT_VEC)], [ref32])
        got_act, _ = run_graph([act_ph], act_fn(act_ph), [ACT_VEC])
        _assert_match(got_act, [ref32])

    # 8. `separable_conv` against explicit per-channel 1D correlation + pointwise matmul.
    pw_k = RNG.normal(size=(1, 8, 5)).astype("float32")
    ref_sep = (ref_dw @ pw_k[0]).astype("float32")
    _assert_match([ops.separable_conv(IMG_1D, dw_k, pw_k, padding="valid")], [ref_sep])
    got_sep, _ = run_graph(
        [x1d_ph],
        ops.separable_conv(x1d_ph, dw_k, pw_k, padding="valid"),
        [IMG_1D],
    )
    _assert_match(got_sep, [ref_sep])


def test_round2_verifier_edge_case_regressions():
    # Finding 1: `padding="same"` when `effective_kernel < stride` (static AND dynamic spatial).
    conv_x = RNG.normal(size=(2, 8, 8, 3)).astype("float32")
    conv_k = RNG.normal(size=(1, 1, 3, 4)).astype("float32")
    # With k=1, stride=4, padding="same" on H=W=8 -> pad_needed=0, samples indices 0 and 4.
    ref_conv_k1s4 = np.einsum("bhwc,ijco->bhwo", conv_x[:, ::4, ::4, :], conv_k)[..., :]
    assert ref_conv_k1s4.shape == (2, 2, 2, 4)
    _assert_match([ops.conv(conv_x, conv_k, strides=4, padding="same")], [ref_conv_k1s4])
    for ph_shape in ((None, 8, 8, 3), (None, None, None, 3)):
        c_ph = placeholder(ph_shape, "float32")
        got_c, m_c = run_graph([c_ph], ops.conv(c_ph, conv_k, strides=4, padding="same"), [conv_x])
        onnx.checker.check_model(m_c, full_check=True)
        _assert_match(got_c, [ref_conv_k1s4])

    # Dynamic non-dilated `same` conv with k >= stride on even spatial size pins SAME_UPPER vs SAME_LOWER.
    k3 = RNG.normal(size=(3, 3, 4, 5)).astype("float32")
    dyn_c_ph = placeholder((None, None, None, 4), "float32")
    got_su, m_su = run_graph(
        [dyn_c_ph], ops.conv(dyn_c_ph, k3, strides=2, padding="same"), [IMG_2D]
    )
    onnx.checker.check_model(m_su, full_check=True)
    _assert_match(got_su, [ops.conv(IMG_2D, k3, strides=2, padding="same")])

    # Pooling with `pool_size < strides` (`p=1, s=2` on H=W=6 and `p=2, s=3` on H=W=9 with negative values).
    pool_x6 = (RNG.normal(size=(2, 6, 6, 3)) - 5.0).astype("float32")
    ref_p1s2 = pool_x6[:, ::2, ::2, :]
    pool_x9 = (RNG.normal(size=(2, 9, 9, 3)) - 5.0).astype("float32")
    ref_max_p2s3 = np.stack(
        [
            np.stack(
                [np.max(pool_x9[:, r * 3 : r * 3 + 2, c * 3 : c * 3 + 2, :], axis=(1, 2)) for c in range(3)],
                axis=1,
            )
            for r in range(3)
        ],
        axis=1,
    )
    ref_avg_p2s3 = np.stack(
        [
            np.stack(
                [np.mean(pool_x9[:, r * 3 : r * 3 + 2, c * 3 : c * 3 + 2, :], axis=(1, 2)) for c in range(3)],
                axis=1,
            )
            for r in range(3)
        ],
        axis=1,
    )
    for ph_s6, ph_s9 in (
        ((None, 6, 6, 3), (None, 9, 9, 3)),
        ((None, None, None, 3), (None, None, None, 3)),
    ):
        p6 = placeholder(ph_s6, "float32")
        for pool_fn in (ops.max_pool, ops.average_pool):
            _assert_match([pool_fn(pool_x6, pool_size=1, strides=2, padding="same")], [ref_p1s2])
            got_p6, m_p6 = run_graph(
                [p6], pool_fn(p6, pool_size=1, strides=2, padding="same"), [pool_x6]
            )
            onnx.checker.check_model(m_p6, full_check=True)
            _assert_match(got_p6, [ref_p1s2])

        p9 = placeholder(ph_s9, "float32")
        _assert_match([ops.max_pool(pool_x9, pool_size=2, strides=3, padding="same")], [ref_max_p2s3])
        got_mp9, m_mp9 = run_graph(
            [p9], ops.max_pool(p9, pool_size=2, strides=3, padding="same"), [pool_x9]
        )
        onnx.checker.check_model(m_mp9, full_check=True)
        _assert_match(got_mp9, [ref_max_p2s3])

        _assert_match([ops.average_pool(pool_x9, pool_size=2, strides=3, padding="same")], [ref_avg_p2s3])
        got_ap9, m_ap9 = run_graph(
            [p9], ops.average_pool(p9, pool_size=2, strides=3, padding="same"), [pool_x9]
        )
        onnx.checker.check_model(m_ap9, full_check=True)
        _assert_match(got_ap9, [ref_avg_p2s3])

    # Finding 2: `conv_transpose` with `output_padding=0` and `output_padding=(0, 1)`.
    ct_k = RNG.normal(size=(3, 3, 5, 4)).astype("float32")
    ct_ph = placeholder((None, 6, 7, 4), "float32")
    for opad in (0, (0, 1)):
        eager_ct = ops.conv_transpose(
            IMG_2D, ct_k, strides=2, padding="same", output_padding=opad
        )
        got_ct, m_ct = run_graph(
            [ct_ph],
            ops.conv_transpose(ct_ph, ct_k, strides=2, padding="same", output_padding=opad),
            [IMG_2D],
        )
        onnx.checker.check_model(m_ct, full_check=True)
        _assert_match(got_ct, [eager_ct])

    # Finding 3: Traced `one_hot` on 0-D scalar input and `num_classes=0`.
    sc_ph = placeholder((), "int32")
    got_sc_pos, m_sc = run_graph(
        [sc_ph], ops.one_hot(sc_ph, 4, dtype="float32"), [np.array(2, dtype="int32")]
    )
    onnx.checker.check_model(m_sc, full_check=True)
    _assert_match(got_sc_pos, [np.array([0.0, 0.0, 1.0, 0.0], dtype="float32")])
    got_sc_neg, _ = run_graph(
        [sc_ph], ops.one_hot(sc_ph, 4, dtype="float32"), [np.array(-1, dtype="int32")]
    )
    _assert_match(got_sc_neg, [np.zeros((4,), dtype="float32")])

    idx_2x3 = np.zeros((2, 3), dtype="int32")
    _assert_match([ops.one_hot(idx_2x3, 0, dtype="float32")], [np.zeros((2, 3, 0), dtype="float32")])
    for oh_shape in ((2, 3), (None, 3)):
        oh_ph = placeholder(oh_shape, "int32")
        got_oh0, m_oh0 = run_graph([oh_ph], ops.one_hot(oh_ph, 0, dtype="float32"), [idx_2x3])
        onnx.checker.check_model(m_oh0, full_check=True)
        _assert_match(got_oh0, [np.zeros((2, 3, 0), dtype="float32")])

    # Finding 4: `softmax` and `log_softmax` with zero-sized dimensions on tuple `axis`, `axis=None`, and single axis.
    for empty_arr in (np.zeros((0, 3, 4), "float32"), np.zeros((2, 0, 4), "float32")):
        e_ph = placeholder((None, empty_arr.shape[1], empty_arr.shape[2]), "float32")
        sm_fns = [
            lambda a: nn_ops.softmax(a, axis=(1, 2)),
            lambda a: nn_ops.log_softmax(a, axis=(1, 2)),
            lambda a: nn_ops.softmax(a, axis=None),
            lambda a: nn_ops.log_softmax(a, axis=None),
            lambda a: ops.softmax(a, axis=1),
            lambda a: ops.log_softmax(a, axis=1),
        ]
        if empty_arr.shape[0] > 0:
            sm_fns.extend([
                lambda a: ops.softmax(a, axis=(1, 2)),
                lambda a: ops.log_softmax(a, axis=(1, 2)),
            ])
        for sm_fn in sm_fns:
            eager_sm = sm_fn(empty_arr)
            assert eager_sm.shape == empty_arr.shape
            got_sm, m_sm = run_graph([e_ph], sm_fn(e_ph), [empty_arr])
            onnx.checker.check_model(m_sm, full_check=True)
            _assert_match(got_sm, [eager_sm])

    # Finding 5: `layer_normalization` non-1D / broadcast `gamma`/`beta` and fully dynamic multi-axis.
    ln_dyn = placeholder((None, None, None), "float32")
    g_46 = RNG.normal(size=(4, 6)).astype("float32")
    b_46 = RNG.normal(size=(4, 6)).astype("float32")
    got_ln_dyn, m_ln_dyn = run_graph(
        [ln_dyn], ops.layer_normalization(ln_dyn, gamma=g_46, beta=b_46, axis=(1, 2)), [NORM_3D]
    )
    onnx.checker.check_model(m_ln_dyn, full_check=True)
    _assert_match(got_ln_dyn, [ops.layer_normalization(NORM_3D, gamma=g_46, beta=b_46, axis=(1, 2))])

    ln_ph = placeholder((None, 4, 6), "float32")
    base_ln = (NORM_3D - np.mean(NORM_3D, axis=-1, keepdims=True)) / np.sqrt(
        np.var(NORM_3D, axis=-1, keepdims=True) + 1e-3
    )
    for g_bcast, b_bcast in (
        (np.array(2.0, "float32"), np.array(-0.5, "float32")),
        (np.array([2.0], "float32"), np.array([-0.5], "float32")),
        (g_46, b_46),
    ):
        ref_bcast = (base_ln * g_bcast + b_bcast).astype("float32")
        _assert_match(
            [ops.layer_normalization(NORM_3D, gamma=g_bcast, beta=b_bcast, axis=-1, epsilon=1e-3)],
            [ref_bcast],
        )
        got_lb, m_lb = run_graph(
            [ln_ph],
            ops.layer_normalization(ln_ph, gamma=g_bcast, beta=b_bcast, axis=-1, epsilon=1e-3),
            [NORM_3D],
        )
        onnx.checker.check_model(m_lb, full_check=True)
        _assert_match(got_lb, [ref_bcast])

    # Finding 6: `moments` on integer and boolean inputs promotes to float.
    int_m = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype="int32")
    ref_m = [np.array([1.5, 5.5], dtype="float32"), np.array([1.25, 1.25], dtype="float32")]
    _assert_match(list(ops.moments(int_m, axes=[1])), ref_m)
    im_ph = placeholder((None, 4), "int32")
    got_im, m_im = run_graph([im_ph], ops.moments(im_ph, axes=[1]), [int_m])
    onnx.checker.check_model(m_im, full_check=True)
    _assert_match(got_im, ref_m)

