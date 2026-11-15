"""Phase A + Phase B tests: symbolic control flow, make_generate_function, and bfloat16/float16 mixed precision."""

import keras
from keras import ops
import ml_dtypes
import numpy as np
import onnx
import pytest

import keras_onnxruntime
from keras_onnxruntime.src.compiler import build_session
from keras_onnxruntime.src.compiler import placeholder
from keras_onnxruntime.src.compiler import run_session

from .tracing import run_graph

BF16 = ml_dtypes.bfloat16


def test_symbolic_slice_bounds_and_slice_update_shape_preservation():
    arr = np.arange(48, dtype="float32").reshape(2, 6, 4)
    x_ph = placeholder((None, 6, 4), "float32")
    s_ph = placeholder((), "int32")
    e_ph = placeholder((), "int32")

    out_range = x_ph[:, s_ph:e_ph, :]
    out_from = x_ph[:, s_ph:, :]
    out_to = x_ph[:, :e_ph, :]
    out_rev = x_ph[:, e_ph:s_ph:-1, :]
    assert out_range.shape == (None, None, 4)

    got, model = run_graph(
        [x_ph, s_ph, e_ph],
        [out_range, out_from, out_to, out_rev],
        [arr, np.int32(1), np.int32(4)],
    )
    onnx.checker.check_model(model, full_check=True)
    np.testing.assert_array_equal(got[0], arr[:, 1:4, :])
    np.testing.assert_array_equal(got[1], arr[:, 1:, :])
    np.testing.assert_array_equal(got[2], arr[:, :4, :])
    np.testing.assert_array_equal(got[3], arr[:, 4:1:-1, :])

    with pytest.raises(ValueError, match="0-D integer"):
        _ = x_ph[:, placeholder((1,), "int32") :]
    with pytest.raises(ValueError, match="0-D integer"):
        _ = x_ph[:, : placeholder((), "float32")]

    # Symbolic `slice_update` must preserve known static dimensions (including when leading axes fast-path).
    upd_ph = placeholder((None, 1, 4), "float32")
    updated = ops.slice_update(x_ph, [0, s_ph, 0], upd_ph)
    assert updated.shape == (None, 6, 4)
    static_x_ph = placeholder((2, 6, 4), "float32")
    static_upd_ph = placeholder((2, 1, 4), "float32")
    static_updated = ops.slice_update(static_x_ph, [0, s_ph, 0], static_upd_ph)
    assert static_updated.shape == (2, 6, 4)
    upd_val = np.full((2, 1, 4), -7.0, dtype="float32")
    got_upd, m_upd = run_graph(
        [x_ph, s_ph, upd_ph], updated, [arr, np.int32(3), upd_val]
    )
    onnx.checker.check_model(m_upd, full_check=True)
    expected = arr.copy()
    expected[:, 3:4, :] = -7.0
    np.testing.assert_array_equal(got_upd[0], expected)


def test_bool_add_and_multiply_lower_to_logical_or_and_and():
    a = np.array([[True, True, False], [False, True, False]], dtype=bool)
    b = np.array([[True, False, True], [False, True, False]], dtype=bool)
    a_ph = placeholder((None, 3), "bool")
    b_ph = placeholder((None, 3), "bool")

    got, model = run_graph(
        [a_ph, b_ph], [a_ph * b_ph, a_ph + b_ph], [a, b]
    )
    onnx.checker.check_model(model, full_check=True)
    np.testing.assert_array_equal(got[0], a & b)
    np.testing.assert_array_equal(got[1], a | b)
    np.testing.assert_array_equal(ops.multiply(a, b), a & b)
    np.testing.assert_array_equal(ops.add(a, b), a | b)


def test_symbolic_while_loop_structures_outer_capture_and_shape_relaxation():
    x_ph = placeholder((None, 4), "float32")
    limit_ph = placeholder((), "int32")
    max_it_ph = placeholder((), "int32")
    # Large >= 1 KB weight captured inside loop body to verify shared external initializer scope.
    w_large = np.linspace(0.1, 0.9, 512, dtype="float32").reshape(4, 128)
    proj_outer = ops.matmul(x_ph, w_large)[:, :4]

    def cond_fn(step, state):
        return step < limit_ph

    def body_fn(step, state):
        return step + 1, {
            "sum": state["sum"] + proj_outer + ops.cast(step, "float32"),
            "bf16": state["bf16"] + ops.cast(0.5, "bfloat16"),
        }

    init_state = {
        "sum": ops.zeros_like(x_ph),
        "bf16": ops.cast(x_ph, "bfloat16"),
    }
    final_step, final_state = ops.while_loop(
        cond_fn,
        body_fn,
        [ops.convert_to_tensor(0, "int32"), init_state],
        maximum_iterations=max_it_ph,
    )
    # List input must return a list.
    res_list = ops.while_loop(
        lambda i: i < 2, lambda i: [i + 1], [ops.convert_to_tensor(0, "int32")]
    )
    assert isinstance(res_list, list)
    # Single non-sequence state must return a single tensor, not a tuple.
    single_res = ops.while_loop(
        lambda v: ops.sum(v) < 10.0, lambda v: v + 3.0, x_ph[:, 0]
    )
    assert not isinstance(single_res, (list, tuple))

    # Growing tensor shape relaxation inside while_loop: (None, 1) -> (None, None).
    # Reading `ops.shape(t)[1]` inside the body verifies the body was re-traced with
    # `t.shape[1] == None` rather than hardcoded static `1`.
    _, grown, len_acc = ops.while_loop(
        lambda i, t, s: i < limit_ph,
        lambda i, t, s: (
            i + 1,
            ops.concatenate([t, x_ph[:, :1]], axis=1),
            s + ops.cast(ops.shape(t)[1], "int32"),
        ),
        (ops.convert_to_tensor(0, "int32"), x_ph[:, :1], ops.convert_to_tensor(0, "int32")),
    )
    assert grown.shape == (None, None)

    sess, in_names = build_session(
        [x_ph, limit_ph, max_it_ph],
        [final_step, final_state["sum"], final_state["bf16"], res_list[0], single_res, grown, len_acc],
    )
    x_np = np.array([[1.0, 2.0, 0.5, -1.0], [0.5, -0.5, 1.5, 2.0]], dtype="float32")
    p_np = (x_np @ w_large)[:, :4]

    # Case 1: cond stops at limit=3 before max_iterations=10.
    st1, sum1, bf1, rl1, sr1, gr1, la1 = run_session(
        sess, in_names, [x_np, np.int32(3), np.int32(10)]
    )
    assert int(st1) == 3
    np.testing.assert_allclose(sum1, 3.0 * p_np + (0.0 + 1.0 + 2.0), rtol=1e-5, atol=1e-5)
    assert bf1.dtype == BF16
    np.testing.assert_allclose(bf1.astype("float32"), x_np + 1.5, rtol=2e-2, atol=2e-2)
    assert int(rl1) == 2
    np.testing.assert_allclose(sr1, x_np[:, 0] + 6.0, rtol=1e-5)
    assert gr1.shape == (2, 4)
    # Lengths across the 3 iterations were 1, 2, 3 -> sum = 6 (would be 3 without re-trace).
    assert int(la1) == 6
    np.testing.assert_allclose(gr1, np.repeat(x_np[:, :1], 4, axis=1))

    # Case 2: max_iterations=2 stops before limit=5.
    st2, sum2, bf2, _, _, gr2, _ = run_session(
        sess, in_names, [x_np, np.int32(5), np.int32(2)]
    )
    assert int(st2) == 2
    np.testing.assert_allclose(sum2, 2.0 * p_np + 1.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(bf2.astype("float32"), x_np + 1.0, rtol=2e-2, atol=2e-2)
    assert gr2.shape == (2, 5 + 1)

    # Case 3: 0 iterations when limit=0 or negative max_iterations=-3.
    st0, sum0, bf0, _, _, gr0, la0 = run_session(
        sess, in_names, [x_np, np.int32(0), np.int32(10)]
    )
    assert int(st0) == 0
    assert int(la0) == 0
    np.testing.assert_array_equal(sum0, np.zeros_like(x_np))
    np.testing.assert_allclose(bf0.astype("float32"), x_np, rtol=2e-2, atol=2e-2)
    assert gr0.shape == (2, 1)

    st_neg, _, _, _, _, _, _ = run_session(
        sess, in_names, [x_np, np.int32(5), np.int32(-3)]
    )
    assert int(st_neg) == 0

    with pytest.raises(ValueError, match="changed state tensor rank"):
        ops.while_loop(
            lambda v: True,
            lambda v: ops.expand_dims(v, 0),
            x_ph,
            maximum_iterations=1,
        )


def test_symbolic_fori_loop_and_cond_with_nesting():
    x_ph = placeholder((None, 3), "float32")
    lo_ph = placeholder((), "int32")
    hi_ph = placeholder((), "int32")
    pred_ph = placeholder((), "bool")

    # fori_loop over [lo, hi) accumulating asymmetric index weights (2*i on even, -i on odd)
    # so shifting `i` by `lo` changes the result (2*2 - 3 + 2*4 - 5 = 4 vs 0 - 1 + 4 - 3 = 0).
    acc = ops.fori_loop(
        lo_ph,
        hi_ph,
        lambda i, val: ops.cond(
            ops.equal(i % 2, 0),
            lambda: val + x_ph * ops.cast(2 * i, "float32"),
            lambda: val - x_ph * ops.cast(i, "float32"),
        ),
        ops.zeros_like(x_ph),
    )
    # Top-level cond merging different dynamic shapes (None, 2) vs (None, 3) -> (None, None)
    # and promoting int32 vs float32 -> float32.
    dyn_branch = ops.cond(
        pred_ph,
        lambda: (acc[:, :2], ops.convert_to_tensor(5, "int32")),
        lambda: (acc, ops.convert_to_tensor(2.5, "float32")),
    )
    assert dyn_branch[0].shape == (None, None)
    assert dyn_branch[1].dtype == "float32"

    x_np = np.array([[2.0, -1.0, 4.0]], dtype="float32")
    got_t, model = run_graph(
        [x_ph, lo_ph, hi_ph, pred_ph],
        [acc, dyn_branch[0], dyn_branch[1]],
        [x_np, np.int32(2), np.int32(6), np.bool_(True)],
    )
    onnx.checker.check_model(model, full_check=True)
    # i = 2 (+4), 3 (-3), 4 (+8), 5 (-5) => net multiplier = 4 - 3 + 8 - 5 = +4
    expected = 4.0 * x_np
    np.testing.assert_allclose(got_t[0], expected, rtol=1e-6)
    np.testing.assert_allclose(got_t[1], expected[:, :2], rtol=1e-6)
    assert float(got_t[2]) == 5.0

    got_f, _ = run_graph(
        [x_ph, lo_ph, hi_ph, pred_ph],
        [acc, dyn_branch[0], dyn_branch[1]],
        [x_np, np.int32(5), np.int32(2), np.bool_(False)],
    )
    # hi <= lo -> 0 iterations
    np.testing.assert_array_equal(got_f[0], np.zeros_like(x_np))
    assert got_f[1].shape == (1, 3)
    assert float(got_f[2]) == 2.5

    with pytest.raises(ValueError, match="same number of tensors"):
        ops.cond(pred_ph, lambda: (x_ph, x_ph), lambda: (x_ph,))
    with pytest.raises(ValueError, match="equal rank"):
        ops.cond(pred_ph, lambda: x_ph, lambda: x_ph[0])


def test_random_ops_symbolic_and_eager_with_bfloat16_and_categorical():
    # 1. Categorical on 2D and 3D logits with -inf masking across dtypes.
    logits_2d = np.array(
        [[-np.inf, 30.0, -np.inf, -30.0], [30.0, -np.inf, -np.inf, -np.inf]],
        dtype="float32",
    )
    for dt in ("float32", "float16", "float64", "bfloat16"):
        l_cast = logits_2d.astype(BF16 if dt == "bfloat16" else dt)
        eager_c = keras.random.categorical(l_cast, 4, dtype="int32", seed=11)
        assert eager_c.dtype == np.int32
        np.testing.assert_array_equal(
            eager_c, np.array([[1, 1, 1, 1], [0, 0, 0, 0]], dtype="int32")
        )
        l_ph = placeholder((None, 4), dt)
        sym_c = keras.random.categorical(l_ph, 4, dtype="int32", seed=11)
        sess, names = build_session([l_ph], [sym_c])
        traced_c = run_session(sess, names, [l_cast])[0]
        assert traced_c.dtype == np.int32
        np.testing.assert_array_equal(
            traced_c, np.array([[1, 1, 1, 1], [0, 0, 0, 0]], dtype="int32")
        )

    # 3D categorical via backend random module + 0 samples edge case.
    l3_ph = placeholder((None, 2, 3), "float32")
    c3 = keras_onnxruntime.src.random.categorical(l3_ph, 2, dtype="int64", seed=3)
    c0 = keras_onnxruntime.src.random.categorical(l3_ph, 0, dtype="int32", seed=3)
    l3_np = np.array(
        [[[-1e9, -1e9, 20.0], [20.0, -1e9, -1e9]]], dtype="float32"
    )
    (got_c3, got_c0), _ = run_graph([l3_ph], [c3, c0], [l3_np])
    np.testing.assert_array_equal(
        got_c3, np.array([[[2, 2], [0, 0]]], dtype="int64")
    )
    assert got_c0.shape == (1, 2, 0) and got_c0.dtype == np.int32
    np.testing.assert_array_equal(
        keras_onnxruntime.src.random.categorical(l3_np, 2, dtype="int64", seed=3),
        got_c3,
    )

    # Symbolic normal, uniform, truncated_normal, randint, dropout across dtypes.
    x_ph = placeholder((None, 64), "bfloat16")
    bsz = ops.shape(x_ph)[0]
    r_norm = keras.random.normal((bsz, 64), mean=2.0, stddev=0.5, dtype="bfloat16", seed=9)
    r_unif = keras.random.uniform((bsz, 64), minval=-3.0, maxval=-1.0, dtype="bfloat16", seed=9)
    r_trunc = keras.random.truncated_normal((bsz, 64), mean=1.0, stddev=2.0, dtype="bfloat16", seed=9)
    r_int = keras.random.randint((bsz, 64), minval=5, maxval=9, dtype="int32", seed=9)
    r_drop = keras.random.dropout(x_ph, rate=0.5, noise_shape=(None, 1), seed=9)

    sess, names = build_session([x_ph], [r_norm, r_unif, r_trunc, r_int, r_drop])
    x_bf16 = np.ones((8, 64), dtype=BF16)
    vn, vu, vt, vi, vd = run_session(sess, names, [x_bf16])
    assert vn.dtype == BF16 and vu.dtype == BF16 and vt.dtype == BF16 and vd.dtype == BF16
    assert np.all((vu.astype("float32") >= -3.0) & (vu.astype("float32") <= -1.0))
    # Truncated normal must stay strictly within [mean - 2*stddev, mean + 2*stddev] = [-3, 5].
    assert np.all((vt.astype("float32") >= -3.05) & (vt.astype("float32") <= 5.05))
    assert vi.dtype == np.int32 and np.all((vi >= 5) & (vi < 9))
    # noise_shape=(None, 1) broadcasts per row: each row in `vd` is all-0 or all-2.
    row_vals = vd.astype("float32")
    for row in row_vals:
        assert np.all(row == 0.0) or np.allclose(row, 2.0)


def test_bfloat16_ops_variables_zero_copy_weights_and_mixed_precision_model():
    # 1. Variable creation, read-only buffer, and >1 KB zero-copy external initializer.
    w_init = np.linspace(-1.0, 1.0, 1024, dtype="float32").reshape(32, 32).astype(BF16)
    var_bf16 = keras.Variable(w_init, dtype="bfloat16")
    assert var_bf16.dtype == "bfloat16"
    assert var_bf16.numpy().dtype == BF16
    with pytest.raises(ValueError):
        var_bf16._value[0, 0] = BF16(9.0)

    # 2. Eager vs Symbolic parity in bfloat16 across math, nn, reductions, and image ops.
    x_f32 = np.linspace(-1.5, 1.5, 24, dtype="float32").reshape(2, 4, 3)
    x_bf = x_f32.astype(BF16)
    ph = placeholder((None, 4, 3), "bfloat16")

    def _bf16_bundle(t):
        pos = ops.abs(t) + ops.cast(0.25, "bfloat16")
        return [
            ops.erf(t),
            ops.rsqrt(pos),
            ops.logsumexp(t, axis=-1),
            ops.gelu(t, approximate=False),
            ops.gelu(t, approximate=True),
            ops.softmax(t, axis=-1),
            ops.prod(pos, axis=-1),
            ops.var(t, axis=-1),
            ops.argmax(t, axis=-1),
            ops.cumsum(t, axis=1),
            ops.layer_normalization(t),
            ops.rms_normalization(t),
        ]

    eager_outs = _bf16_bundle(x_bf)
    sess, names = build_session([ph], _bf16_bundle(ph))
    traced_outs = run_session(sess, names, [x_bf])
    for eo, to in zip(eager_outs, traced_outs):
        eo_arr = np.asarray(eo)
        assert eo_arr.dtype == to.dtype
        if eo_arr.dtype == BF16:
            np.testing.assert_allclose(
                to.astype("float32"), eo_arr.astype("float32"), rtol=2e-2, atol=2e-2
            )
        else:
            np.testing.assert_array_equal(to, eo_arr)

    # nan_to_num, isnan, isinf on bfloat16 with actual NaN and +/-Inf values.
    special_bf = np.array([np.nan, np.inf, -np.inf, 1.5], dtype=BF16)
    sp_ph = placeholder((None,), "bfloat16")
    sp_sess, sp_names = build_session(
        [sp_ph],
        [
            ops.isnan(sp_ph),
            ops.isinf(sp_ph),
            ops.nan_to_num(sp_ph, nan=0.0, posinf=100.0, neginf=-100.0),
        ],
    )
    s_nan, s_inf, s_clean = run_session(sp_sess, sp_names, [special_bf])
    np.testing.assert_array_equal(s_nan, [True, False, False, False])
    np.testing.assert_array_equal(s_inf, [False, True, True, False])
    assert s_clean.dtype == BF16
    np.testing.assert_allclose(
        s_clean.astype("float32"), [0.0, 100.0, -100.0, 1.5], rtol=1e-2
    )
    np.testing.assert_allclose(
        ops.nan_to_num(special_bf, nan=0.0, posinf=100.0, neginf=-100.0).astype("float32"),
        [0.0, 100.0, -100.0, 1.5],
        rtol=1e-2,
    )

    # Conv, MaxPool, AveragePool, dot_product_attention, and image.resize in bfloat16.
    img_bf = np.linspace(0.0, 1.0, 2 * 4 * 4 * 3, dtype="float32").reshape(2, 4, 4, 3).astype(BF16)
    ker_bf = np.full((2, 2, 3, 4), 0.25, dtype=BF16)
    img_ph = placeholder((None, 4, 4, 3), "bfloat16")
    vis_sess, vis_names = build_session(
        [img_ph],
        [
            ops.conv(img_ph, ker_bf, padding="same"),
            ops.max_pool(img_ph, pool_size=2),
            ops.average_pool(img_ph, pool_size=2),
            keras.ops.image.resize(img_ph, (6, 6), interpolation="bilinear"),
            keras.ops.image.rgb_to_grayscale(img_ph),
        ],
    )
    v_conv, v_mp, v_ap, v_res, v_gray = run_session(vis_sess, vis_names, [img_bf])
    for t_out, e_out in (
        (v_conv, ops.conv(img_bf, ker_bf, padding="same")),
        (v_mp, ops.max_pool(img_bf, pool_size=2)),
        (v_ap, ops.average_pool(img_bf, pool_size=2)),
        (v_res, keras.ops.image.resize(img_bf, (6, 6), interpolation="bilinear")),
        (v_gray, keras.ops.image.rgb_to_grayscale(img_bf)),
    ):
        assert t_out.dtype == BF16 and e_out.dtype == BF16
        np.testing.assert_allclose(
            t_out.astype("float32"), e_out.astype("float32"), rtol=2e-2, atol=2e-2
        )

    q_bf = np.linspace(-0.5, 0.5, 2 * 4 * 2 * 8, dtype="float32").reshape(2, 4, 2, 8).astype(BF16)
    q_ph = placeholder((None, 4, 2, 8), "bfloat16")
    attn_sess, attn_names = build_session(
        [q_ph], [ops.dot_product_attention(q_ph, q_ph, q_ph, is_causal=True)]
    )
    attn_t = run_session(attn_sess, attn_names, [q_bf])[0]
    attn_e = ops.dot_product_attention(q_bf, q_bf, q_bf, is_causal=True)
    assert attn_t.dtype == BF16 and attn_e.dtype == BF16
    np.testing.assert_allclose(
        attn_t.astype("float32"), attn_e.astype("float32"), rtol=2e-2, atol=2e-2
    )

    # 3. End-to-end Keras Model.predict and Model.evaluate under mixed_bfloat16.
    prev_policy = keras.mixed_precision.dtype_policy()
    try:
        keras.mixed_precision.set_dtype_policy("mixed_bfloat16")
        inp = keras.Input(shape=(32,), dtype="bfloat16")
        h = keras.layers.Dense(48, activation="gelu")(inp)
        h = keras.layers.LayerNormalization()(h)
        out = keras.layers.Dense(4)(h)
        model = keras.Model(inp, out)
        model.compile(loss="mse", metrics=["mae"])

        x_data = np.linspace(-1.0, 1.0, 3 * 32, dtype="float32").reshape(3, 32).astype(BF16)
        y_data = np.zeros((3, 4), dtype=BF16)
        pred_bf = model.predict(x_data, verbose=0)
        eager_bf = model(x_data, training=False)
        assert pred_bf.dtype == BF16
        np.testing.assert_allclose(
            pred_bf.astype("float32"), np.asarray(eager_bf).astype("float32"), rtol=2e-2, atol=2e-2
        )
        eval_logs = model.evaluate(x_data, y_data, verbose=0, return_dict=True)
        assert np.isfinite(eval_logs["loss"]) and eval_logs["loss"] >= 0.0
    finally:
        keras.mixed_precision.set_dtype_policy(prev_policy)


def test_make_generate_function_kerashub_policies_caching_and_fallback():
    keras_hub = pytest.importorskip("keras_hub")
    prev_policy = keras.mixed_precision.dtype_policy()
    try:
        for policy in ("float32", "mixed_float16", "mixed_bfloat16"):
            keras.mixed_precision.set_dtype_policy(policy)
            keras.utils.set_random_seed(404)
            bb = keras_hub.models.GemmaBackbone(
                vocabulary_size=48,
                num_layers=2,
                num_query_heads=2,
                num_key_value_heads=1,
                hidden_dim=16,
                intermediate_dim=32,
                head_dim=8,
                use_sliding_window_attention=True,
                sliding_window_size=4,
                dropout=0.0,
            )
            lm = keras_hub.models.GemmaCausalLM(backbone=bb, preprocessor=None)
            lm.compile(sampler="greedy")
            gen_fn = keras_onnxruntime.make_generate_function(
                lm, lm.generate_step, static_argnames=("stop_token_ids",)
            )

            batch2 = {
                "token_ids": np.array([[1, 6, 9, 0, 0, 0], [1, 4, 0, 0, 0, 0]], dtype="int32"),
                "padding_mask": np.array([[True, True, True, False, False, False], [True, True, False, False, False, False]]),
            }
            out_b2 = gen_fn(batch2, stop_token_ids=(2,))
            ref_b2 = lm.generate_step(batch2, stop_token_ids=(2,))
            np.testing.assert_array_equal(
                np.asarray(out_b2["token_ids"]), np.asarray(ref_b2["token_ids"])
            )

            # Dynamic batch reuse: batch=1 uses the same compiled session without re-tracing.
            batch1 = {k: v[:1] for k, v in batch2.items()}
            out_b1 = gen_fn(batch1, stop_token_ids=(2,))
            ref_b1 = lm.generate_step(batch1, stop_token_ids=(2,))
            np.testing.assert_array_equal(
                np.asarray(out_b1["token_ids"]), np.asarray(ref_b1["token_ids"])
            )

        keras.mixed_precision.set_dtype_policy("float32")

        # Weight mutation invalidates the cached generate session automatically.
        for v in lm.trainable_variables:
            v.assign(ops.zeros_like(v))
        zeroed_out = gen_fn(batch1, stop_token_ids=(2,))
        zeroed_ref = lm.generate_step(batch1, stop_token_ids=(2,))
        np.testing.assert_array_equal(
            np.asarray(zeroed_out["token_ids"]), np.asarray(zeroed_ref["token_ids"])
        )

        # `run_eagerly=True` bypasses session compilation.
        lm.run_eagerly = True
        step_ref = lm.generate_step
        assert (
            keras_onnxruntime.make_generate_function(lm, step_ref) is step_ref
        )

        # Custom `generate_step` that requires concrete `int(x.shape[0])` falls back cleanly to static batch.
        trace_calls = []

        def static_batch_step(x, scale=2):
            trace_calls.append(x.shape[0])
            bsz = int(x.shape[0])  # raises TypeError when x.shape[0] is None!
            return x + bsz * scale

        fn_static = keras_onnxruntime.make_generate_function(
            None, static_batch_step, static_argnames=("scale",)
        )
        res_s = fn_static(np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32"), scale=3)
        np.testing.assert_allclose(
            res_s, np.array([[7.0, 8.0], [9.0, 10.0]], dtype="float32")
        )
        # First attempt saw None, fallback saw 2; second call hits cache without re-tracing!
        assert trace_calls == [None, 2]
        _ = fn_static(np.array([[5.0, 6.0], [7.0, 8.0]], dtype="float32"), scale=3)
        assert trace_calls == [None, 2]
    finally:
        keras.mixed_precision.set_dtype_policy(prev_policy)


def test_run_session_np_generic_scalars_and_raw_session_bf16_output():
    # D1: `run_session` on pure float32/int32/bool graph with `np.generic` scalars.
    x_ph = placeholder((None, 3), "float32")
    k_ph = placeholder((), "int32")
    p_ph = placeholder((), "bool")
    out = ops.where(p_ph, x_ph + ops.cast(k_ph, "float32"), x_ph - 1.0)
    sess, in_names = build_session([x_ph, k_ph, p_ph], [out])
    x_np = np.array([[1.0, 2.0, 3.0]], dtype="float32")
    got = run_session(sess, in_names, [x_np, np.int32(4), np.bool_(True)])[0]
    np.testing.assert_allclose(got, x_np + 4.0)

    # D2: `run_graph` builds a raw `ort.InferenceSession` without `_has_bf16_output` preset.
    f_ph = placeholder((None, 3), "float32")
    bf_res, model = run_graph([f_ph], ops.cast(f_ph, "bfloat16"), [x_np])
    onnx.checker.check_model(model, full_check=True)
    assert bf_res[0].dtype == BF16
    np.testing.assert_allclose(bf_res[0].astype("float32"), x_np, rtol=1e-2)


def test_compile_generate_signature_isolation_varargs_and_cache_eviction():
    import weakref

    # D3a: Dicts with identical leaf shapes/dtypes but distinct keys must not collide.
    def dict_step(inputs):
        if "padding_mask" in inputs:
            return inputs["token_ids"] + inputs["padding_mask"]
        return inputs["token_ids"] - inputs["segment_ids"]

    fn_dict = keras_onnxruntime.make_generate_function(None, dict_step)
    a = np.array([[10, 20]], dtype="int32")
    b = np.array([[1, 2]], dtype="int32")
    np.testing.assert_array_equal(
        fn_dict({"token_ids": a, "padding_mask": b}), np.array([[11, 22]], dtype="int32")
    )
    np.testing.assert_array_equal(
        fn_dict({"token_ids": a, "segment_ids": b}), np.array([[9, 18]], dtype="int32")
    )

    # D3b: `**kwargs` with distinct keyword names and identical scalar values must not collide.
    def kw_step(x, **kwargs):
        if "alpha" in kwargs:
            return x + kwargs["alpha"]
        return x * kwargs["beta"]

    fn_kw = keras_onnxruntime.make_generate_function(None, kw_step)
    x_val = np.array([[2.0, 3.0]], dtype="float32")
    np.testing.assert_allclose(fn_kw(x_val, alpha=5.0), [[7.0, 8.0]])
    np.testing.assert_allclose(fn_kw(x_val, beta=5.0), [[10.0, 15.0]])

    # D3c: `*args` numeric scalars become dynamic 0-D tensors (single trace across values),
    # and `set` / `frozenset` static args hash cleanly without `id()` fallback.
    vararg_traces = []

    def vararg_step(x, *extra, stops=None):
        vararg_traces.append(stops)
        total = x + extra[0] * extra[1]
        if stops and 2 in stops:
            total = total + 100.0
        return total

    fn_va = keras_onnxruntime.make_generate_function(
        None, vararg_step, static_argnames=("stops",)
    )
    np.testing.assert_allclose(fn_va(x_val, 2.0, 3.0, stops={2, 3}), [[108.0, 109.0]])
    np.testing.assert_allclose(fn_va(x_val, 4.0, 5.0, stops={3, 2}), [[122.0, 123.0]])
    assert len(vararg_traces) == 1

    # D4: Cached output skeleton does not retain `ONNXKerasTensor` nodes, stale sessions
    # are evicted on weight updates, and double-assign ABA cannot reuse stale sessions.
    class TinyHolder:
        def __init__(self):
            self.w = keras.Variable(np.ones((2, 2), dtype="float32"))
            self.variables = [self.w]

        def step(self, x):
            y = ops.matmul(x, self.w)
            return {"out": y}

    holder = TinyHolder()
    traced_node_refs = []
    orig_step = holder.step

    def spied_step(x):
        res = orig_step(x)
        if hasattr(res["out"], "node") and res["out"].node is not None:
            traced_node_refs.append(weakref.ref(res["out"]))
        return res

    fn_h = keras_onnxruntime.make_generate_function(holder, spied_step)
    out1 = fn_h(np.array([[1.0, 2.0]], dtype="float32"))
    np.testing.assert_allclose(out1["out"], [[3.0, 3.0]])
    import gc

    gc.collect()
    assert traced_node_refs and traced_node_refs[0]() is None

    # Double assign between calls (guards against CPython id() ABA reuse) + cache eviction check.
    holder.w.assign(np.full((2, 2), 2.0, dtype="float32"))
    holder.w.assign(np.full((2, 2), 4.0, dtype="float32"))
    out2 = fn_h(np.array([[1.0, 2.0]], dtype="float32"))
    np.testing.assert_allclose(out2["out"], [[12.0, 12.0]])


def test_random_edge_cases_categorical_seeds_static_tracing_randint_and_dropout():
    # D5: Symbolic + eager `categorical` on all-`-inf`, `+inf`, `NaN`, empty batch `(0, 4)`,
    # and static `num_classes == 0` validation.
    with pytest.raises(ValueError, match="num_classes"):
        keras_onnxruntime.src.random.categorical(
            placeholder((2, 0), "float32"), 1
        )

    l_ph = placeholder((None, 4), "float32")
    cat_sym = keras.random.categorical(l_ph, 3, dtype="int32", seed=5)
    sess_c, names_c = build_session([l_ph], [cat_sym])

    empty_out = run_session(sess_c, names_c, [np.empty((0, 4), dtype="float32")])[0]
    assert empty_out.shape == (0, 3) and empty_out.dtype == np.int32

    extreme_logits = np.array(
        [
            [-np.inf, -np.inf, -np.inf, -np.inf],
            [-1.0, np.inf, -2.0, -np.inf],
            [np.nan, 1.0, 2.0, 3.0],
        ],
        dtype="float32",
    )
    ext_traced = run_session(sess_c, names_c, [extreme_logits])[0]
    ext_eager = keras.random.categorical(extreme_logits, 3, dtype="int32", seed=5)
    assert np.all((ext_traced >= 0) & (ext_traced < 4))
    assert np.all((ext_eager >= 0) & (ext_eager < 4))
    # Row 1 has a single +inf at index 1, so both must pick index 1 exclusively.
    np.testing.assert_array_equal(ext_traced[1], [1, 1, 1])
    np.testing.assert_array_equal(ext_eager[1], [1, 1, 1])

    # D6: Consecutive `SeedGenerator` steps (both small and 10^9 scale) produce distinct
    # exact 24-bit float32 ONNX seeds without rounding collisions.
    for init_s in (42, 500_000_000):
        sg = keras.random.SeedGenerator(init_s)
        attrs = [
            keras_onnxruntime.src.random._onnx_seed_attr(sg)["seed"]
            for _ in range(6)
        ]
        f32_attrs = [float(np.float32(v)) for v in attrs]
        assert f32_attrs == attrs
        assert len(set(f32_attrs)) == 6

    # D7: Static-shape `random.uniform((2, 4))` inside a compiled function must emit a
    # live ONNX RNG op (varying across calls) rather than baking a constant array.
    def add_static_noise(x):
        return x + keras.random.uniform((2, 4), seed=None)

    fn_noise = keras_onnxruntime.make_generate_function(None, add_static_noise)
    z_in = np.zeros((2, 4), dtype="float32")
    n1 = fn_noise(z_in)
    n2 = fn_noise(z_in)
    assert not np.allclose(n1, n2)

    # D8: Symbolic `randint` on `int16`, `uint16`, `int8` (maxval=128), and `uint8` (maxval=256).
    b_ph = placeholder((None,), "int32")
    bsz = ops.shape(b_ph)[0]
    ri_i16 = keras.random.randint((bsz, 16), -5, 5, dtype="int16", seed=3)
    ri_u16 = keras.random.randint((bsz, 16), 0, 1000, dtype="uint16", seed=3)
    ri_i8 = keras.random.randint((bsz, 16), -128, 128, dtype="int8", seed=3)
    ri_u8 = keras.random.randint((bsz, 16), 0, 256, dtype="uint8", seed=3)
    ri_sess, ri_names = build_session([b_ph], [ri_i16, ri_u16, ri_i8, ri_u8])
    v_i16, v_u16, v_i8, v_u8 = run_session(
        ri_sess, ri_names, [np.zeros((4,), dtype="int32")]
    )
    assert v_i16.dtype == np.int16 and np.all((v_i16 >= -5) & (v_i16 < 5))
    assert v_u16.dtype == np.uint16 and np.all(v_u16 < 1000)
    assert v_i8.dtype == np.int8
    assert v_u8.dtype == np.uint8

    # D9a: Symbolic `dropout` with symbolic `rate`.
    dx_ph = placeholder((None, 32), "float32")
    rate_ph = placeholder((), "float32")
    d_sym = keras.random.dropout(dx_ph, rate=rate_ph, seed=12)
    d_sess, d_names = build_session([dx_ph, rate_ph], [d_sym])
    ones_dx = np.ones((4, 32), dtype="float32")
    d_zero = run_session(d_sess, d_names, [ones_dx, np.float32(0.0)])[0]
    d_full = run_session(d_sess, d_names, [ones_dx, np.float32(1.0)])[0]
    d_half = run_session(d_sess, d_names, [ones_dx, np.float32(0.5)])[0]
    np.testing.assert_allclose(d_zero, 1.0)
    np.testing.assert_allclose(d_full, 0.0)
    assert np.all((d_half == 0.0) | np.isclose(d_half, 2.0))

    # D9b: `while_loop` and `fori_loop` with concrete initial `loop_vars` closing over
    # outer symbolic tensors in `cond` or `body`.
    lim_ph = placeholder((), "int32")
    vec_ph = placeholder((None, 3), "float32")
    w_concrete_init = ops.while_loop(lambda i: i < lim_ph, lambda i: i + 1, 0)
    _, w_body_cap = ops.while_loop(
        lambda i, acc: i < 3,
        lambda i, acc: (i + 1, acc + vec_ph),
        (0, np.zeros((1, 3), dtype="float32")),
    )
    f_body_cap = ops.fori_loop(
        0, 3, lambda i, acc: acc + vec_ph * ops.cast(i + 1, "float32"), np.zeros((1, 3), dtype="float32")
    )
    cap_sess, cap_names = build_session(
        [lim_ph, vec_ph], [w_concrete_init, w_body_cap, f_body_cap]
    )
    c_i, c_w, c_f = run_session(
        cap_sess, cap_names, [np.int32(7), np.array([[2.0, -1.0, 0.5]], dtype="float32")]
    )
    assert int(c_i) == 7
    np.testing.assert_allclose(c_w, [[6.0, -3.0, 1.5]])
    np.testing.assert_allclose(c_f, [[12.0, -6.0, 3.0]])


def test_unbuilt_layer_compute_output_spec_make_generate_and_eager_loop_counts():
    from keras.src import backend

    # R2-1a: `compute_output_spec` on unbuilt layers with random/orthogonal initializers.
    dense_ortho = keras.layers.Dense(4, kernel_initializer="orthogonal")
    spec = backend.compute_output_spec(
        dense_ortho, keras.KerasTensor((None, 6))
    )
    assert spec.shape == (None, 4) and spec.dtype == "float32"

    # R2-1b: `make_generate_function` on unbuilt layers (both `model=layer` and `model=None`)
    # must bake the post-`StatelessScope` initialized weights and retain dynamic batching.
    init_counter = [0]

    def stateful_init(shape, dtype=None):
        init_counter[0] += 1
        return np.full(shape, float(init_counter[0]), dtype=dtype or "float32")

    dense_unbuilt = keras.layers.Dense(5, kernel_initializer=stateful_init)
    fn_layer = keras_onnxruntime.make_generate_function(
        dense_unbuilt, dense_unbuilt
    )
    x_b2 = np.array(
        [[1.0, -2.0, 0.5], [0.25, 3.0, -1.5]], dtype="float32"
    )
    x_b1 = x_b2[:1]
    y_b2 = fn_layer(x_b2)
    np.testing.assert_allclose(
        y_b2, np.asarray(dense_unbuilt(x_b2)), rtol=1e-5, atol=1e-5
    )
    count_after_first = init_counter[0]
    y_b1 = fn_layer(x_b1)
    assert init_counter[0] == count_after_first
    np.testing.assert_allclose(
        y_b1, np.asarray(dense_unbuilt(x_b1)), rtol=1e-5, atol=1e-5
    )

    dense_closed = keras.layers.Dense(4, kernel_initializer=stateful_init)
    fn_closed = keras_onnxruntime.make_generate_function(
        None, lambda t: dense_closed(t)
    )
    yc_b2 = fn_closed(x_b2)
    np.testing.assert_allclose(
        yc_b2, np.asarray(dense_closed(x_b2)), rtol=1e-5, atol=1e-5
    )

    # R2-2: Eager `while_loop` and `fori_loop` execute each step once (never step 0 twice),
    # advance `SeedGenerator` exact trip counts, and support unbuilt layers inside eager bodies.
    w_steps = []
    sg_w = keras.random.SeedGenerator(123)

    def w_body(i, acc):
        w_steps.append(int(i))
        noise = keras.random.uniform((2,), seed=sg_w)
        return i + 1, acc + noise

    w_i, _ = ops.while_loop(
        lambda i, _: i < 4, w_body, (0, np.zeros((2,), dtype="float32"))
    )
    assert int(w_i) == 4
    assert w_steps == [0, 1, 2, 3]
    assert int(sg_w.state.numpy()[1]) == 4

    f_steps = []
    sg_f = keras.random.SeedGenerator(456)

    def f_body(i, acc):
        f_steps.append(int(i))
        return acc + keras.random.uniform((2,), seed=sg_f)

    _ = ops.fori_loop(0, 4, f_body, np.zeros((2,), dtype="float32"))
    assert f_steps == [0, 1, 2, 3]
    assert int(sg_f.state.numpy()[1]) == 4

    never_called = []
    _ = ops.while_loop(
        lambda i: i < 0, lambda i: (never_called.append(i) or i + 1), 0
    )
    _ = ops.fori_loop(
        5, 2, lambda i, v: (never_called.append(i) or v), 10
    )
    assert never_called == []

    eager_loop_dense = keras.layers.Dense(3)
    x_init = np.ones((2, 3), dtype="float32")
    looped = ops.fori_loop(0, 2, lambda _i, h: eager_loop_dense(h), x_init)
    np.testing.assert_allclose(
        looped,
        np.asarray(eager_loop_dense(eager_loop_dense(x_init))),
        rtol=1e-5,
        atol=1e-5,
    )
