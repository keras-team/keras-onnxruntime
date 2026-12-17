"""ONNX Runtime InferenceSession.

Also covers zero-copy weights, bfloat16 I/O, Trainer, and
make_generate_function.
"""

import gc
import os
import weakref

import ml_dtypes
import numpy as np
import onnx
import pytest
from onnx import TensorProto

import keras
import keras_onnxruntime
from keras import ops
from keras_onnxruntime.src.compiler import build_session
from keras_onnxruntime.src.compiler import placeholder
from keras_onnxruntime.src.compiler import run_session
from keras_onnxruntime.src.compiler.builder import _build_model
from tests.tracing import run_graph

BF16 = ml_dtypes.bfloat16


def _uniform(*shape):
    return (
        np.random.default_rng(17)
        .uniform(0.5, 1.5, size=shape)
        .astype("float32")
    )


def test_external_initializers_zero_copy_non_contiguous_and_readonly_weights():
    dense = keras.layers.Dense(64, input_shape=(64,))
    model = keras.Sequential([dense])
    x = _uniform(3, 64)
    eager = np.asarray(model(x))

    ph = placeholder((None, 64), "float32")
    proto, _, ext_names, ext_arrays = _build_model(
        [ph], [model(ph)], externalize_min_bytes=1024
    )
    assert len(ext_names) == 1 and len(ext_arrays) == 1
    assert len(proto.SerializeToString()) < 2048
    by_name = {init.name: init for init in proto.graph.initializer}
    assert by_name[ext_names[0]].data_location == TensorProto.EXTERNAL
    assert len(by_name[ext_names[0]].raw_data) == 0

    pred = model.predict(x, verbose=0)
    np.testing.assert_allclose(pred, eager, rtol=1e-4, atol=1e-5)
    _, kept_ort_values = model._ort_session._external_buffers
    assert kept_ort_values[0].data_ptr() == dense.kernel._value.ctypes.data

    # In-place mutation of Variable backing array is blocked so session cache
    # cannot silently go stale.
    with pytest.raises(ValueError, match="read-only"):
        dense.kernel.value[...] = 0.0

    dense.kernel.assign(dense.kernel._value * -2.0)
    pred_updated = model.predict(x, verbose=0)
    np.testing.assert_allclose(
        pred_updated, np.asarray(model(x)), rtol=1e-4, atol=1e-5
    )
    assert (
        model._ort_session._external_buffers[1][0].data_ptr()
        == dense.kernel._value.ctypes.data
    )

    # Fortran-contiguous >= 1 KB constant is packed C-contiguously before
    # OrtValue binding.
    non_contig = _uniform(48, 32).T
    assert not non_contig.flags.c_contiguous and non_contig.nbytes >= 1024
    inp = keras.Input((32,))
    nc_model = keras.Model(inp, ops.matmul(inp, non_contig))
    x_nc = _uniform(4, 32)
    np.testing.assert_allclose(
        nc_model.predict(x_nc, verbose=0),
        x_nc @ non_contig,
        rtol=1e-4,
        atol=1e-4,
    )
    assert not os.path.exists("in_memory_external_weights")


@pytest.mark.large
@pytest.mark.skipif(
    os.environ.get("RUN_LARGE_TESTS") != "1",
    reason="Set RUN_LARGE_TESTS=1 to allocate >2.14 GiB weight matrix.",
)
def test_over_2gb_protobuf_limit_model_predict():
    inp = keras.Input(shape=(20480,), dtype="float32")
    dense = keras.layers.Dense(
        28000, use_bias=False, kernel_initializer="zeros"
    )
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
    np.testing.assert_allclose(out[0, :20480], scales, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(out[0, 20480:], 0.0, atol=1e-5)


def test_bfloat16_ortvalue_session_io_and_mixed_bfloat16_predict_evaluate():
    # Scalar `np.generic` inputs + raw InferenceSession `bfloat16` output
    # inspection.
    x_ph = placeholder((None, 3), "float32")
    k_ph = placeholder((), "int32")
    p_ph = placeholder((), "bool")
    sess, in_names = build_session(
        [x_ph, k_ph, p_ph],
        [ops.where(p_ph, x_ph + ops.cast(k_ph, "float32"), x_ph - 1.0)],
    )
    x_np = np.array([[1.0, 2.0, 3.0]], dtype="float32")
    got = run_session(sess, in_names, [x_np, np.int32(4), np.bool_(True)])[0]
    np.testing.assert_allclose(got, x_np + 4.0)

    bf_res, model_proto = run_graph([x_ph], ops.cast(x_ph, "bfloat16"), [x_np])
    onnx.checker.check_model(model_proto, full_check=True)
    assert bf_res[0].dtype == BF16
    np.testing.assert_allclose(bf_res[0].astype("float32"), x_np, rtol=1e-2)

    prev_policy = keras.mixed_precision.dtype_policy()
    try:
        keras.mixed_precision.set_dtype_policy("mixed_bfloat16")
        inp = keras.Input(shape=(32,), dtype="bfloat16")
        h = keras.layers.Dense(48, activation="gelu")(inp)
        h = keras.layers.LayerNormalization()(h)
        out = keras.layers.Dense(4)(h)
        model = keras.Model(inp, out)
        model.compile(loss="mse", metrics=["mae"])

        x_bf = (
            np.linspace(-1.0, 1.0, 96, dtype="float32")
            .reshape(3, 32)
            .astype(BF16)
        )
        y_bf = np.zeros((3, 4), dtype=BF16)
        pred_bf = model.predict(x_bf, verbose=0)
        eager_bf = model(x_bf, training=False)
        assert pred_bf.dtype == BF16
        np.testing.assert_allclose(
            pred_bf.astype("float32"),
            np.asarray(eager_bf).astype("float32"),
            rtol=2e-2,
            atol=2e-2,
        )
        logs = model.evaluate(x_bf, y_bf, verbose=0, return_dict=True)
        assert np.isfinite(logs["loss"]) and logs["loss"] >= 0.0
    finally:
        keras.mixed_precision.set_dtype_policy(prev_policy)


def test_trainer_session_reuse_retrace_triggers_and_evaluate():
    with keras.name_scope("outer"):
        with keras.name_scope("inner"):
            scoped_var = keras.Variable([1.0, 2.0], name="w")
    assert scoped_var.path == "outer/inner/w"

    first = keras.layers.Dense(4)
    second = keras.layers.Dense(2)
    seq = keras.Sequential([keras.Input((3,)), first])
    one, many = _uniform(1, 3), _uniform(5, 3)

    seq.predict(one, verbose=0)
    cached_sess = seq._ort_session
    seq.predict(many, verbose=0)
    assert seq._ort_session is cached_sess

    # Layer addition/removal invalidates cached session.
    seq.add(second)
    np.testing.assert_allclose(
        seq.predict(one, verbose=0), np.asarray(seq(one)), rtol=1e-4, atol=1e-5
    )
    assert seq._ort_session is not cached_sess
    seq.pop()

    # Dict key changes and `None` output preservation.
    class BranchAndNoneModel(keras.Model):
        def call(self, inputs):
            res = (
                inputs["x"] * inputs["scale"]
                if "scale" in inputs
                else inputs["x"] + inputs["offset"]
            )
            return {"out": res, "empty": None}

    bm = BranchAndNoneModel()
    a, b = _uniform(4, 3), _uniform(4, 3)
    r_mul = bm.predict({"x": a, "scale": b}, batch_size=2, verbose=0)
    r_add = bm.predict({"x": a, "offset": b}, batch_size=2, verbose=0)
    assert r_mul["empty"] is None and r_add["empty"] is None
    np.testing.assert_allclose(r_mul["out"], a * b, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(r_add["out"], a + b, rtol=1e-5, atol=1e-6)

    empty_out = bm.predict(
        {
            "x": np.zeros((0, 3), "float32"),
            "scale": np.zeros((0, 3), "float32"),
        },
        batch_size=2,
        verbose=0,
    )
    assert empty_out["out"].shape == (0, 3) and empty_out["empty"] is None

    # evaluate, test_on_batch, run_eagerly=True, and fit NotImplementedError.
    inp = keras.Input((4,))
    eval_model = keras.Model(inp, keras.layers.Dense(2)(inp))
    eval_model.compile(loss="mse", metrics=["mae"])
    xe, ye = _uniform(6, 4), _uniform(6, 2)
    ref_pred = np.asarray(eval_model(xe, training=False))
    loss_v, mae_v = eval_model.evaluate(xe, ye, batch_size=2, verbose=0)
    np.testing.assert_allclose(
        loss_v, float(np.mean((ye - ref_pred) ** 2)), rtol=1e-4, atol=1e-5
    )
    np.testing.assert_allclose(
        mae_v, float(np.mean(np.abs(ye - ref_pred))), rtol=1e-4, atol=1e-5
    )
    batch_logs = eval_model.test_on_batch(xe[:3], ye[:3], return_dict=True)
    assert "loss" in batch_logs and "mae" in batch_logs

    eager_model = keras.Sequential([keras.Input((4,)), keras.layers.Dense(2)])
    eager_model.compile(loss="mse", run_eagerly=True)
    _ = eager_model.predict(xe, verbose=0)
    assert eager_model._ort_session is None

    with pytest.raises(NotImplementedError):
        eval_model.fit(xe, ye, epochs=1, verbose=0)


def test_make_generate_function_caching_fallback_isolation_and_eviction():
    # 1. Static-batch fallback when step requires concrete `int(x.shape[0])`.
    seen_batches = []

    def static_batch_step(x, scale=2):
        seen_batches.append(x.shape[0])
        return x + int(x.shape[0]) * scale

    fn_static = keras_onnxruntime.make_generate_function(
        None, static_batch_step, static_argnames=("scale",)
    )
    res_s = fn_static(np.array([[1.0, 2.0], [3.0, 4.0]], "float32"), scale=3)
    np.testing.assert_allclose(res_s, [[7.0, 8.0], [9.0, 10.0]])
    _ = fn_static(np.array([[5.0, 6.0], [7.0, 8.0]], "float32"), scale=3)
    assert seen_batches == [None, 2]

    # 2. Dict keys, **kwargs, *args scalars, and set static args cache cleanly.
    vararg_traces = []

    def vararg_step(inputs, *extra, stops=None, **kw):
        vararg_traces.append((tuple(sorted(inputs)), tuple(sorted(kw))))
        base = (
            inputs["a"] + extra[0] if "a" in inputs else inputs["b"] - extra[0]
        )
        if "gain" in kw:
            base = base * kw["gain"]
        if stops and 2 in stops:
            base = base + 10.0
        return base

    fn_va = keras_onnxruntime.make_generate_function(
        None, vararg_step, static_argnames=("stops",)
    )
    v = np.array([[2.0, 3.0]], "float32")
    np.testing.assert_allclose(
        fn_va({"a": v}, 1.0, stops={2, 3}, gain=2.0), [[16.0, 18.0]]
    )
    np.testing.assert_allclose(
        fn_va({"a": v}, 4.0, stops={3, 2}, gain=3.0), [[28.0, 31.0]]
    )
    assert len(vararg_traces) == 1
    np.testing.assert_allclose(
        fn_va({"b": v}, 1.0, stops={2, 3}), [[11.0, 12.0]]
    )

    # 3. Output skeleton releases ONNXKerasTensor nodes, unbuilt layers keep
    # post-init weights, and double-assign ABA invalidates cached sessions.
    class Holder:
        def __init__(self):
            self.dense = keras.layers.Dense(2)
            self.run_eagerly = False

        @property
        def variables(self):
            return self.dense.variables

        def step(self, x):
            return {
                "out": self.dense(x)
                + keras.random.uniform((1, 2), seed=None) * 0.0
            }

    holder = Holder()
    node_refs = []

    def spied_step(x):
        out = holder.step(x)
        if hasattr(out["out"], "node") and out["out"].node is not None:
            node_refs.append(weakref.ref(out["out"]))
        return out

    fn_h = keras_onnxruntime.make_generate_function(holder, spied_step)
    x_in = np.array([[1.0, -2.0, 0.5], [0.5, 1.0, -1.0]], "float32")
    np.testing.assert_allclose(
        fn_h(x_in)["out"], np.asarray(holder.dense(x_in)), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        fn_h(x_in[:1])["out"],
        np.asarray(holder.dense(x_in[:1])),
        rtol=1e-5,
        atol=1e-5,
    )
    gc.collect()
    assert node_refs and node_refs[0]() is None

    holder.dense.kernel.assign(np.full((3, 2), 2.0, "float32"))
    holder.dense.kernel.assign(np.full((3, 2), 4.0, "float32"))
    holder.dense.bias.assign(np.zeros((2,), "float32"))
    np.testing.assert_allclose(
        fn_h(x_in[:1])["out"], x_in[:1] @ np.full((3, 2), 4.0, "float32")
    )

    holder.run_eagerly = True
    step_ref = holder.step
    assert (
        keras_onnxruntime.make_generate_function(holder, step_ref) is step_ref
    )


def test_make_generate_function_kerashub_gemma_across_dtype_policies():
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
                "token_ids": np.array(
                    [[1, 6, 9, 0, 0, 0], [1, 4, 0, 0, 0, 0]], dtype="int32"
                ),
                "padding_mask": np.array(
                    [
                        [True, True, True, False, False, False],
                        [True, True, False, False, False, False],
                    ]
                ),
            }
            out_b2 = gen_fn(batch2, stop_token_ids=(2,))
            ref_b2 = lm.generate_step(batch2, stop_token_ids=(2,))
            np.testing.assert_array_equal(
                np.asarray(out_b2["token_ids"]), np.asarray(ref_b2["token_ids"])
            )
            batch1 = {k: v[:1] for k, v in batch2.items()}
            out_b1 = gen_fn(batch1, stop_token_ids=(2,))
            ref_b1 = lm.generate_step(batch1, stop_token_ids=(2,))
            np.testing.assert_array_equal(
                np.asarray(out_b1["token_ids"]), np.asarray(ref_b1["token_ids"])
            )
    finally:
        keras.mixed_precision.set_dtype_policy(prev_policy)
