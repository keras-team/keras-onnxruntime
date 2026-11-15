"""Phase 11: End-to-end KerasHub BERT and Gemma validation and JAX parity."""

import importlib.util
import json
import os
import subprocess
import sys

import keras
import numpy as np
import onnx
import pytest
from keras import ops

from keras_onnxruntime.src.compiler.builder import build_model
from keras_onnxruntime.src.compiler.tensor import placeholder

from .tracing import run_graph

keras_hub = pytest.importorskip("keras_hub")

RNG = np.random.default_rng(202611)


def _jax_python():
    explicit = os.environ.get("KERAS_ORT_JAX_PYTHON")
    if explicit:
        return explicit
    if importlib.util.find_spec("jax") is not None:
        return sys.executable
    return None


def test_phase11_supporting_ops_ground_truth_and_edge_cases():
    # 1. `any` and `all` across axes, tuple axes, scalar, and zero-sized dimensions.
    arr = np.array(
        [[[True, False, True], [True, True, True]], [[False, False, False], [False, True, False]]],
        dtype=bool,
    )
    ph = placeholder((None, 2, 3), "bool")
    for ax in (None, 0, -1, (1, 2)):
        for kd in (False, True):
            got_any, m_any = run_graph([ph], ops.any(ph, axis=ax, keepdims=kd), [arr])
            onnx.checker.check_model(m_any, full_check=True)
            np.testing.assert_array_equal(got_any[0], np.any(arr, axis=ax, keepdims=kd))
            np.testing.assert_array_equal(
                ops.any(arr, axis=ax, keepdims=kd), np.any(arr, axis=ax, keepdims=kd)
            )

            got_all, m_all = run_graph([ph], ops.all(ph, axis=ax, keepdims=kd), [arr])
            onnx.checker.check_model(m_all, full_check=True)
            np.testing.assert_array_equal(got_all[0], np.all(arr, axis=ax, keepdims=kd))
            np.testing.assert_array_equal(
                ops.all(arr, axis=ax, keepdims=kd), np.all(arr, axis=ax, keepdims=kd)
            )

    empty_b = np.zeros((2, 0, 3), dtype=bool)
    eph = placeholder((None, 0, 3), "bool")
    got_e_any, _ = run_graph([eph], ops.any(eph, axis=1), [empty_b])
    got_e_all, _ = run_graph([eph], ops.all(eph, axis=1), [empty_b])
    np.testing.assert_array_equal(got_e_any[0], np.zeros((2, 3), dtype=bool))
    np.testing.assert_array_equal(got_e_all[0], np.ones((2, 3), dtype=bool))

    # 2. `argmax`, `argmin`, and `cumsum` (including axis=None, keepdims, bool promotion, negative zero).
    vals = np.array([[3.0, -1.0, 7.0, 2.0], [-4.0, 5.0, 5.0, -9.0]], dtype="float32")
    vph = placeholder((None, 4), "float32")
    for fn, np_fn in ((ops.argmax, np.argmax), (ops.argmin, np.argmin)):
        for ax, kd in ((None, False), (None, True), (-1, False), (0, True)):
            got, m = run_graph([vph], fn(vph, axis=ax, keepdims=kd), [vals])
            onnx.checker.check_model(m, full_check=True)
            exp = np.asarray(np_fn(vals, axis=ax, keepdims=kd), dtype="int32")
            assert got[0].dtype == np.int32 and got[0].shape == exp.shape
            np.testing.assert_array_equal(got[0], exp)
            np.testing.assert_array_equal(fn(vals, axis=ax, keepdims=kd), exp)

    for nz_arr, exp_max, exp_min in (
        (np.array([-0.0, 0.0], dtype="float32"), 1, 0),
        (np.array([0.0, -0.0], dtype="float32"), 0, 1),
        (np.array([-1e-42, -0.0, 0.0], dtype="float32"), 2, 0),
        (np.array([-0.0, 0.0], dtype="float16"), 1, 0),
        (np.array([0.0, -0.0], dtype="float64"), 0, 1),
    ):
        assert int(ops.argmax(nz_arr)) == exp_max
        assert int(ops.argmin(nz_arr)) == exp_min
        nz_ph = placeholder((None,), nz_arr.dtype)
        got_nz_max, m_nz_max = run_graph([nz_ph], ops.argmax(nz_ph), [nz_arr])
        got_nz_min, m_nz_min = run_graph([nz_ph], ops.argmin(nz_ph), [nz_arr])
        onnx.checker.check_model(m_nz_max, full_check=True)
        onnx.checker.check_model(m_nz_min, full_check=True)
        assert int(got_nz_max[0]) == exp_max
        assert int(got_nz_min[0]) == exp_min

    b_cs = np.array([[True, False, True, True], [False, True, False, True]], dtype=bool)
    bph = placeholder((None, 4), "bool")
    got_cs, m_cs = run_graph([bph], ops.cumsum(bph, axis=1), [b_cs])
    onnx.checker.check_model(m_cs, full_check=True)
    exp_cs = np.cumsum(b_cs, axis=1, dtype="int32")
    assert got_cs[0].dtype == np.int32
    np.testing.assert_array_equal(got_cs[0], exp_cs)
    np.testing.assert_array_equal(ops.cumsum(b_cs, axis=1), exp_cs)

    got_cs_flat, _ = run_graph([vph], ops.cumsum(vph, axis=None), [vals])
    np.testing.assert_allclose(got_cs_flat[0], np.cumsum(vals, axis=None), rtol=1e-6, atol=1e-6)

    # 3. `slice_update` (non-mutating eager + symbolic start index + multi-axis + negative/clamped/validation).
    cache_orig = np.arange(48, dtype="float32").reshape(2, 4, 2, 3)
    cache_snapshot = cache_orig.copy()
    upd = np.full((2, 1, 2, 3), -99.0, dtype="float32")
    eager_upd = ops.slice_update(cache_orig, [0, 2, 0, 0], upd)
    np.testing.assert_array_equal(cache_orig, cache_snapshot)
    expected_cache = cache_snapshot.copy()
    expected_cache[:, 2:3, :, :] = -99.0
    np.testing.assert_array_equal(eager_upd, expected_cache)

    c_ph = placeholder((None, 4, 2, 3), "float32")
    idx_ph = placeholder((), "int32")
    u_ph = placeholder((None, 1, 2, 3), "float32")
    got_su, m_su = run_graph(
        [c_ph, idx_ph, u_ph],
        ops.slice_update(c_ph, [0, idx_ph, 0, 0], u_ph),
        [cache_orig, np.int32(2), upd],
    )
    onnx.checker.check_model(m_su, full_check=True)
    np.testing.assert_array_equal(got_su[0], expected_cache)

    # Negative and out-of-bounds `start_indices` wrap/clamp like `jax.lax.dynamic_update_slice`.
    vec5 = np.arange(5, dtype="float32")
    u1 = np.array([99.0], dtype="float32")
    vec_ph = placeholder((5,), "float32")
    s1_ph = placeholder((1,), "int32")
    for s_val, exp_vec in (
        (-1, np.array([0.0, 1.0, 2.0, 3.0, 99.0], dtype="float32")),
        (-2, np.array([0.0, 1.0, 2.0, 99.0, 4.0], dtype="float32")),
        (9, np.array([0.0, 1.0, 2.0, 3.0, 99.0], dtype="float32")),
        (-9, np.array([99.0, 1.0, 2.0, 3.0, 4.0], dtype="float32")),
    ):
        np.testing.assert_array_equal(ops.slice_update(vec5, [s_val], u1), exp_vec)
        got_static_s, m_ss = run_graph([vec_ph], ops.slice_update(vec_ph, [s_val], u1), [vec5])
        onnx.checker.check_model(m_ss, full_check=True)
        np.testing.assert_array_equal(got_static_s[0], exp_vec)
        got_dyn_s, m_ds = run_graph(
            [vec_ph, s1_ph],
            ops.slice_update(vec_ph, s1_ph, u1),
            [vec5, np.array([s_val], dtype="int32")],
        )
        onnx.checker.check_model(m_ds, full_check=True)
        np.testing.assert_array_equal(got_dyn_s[0], exp_vec)

    with pytest.raises(ValueError, match="same rank"):
        ops.slice_update(np.zeros((4, 5), "float32"), [1, 2], np.ones((5,), "float32"))
    with pytest.raises(ValueError, match="same rank"):
        ops.slice_update(placeholder((4, 5), "float32"), [1, 2], np.ones((5,), "float32"))
    with pytest.raises(ValueError, match="cannot exceed"):
        ops.slice_update(np.zeros((3,), "float32"), [0], np.ones((5,), "float32"))
    with pytest.raises(ValueError, match="must match rank"):
        ops.slice_update(placeholder((4, 5), "float32"), placeholder((5,), "int32"), np.ones((1, 1), "float32"))

    # 2D interior patch update exercises multi-axis recursion.
    grid = np.zeros((4, 5), dtype="float32")
    patch = np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
    g_ph = placeholder((4, 5), "float32")
    got_patch, m_patch = run_graph(
        [g_ph], ops.slice_update(g_ph, [1, 2], patch), [grid]
    )
    onnx.checker.check_model(m_patch, full_check=True)
    exp_grid = np.zeros((4, 5), dtype="float32")
    exp_grid[1:3, 2:4] = patch
    np.testing.assert_array_equal(got_patch[0], exp_grid)

    # 4. Eager `while_loop` and `cond`.
    final_i, final_acc = ops.while_loop(
        lambda i, acc: i < 4,
        lambda i, acc: (i + 1, acc + i * 2),
        (np.int32(0), np.int32(0)),
    )
    assert (int(final_i), int(final_acc)) == (4, 12)
    assert int(ops.cond(True, lambda: np.int32(7), lambda: np.int32(3))) == 7
    assert int(ops.cond(False, lambda: np.int32(7), lambda: np.int32(3))) == 3


def test_kerashub_bert_classifier_eager_predict_onnx_and_raw_strings():
    keras.utils.set_random_seed(101)
    vocab = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
        "onnx", "runtime", "accelerates", "keras", "models", "cleanly", ".",
    ]
    backbone = keras_hub.models.BertBackbone(
        vocabulary_size=len(vocab),
        num_layers=2,
        num_heads=4,
        hidden_dim=32,
        intermediate_dim=64,
        dropout=0.0,
        max_sequence_length=24,
    )
    classifier = keras_hub.models.BertClassifier(
        backbone=backbone,
        num_classes=3,
        preprocessor=None,
        dropout=0.0,
    )

    x_b2_s8 = {
        "token_ids": np.array(
            [[2, 5, 6, 7, 8, 3, 0, 0], [2, 8, 9, 10, 3, 0, 0, 0]], dtype="int32"
        ),
        "segment_ids": np.zeros((2, 8), dtype="int32"),
        "padding_mask": np.array(
            [[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0]], dtype="int32"
        ),
    }

    # Verify the traced ONNX graph itself passes full ONNX schema & shape validation.
    sym_in = {
        k: placeholder((None, 8), v.dtype) for k, v in x_b2_s8.items()
    }
    sym_out = classifier(sym_in, training=False)
    onnx_model, _ = build_model(list(sym_in.values()), [sym_out])
    onnx.checker.check_model(onnx_model, full_check=True)

    eager_logits = np.asarray(classifier(x_b2_s8, training=False))
    pred_logits = np.asarray(classifier.predict(x_b2_s8, verbose=0))
    assert pred_logits.shape == (2, 3) and pred_logits.dtype == np.float32
    np.testing.assert_allclose(pred_logits, eager_logits, rtol=1e-5, atol=1e-5)

    # Independent NumPy check of pooled [CLS] + classifier head on backbone output.
    bb_out = backbone.predict(x_b2_s8, verbose=0)
    seq_out = np.asarray(bb_out["sequence_output"])
    pool_w, pool_b = backbone.pooled_dense.get_weights()
    cls_w, cls_b = classifier.output_dense.get_weights()
    manual_logits = np.tanh(seq_out[:, 0, :] @ pool_w + pool_b) @ cls_w + cls_b
    np.testing.assert_allclose(pred_logits, manual_logits, rtol=1e-5, atol=1e-5)

    # Padding-mask invariance: changing masked tail token IDs must not change logits,
    # while changing an attended token ID must change logits.
    x_masked_changed = {**x_b2_s8, "token_ids": x_b2_s8["token_ids"].copy()}
    x_masked_changed["token_ids"][0, 6:] = [9, 10]
    x_masked_changed["token_ids"][1, 5:] = [5, 6, 7]
    np.testing.assert_allclose(
        classifier.predict(x_masked_changed, verbose=0),
        pred_logits,
        rtol=1e-5,
        atol=1e-5,
    )
    x_attended_changed = {**x_b2_s8, "token_ids": x_b2_s8["token_ids"].copy()}
    x_attended_changed["token_ids"][0, 1] = 10
    assert not np.allclose(
        classifier.predict(x_attended_changed, verbose=0), pred_logits
    )

    # Session reuse across different batch sizes at seq_len=8, and re-trace at seq_len=11.
    cached_session = classifier._ort_session
    x_b1_s8 = {k: v[:1] for k, v in x_b2_s8.items()}
    np.testing.assert_allclose(
        classifier.predict(x_b1_s8, verbose=0), eager_logits[:1], rtol=1e-5, atol=1e-5
    )
    assert classifier._ort_session is cached_session

    x_b3_s11 = {
        "token_ids": RNG.integers(1, len(vocab), size=(3, 11), dtype="int32"),
        "segment_ids": np.zeros((3, 11), dtype="int32"),
        "padding_mask": np.ones((3, 11), dtype="int32"),
    }
    np.testing.assert_allclose(
        classifier.predict(x_b3_s11, verbose=0),
        np.asarray(classifier(x_b3_s11, training=False)),
        rtol=1e-5,
        atol=1e-5,
    )

    # End-to-end raw string inference with BertTokenizer + BertTextClassifierPreprocessor.
    tokenizer = keras_hub.models.BertTokenizer(vocabulary=vocab, lowercase=True)
    preprocessor = keras_hub.models.BertTextClassifierPreprocessor(
        tokenizer=tokenizer, sequence_length=10
    )
    raw_classifier = keras_hub.models.BertTextClassifier(
        backbone=backbone,
        num_classes=3,
        preprocessor=preprocessor,
        dropout=0.0,
    )
    raw_classifier.output_dense.set_weights([cls_w, cls_b])
    texts = [
        "ONNX runtime accelerates Keras models.",
        "Keras models cleanly.",
        "ONNX accelerates.",
    ]
    raw_pred = np.asarray(raw_classifier.predict(texts, batch_size=2, verbose=0))
    manual_prep = preprocessor(texts)
    expected_raw = np.asarray(classifier(manual_prep, training=False))
    np.testing.assert_allclose(raw_pred, expected_raw, rtol=1e-5, atol=1e-5)


def test_kerashub_gemma_and_gemma2_causal_lm_predict_and_generate():
    keras.utils.set_random_seed(202)
    vocab_size = 64
    backbone = keras_hub.models.GemmaBackbone(
        vocabulary_size=vocab_size,
        num_layers=2,
        num_query_heads=4,
        num_key_value_heads=2,
        hidden_dim=32,
        intermediate_dim=64,
        head_dim=8,
        dropout=0.0,
    )
    gemma_lm = keras_hub.models.GemmaCausalLM(backbone=backbone, preprocessor=None)

    x_in = {
        "token_ids": np.array(
            [[2, 7, 15, 23, 31, 0, 0], [2, 11, 19, 4, 8, 12, 5]], dtype="int32"
        ),
        "padding_mask": np.array(
            [[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1]], dtype="int32"
        ),
    }

    sym_in = {k: placeholder((None, 7), v.dtype) for k, v in x_in.items()}
    onnx_model, _ = build_model(
        list(sym_in.values()), [gemma_lm(sym_in, training=False)]
    )
    onnx.checker.check_model(onnx_model, full_check=True)

    eager_logits = np.asarray(gemma_lm(x_in, training=False))
    pred_logits = np.asarray(gemma_lm.predict(x_in, verbose=0))
    assert pred_logits.shape == (2, 7, vocab_size)
    np.testing.assert_allclose(pred_logits, eager_logits, rtol=1e-4, atol=1e-4)

    # Strict causal mask invariance: changing tokens at t >= 4 cannot alter logits at t < 4.
    x_future_mut = {**x_in, "token_ids": x_in["token_ids"].copy()}
    x_future_mut["token_ids"][:, 4:] = 42
    pred_future_mut = np.asarray(gemma_lm.predict(x_future_mut, verbose=0))
    np.testing.assert_allclose(
        pred_future_mut[:, :4, :], pred_logits[:, :4, :], rtol=1e-5, atol=1e-5
    )
    assert not np.allclose(pred_future_mut[:, 4:, :], pred_logits[:, 4:, :])

    # Autoregressive KV-cached `.generate()` must match step-by-step uncached `.predict()` argmax!
    gemma_lm.compile(sampler="greedy")
    prompt = {
        "token_ids": np.array([[2, 9, 14, 0, 0, 0], [2, 5, 18, 21, 0, 0]], dtype="int32"),
        "padding_mask": np.array([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0]], dtype="int32"),
    }
    generated = gemma_lm.generate(prompt, stop_token_ids=None)
    gen_ids = np.asarray(generated["token_ids"])

    # Reference uncached greedy decoding using compiled `.predict()` at each step.
    ref_ids = prompt["token_ids"].copy()
    ref_mask = prompt["padding_mask"].copy()
    start_pos = int(np.min(np.sum(ref_mask, axis=-1)))
    for pos in range(start_pos, ref_ids.shape[1]):
        step_logits = np.asarray(
            gemma_lm.predict({"token_ids": ref_ids, "padding_mask": ref_mask}, verbose=0)
        )
        next_tok = np.argmax(step_logits[:, pos - 1, :], axis=-1).astype("int32")
        write_here = ref_mask[:, pos] == 0
        ref_ids[:, pos] = np.where(write_here, next_tok, ref_ids[:, pos])
        ref_mask[:, pos] = 1
    np.testing.assert_array_equal(gen_ids, ref_ids)

    # Gemma 2 features: sliding-window attention + attention & final logit soft-caps + post-norms.
    keras.utils.set_random_seed(203)
    gemma2_bb = keras_hub.models.GemmaBackbone(
        vocabulary_size=vocab_size,
        num_layers=2,
        num_query_heads=4,
        num_key_value_heads=2,
        hidden_dim=32,
        intermediate_dim=64,
        head_dim=8,
        use_post_ffw_norm=True,
        use_post_attention_norm=True,
        attention_logit_soft_cap=50.0,
        final_logit_soft_cap=30.0,
        use_sliding_window_attention=True,
        sliding_window_size=3,
        dropout=0.0,
    )
    gemma2_lm = keras_hub.models.GemmaCausalLM(backbone=gemma2_bb, preprocessor=None)
    g2_pred = np.asarray(gemma2_lm.predict(x_in, verbose=0))
    g2_eager = np.asarray(gemma2_lm(x_in, training=False))
    np.testing.assert_allclose(g2_pred, g2_eager, rtol=1e-4, atol=1e-4)
    assert np.all(np.abs(g2_pred) <= 30.0 + 1e-4)


def test_cross_backend_jax_vs_onnxruntime_parity(tmp_path):
    jax_py = _jax_python()
    if jax_py is None:
        pytest.skip("JAX reference interpreter not configured in this environment.")

    repo_root = str(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    kh_root = os.path.dirname(os.path.dirname(keras_hub.__file__))
    if os.path.basename(kh_root) == "api":
        kh_root = os.path.dirname(os.path.dirname(kh_root))

    worker = tmp_path / "jax_ref_worker.py"
    worker.write_text(
        """
import json, os, sys
os.environ["KERAS_BACKEND"] = "jax"
sys.path.insert(0, sys.argv[1])
import numpy as np, keras, keras_hub

wdir = sys.argv[2]
keras.utils.set_random_seed(303)
bert_bb = keras_hub.models.BertBackbone(
    vocabulary_size=64, num_layers=2, num_heads=4,
    hidden_dim=32, intermediate_dim=64, dropout=0.0, max_sequence_length=24,
)
bert_clf = keras_hub.models.BertTextClassifier(
    backbone=bert_bb, num_classes=4, preprocessor=None, dropout=0.0
)
bert_clf.save_weights(os.path.join(wdir, "bert.weights.h5"))

gemma_bb = keras_hub.models.GemmaBackbone(
    vocabulary_size=64, num_layers=2, num_query_heads=4, num_key_value_heads=2,
    hidden_dim=32, intermediate_dim=64, head_dim=8, dropout=0.0,
)
gemma_lm = keras_hub.models.GemmaCausalLM(backbone=gemma_bb, preprocessor=None)
gemma_lm.compile(sampler="greedy")
gemma_lm.save_weights(os.path.join(wdir, "gemma.weights.h5"))

b_in = {
    "token_ids": np.array([[2, 5, 11, 19, 3, 0, 0], [2, 8, 14, 22, 31, 3, 0]], dtype="int32"),
    "segment_ids": np.array([[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 0]], dtype="int32"),
    "padding_mask": np.array([[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 0]], dtype="int32"),
}
g_in = {
    "token_ids": np.array([[2, 7, 13, 0, 0, 0], [2, 4, 9, 15, 0, 0]], dtype="int32"),
    "padding_mask": np.array([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0]], dtype="int32"),
}
out = {
    "bert_logits": np.asarray(bert_clf.predict(b_in, verbose=0)).tolist(),
    "gemma_logits": np.asarray(gemma_lm.predict(g_in, verbose=0)).tolist(),
    "gemma_gen": np.asarray(gemma_lm.generate(g_in, stop_token_ids=[1])["token_ids"]).tolist(),
}
with open(os.path.join(wdir, "jax_out.json"), "w") as f:
    json.dump(out, f)
"""
    )
    subprocess.run([jax_py, str(worker), kh_root, str(tmp_path)], check=True)
    jax_out = json.loads((tmp_path / "jax_out.json").read_text())

    bert_bb = keras_hub.models.BertBackbone(
        vocabulary_size=64, num_layers=2, num_heads=4,
        hidden_dim=32, intermediate_dim=64, dropout=0.0, max_sequence_length=24,
    )
    bert_clf = keras_hub.models.BertTextClassifier(
        backbone=bert_bb, num_classes=4, preprocessor=None, dropout=0.0
    )
    bert_clf.load_weights(str(tmp_path / "bert.weights.h5"))

    gemma_bb = keras_hub.models.GemmaBackbone(
        vocabulary_size=64, num_layers=2, num_query_heads=4, num_key_value_heads=2,
        hidden_dim=32, intermediate_dim=64, head_dim=8, dropout=0.0,
    )
    gemma_lm = keras_hub.models.GemmaCausalLM(backbone=gemma_bb, preprocessor=None)
    gemma_lm.compile(sampler="greedy")
    gemma_lm.load_weights(str(tmp_path / "gemma.weights.h5"))

    b_in = {
        "token_ids": np.array([[2, 5, 11, 19, 3, 0, 0], [2, 8, 14, 22, 31, 3, 0]], dtype="int32"),
        "segment_ids": np.array([[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 0]], dtype="int32"),
        "padding_mask": np.array([[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 0]], dtype="int32"),
    }
    g_in = {
        "token_ids": np.array([[2, 7, 13, 0, 0, 0], [2, 4, 9, 15, 0, 0]], dtype="int32"),
        "padding_mask": np.array([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0]], dtype="int32"),
    }
    assert repo_root  # keep path reference explicit
    ort_bert = np.asarray(bert_clf.predict(b_in, verbose=0))
    ort_gemma = np.asarray(gemma_lm.predict(g_in, verbose=0))
    ort_gen = np.asarray(gemma_lm.generate(g_in, stop_token_ids=[1])["token_ids"])

    np.testing.assert_allclose(ort_bert, np.asarray(jax_out["bert_logits"], "float32"), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(ort_gemma, np.asarray(jax_out["gemma_logits"], "float32"), rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(ort_gen, np.asarray(jax_out["gemma_gen"], "int32"))


@pytest.mark.large
@pytest.mark.skipif(
    os.environ.get("RUN_LARGE_TESTS") != "1",
    reason="Set RUN_LARGE_TESTS=1 to run pretrained checkpoint tests.",
)
def test_pretrained_checkpoints_bert_and_gemma_parity(tmp_path):
    jax_py = _jax_python()
    if jax_py is None:
        pytest.skip("JAX reference interpreter required for pretrained parity test.")

    bench_script = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "benchmarks", "verify_kerashub_parity.py")
    )
    json_out = tmp_path / "parity_summary.json"
    subprocess.run(
        [
            sys.executable,
            bench_script,
            "--jax-python",
            jax_py,
            "--ort-python",
            sys.executable,
            "--skip-bert-base",
            "--json-out",
            str(json_out),
        ],
        check=True,
    )
    summary = json.loads(json_out.read_text())["comparisons"]
    for key in ("bert_tiny_en_uncased_sst2", "gemma_causal_lm", "gemma2_causal_lm"):
        assert summary[key]["max_abs_diff"] < 1e-4
        assert summary[key]["top1_match"] is True
    assert summary["gemma_causal_lm"]["generated_ids_exact_match"] is True
    assert summary["gemma2_causal_lm"]["generated_ids_exact_match"] is True
