"""End-to-end KerasHub BERT and Gemma validation and JAX parity."""

import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import onnx
import pytest

import keras
from keras_onnxruntime.src.compiler.builder import build_model
from keras_onnxruntime.src.compiler.tracing import placeholder

keras_hub = pytest.importorskip("keras_hub")

RNG = np.random.default_rng(202611)


def _jax_python():
    explicit = os.environ.get("KERAS_ORT_JAX_PYTHON")
    if explicit:
        return explicit
    if importlib.util.find_spec("jax") is not None:
        return sys.executable
    return None


def test_kerashub_bert_classifier_eager_predict_onnx_and_raw_strings():
    keras.utils.set_random_seed(101)
    vocab = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "onnx",
        "runtime",
        "accelerates",
        "keras",
        "models",
        "cleanly",
        ".",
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

    # Verify the traced ONNX graph itself passes full ONNX schema & shape
    # validation.
    sym_in = {k: placeholder((None, 8), v.dtype) for k, v in x_b2_s8.items()}
    sym_out = classifier(sym_in, training=False)
    onnx_model, _ = build_model(list(sym_in.values()), [sym_out])
    onnx.checker.check_model(onnx_model, full_check=True)

    eager_logits = np.asarray(classifier(x_b2_s8, training=False))
    pred_logits = np.asarray(classifier.predict(x_b2_s8, verbose=0))
    assert pred_logits.shape == (2, 3) and pred_logits.dtype == np.float32
    np.testing.assert_allclose(pred_logits, eager_logits, rtol=1e-5, atol=1e-5)

    # Independent NumPy check of pooled [CLS] + classifier head on backbone
    # output.
    bb_out = backbone.predict(x_b2_s8, verbose=0)
    seq_out = np.asarray(bb_out["sequence_output"])
    pool_w, pool_b = backbone.pooled_dense.get_weights()
    cls_w, cls_b = classifier.output_dense.get_weights()
    manual_logits = np.tanh(seq_out[:, 0, :] @ pool_w + pool_b) @ cls_w + cls_b
    np.testing.assert_allclose(pred_logits, manual_logits, rtol=1e-5, atol=1e-5)

    # Padding-mask invariance: changing masked tail token IDs must not change
    # logits, while changing an attended token ID must change logits.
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

    # Session reuse across different batch sizes at seq_len=8, and re-trace at
    # seq_len=11.
    cached_session = classifier._ort_session
    x_b1_s8 = {k: v[:1] for k, v in x_b2_s8.items()}
    np.testing.assert_allclose(
        classifier.predict(x_b1_s8, verbose=0),
        eager_logits[:1],
        rtol=1e-5,
        atol=1e-5,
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

    # End-to-end raw string inference with BertTokenizer +
    # BertTextClassifierPreprocessor.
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
    raw_pred = np.asarray(
        raw_classifier.predict(texts, batch_size=2, verbose=0)
    )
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
    gemma_lm = keras_hub.models.GemmaCausalLM(
        backbone=backbone, preprocessor=None
    )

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

    # Strict causal mask invariance: changing tokens at t >= 4 cannot alter
    # logits at t < 4.
    x_future_mut = {**x_in, "token_ids": x_in["token_ids"].copy()}
    x_future_mut["token_ids"][:, 4:] = 42
    pred_future_mut = np.asarray(gemma_lm.predict(x_future_mut, verbose=0))
    np.testing.assert_allclose(
        pred_future_mut[:, :4, :], pred_logits[:, :4, :], rtol=1e-5, atol=1e-5
    )
    assert not np.allclose(pred_future_mut[:, 4:, :], pred_logits[:, 4:, :])

    # Autoregressive KV-cached `.generate()` must match step-by-step uncached
    # `.predict()` argmax!
    gemma_lm.compile(sampler="greedy")
    prompt = {
        "token_ids": np.array(
            [[2, 9, 14, 0, 0, 0], [2, 5, 18, 21, 0, 0]], dtype="int32"
        ),
        "padding_mask": np.array(
            [[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0]], dtype="int32"
        ),
    }
    generated = gemma_lm.generate(prompt, stop_token_ids=None)
    gen_ids = np.asarray(generated["token_ids"])

    # Reference uncached greedy decoding using compiled `.predict()` at each
    # step.
    ref_ids = prompt["token_ids"].copy()
    ref_mask = prompt["padding_mask"].copy()
    start_pos = int(np.min(np.sum(ref_mask, axis=-1)))
    for pos in range(start_pos, ref_ids.shape[1]):
        step_logits = np.asarray(
            gemma_lm.predict(
                {"token_ids": ref_ids, "padding_mask": ref_mask}, verbose=0
            )
        )
        next_tok = np.argmax(step_logits[:, pos - 1, :], axis=-1).astype(
            "int32"
        )
        write_here = ref_mask[:, pos] == 0
        ref_ids[:, pos] = np.where(write_here, next_tok, ref_ids[:, pos])
        ref_mask[:, pos] = 1
    np.testing.assert_array_equal(gen_ids, ref_ids)

    # Gemma 2 features: sliding-window attention + attention & final logit
    # soft-caps + post-norms.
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
    gemma2_lm = keras_hub.models.GemmaCausalLM(
        backbone=gemma2_bb, preprocessor=None
    )
    g2_pred = np.asarray(gemma2_lm.predict(x_in, verbose=0))
    g2_eager = np.asarray(gemma2_lm(x_in, training=False))
    np.testing.assert_allclose(g2_pred, g2_eager, rtol=1e-4, atol=1e-4)
    assert np.all(np.abs(g2_pred) <= 30.0 + 1e-4)


def test_cross_backend_jax_vs_onnxruntime_parity(tmp_path):
    jax_py = _jax_python()
    if jax_py is None:
        pytest.skip(
            "JAX reference interpreter not configured in this environment."
        )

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
    "token_ids": np.array(
        [[2, 5, 11, 19, 3, 0, 0], [2, 8, 14, 22, 31, 3, 0]], dtype="int32"
    ),
    "segment_ids": np.array(
        [[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 0]], dtype="int32"
    ),
    "padding_mask": np.array(
        [[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 0]], dtype="int32"
    ),
}
g_in = {
    "token_ids": np.array(
        [[2, 7, 13, 0, 0, 0], [2, 4, 9, 15, 0, 0]], dtype="int32"
    ),
    "padding_mask": np.array(
        [[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0]], dtype="int32"
    ),
}
out = {
    "bert_logits": np.asarray(bert_clf.predict(b_in, verbose=0)).tolist(),
    "gemma_logits": np.asarray(gemma_lm.predict(g_in, verbose=0)).tolist(),
    "gemma_gen": np.asarray(
        gemma_lm.generate(g_in, stop_token_ids=[1])["token_ids"]
    ).tolist(),
}
with open(os.path.join(wdir, "jax_out.json"), "w") as f:
    json.dump(out, f)
"""
    )
    subprocess.run([jax_py, str(worker), kh_root, str(tmp_path)], check=True)
    jax_out = json.loads((tmp_path / "jax_out.json").read_text())

    bert_bb = keras_hub.models.BertBackbone(
        vocabulary_size=64,
        num_layers=2,
        num_heads=4,
        hidden_dim=32,
        intermediate_dim=64,
        dropout=0.0,
        max_sequence_length=24,
    )
    bert_clf = keras_hub.models.BertTextClassifier(
        backbone=bert_bb, num_classes=4, preprocessor=None, dropout=0.0
    )
    bert_clf.load_weights(str(tmp_path / "bert.weights.h5"))

    gemma_bb = keras_hub.models.GemmaBackbone(
        vocabulary_size=64,
        num_layers=2,
        num_query_heads=4,
        num_key_value_heads=2,
        hidden_dim=32,
        intermediate_dim=64,
        head_dim=8,
        dropout=0.0,
    )
    gemma_lm = keras_hub.models.GemmaCausalLM(
        backbone=gemma_bb, preprocessor=None
    )
    gemma_lm.compile(sampler="greedy")
    gemma_lm.load_weights(str(tmp_path / "gemma.weights.h5"))

    b_in = {
        "token_ids": np.array(
            [[2, 5, 11, 19, 3, 0, 0], [2, 8, 14, 22, 31, 3, 0]], dtype="int32"
        ),
        "segment_ids": np.array(
            [[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 0]], dtype="int32"
        ),
        "padding_mask": np.array(
            [[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 0]], dtype="int32"
        ),
    }
    g_in = {
        "token_ids": np.array(
            [[2, 7, 13, 0, 0, 0], [2, 4, 9, 15, 0, 0]], dtype="int32"
        ),
        "padding_mask": np.array(
            [[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0]], dtype="int32"
        ),
    }
    ort_bert = np.asarray(bert_clf.predict(b_in, verbose=0))
    ort_gemma = np.asarray(gemma_lm.predict(g_in, verbose=0))
    ort_gen = np.asarray(
        gemma_lm.generate(g_in, stop_token_ids=[1])["token_ids"]
    )

    np.testing.assert_allclose(
        ort_bert,
        np.asarray(jax_out["bert_logits"], "float32"),
        rtol=1e-4,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        ort_gemma,
        np.asarray(jax_out["gemma_logits"], "float32"),
        rtol=1e-4,
        atol=1e-4,
    )
    np.testing.assert_array_equal(
        ort_gen, np.asarray(jax_out["gemma_gen"], "int32")
    )


def test_kerashub_pluggable_backend_generate_hook_autodiscovery():
    from keras_hub.src.utils.keras_utils import (
        make_pluggable_backend_generate_function,
    )

    import keras_onnxruntime
    from keras.src.utils.module_utils import get_pluggable_backend_module
    from keras_onnxruntime.src import keras_hub as ort_kh_hook

    mod = get_pluggable_backend_module("src.keras_hub", allow_missing=True)
    assert mod is ort_kh_hook
    assert hasattr(mod, "make_generate_function")
    assert make_pluggable_backend_generate_function is not None

    keras.utils.set_random_seed(505)
    bb = keras_hub.models.GemmaBackbone(
        vocabulary_size=32,
        num_layers=1,
        num_query_heads=2,
        num_key_value_heads=1,
        hidden_dim=16,
        intermediate_dim=32,
        head_dim=8,
        dropout=0.0,
    )
    lm = keras_hub.models.GemmaCausalLM(backbone=bb, preprocessor=None)
    lm.compile(sampler="greedy")
    compiled_fn = lm.make_generate_function()
    assert compiled_fn is not lm.generate_step
    prompt = {
        "token_ids": np.array([[2, 5, 9, 0, 0]], dtype="int32"),
        "padding_mask": np.array([[1, 1, 1, 0, 0]], dtype="int32"),
    }
    out = lm.generate(prompt, stop_token_ids=None)
    assert out["token_ids"].shape == (1, 5)
    assert keras_onnxruntime.make_generate_function is not None


def test_kerashub_vit_score_perplexity_and_sd3_fp16_generate_parity():
    keras.utils.set_random_seed(606)

    # 1. ViTImageClassifier exercises constant [CLS] token tiled by dynamic
    # batch size.
    vit_bb = keras_hub.models.ViTBackbone(
        image_shape=(16, 16, 3),
        patch_size=4,
        num_layers=2,
        num_heads=2,
        hidden_dim=16,
        mlp_dim=32,
        dropout_rate=0.0,
    )
    vit_clf = keras_hub.models.ViTImageClassifier(
        backbone=vit_bb, num_classes=4, preprocessor=None
    )
    imgs = RNG.standard_normal((2, 16, 16, 3), dtype="float32")
    vit_pred = np.asarray(vit_clf.predict(imgs, verbose=0))
    vit_eager = np.asarray(vit_clf(imgs, training=False))
    np.testing.assert_allclose(vit_pred, vit_eager, rtol=1e-4, atol=1e-4)

    # 2. CausalLM.score() and Perplexity metric exercise
    # sparse_categorical_crossentropy.
    gemma_bb = keras_hub.models.GemmaBackbone(
        vocabulary_size=32,
        num_layers=1,
        num_query_heads=2,
        num_key_value_heads=1,
        hidden_dim=16,
        intermediate_dim=32,
        head_dim=8,
        dropout=0.0,
    )
    gemma_lm = keras_hub.models.GemmaCausalLM(
        backbone=gemma_bb, preprocessor=None
    )
    toks = np.array([[2, 5, 9, 11], [2, 7, 4, 8]], dtype="int32")
    mask = np.ones((2, 4), dtype="int32")
    scores = np.asarray(
        gemma_lm.score(
            token_ids=toks,
            padding_mask=mask,
            scoring_mode="loss",
            target_ids=np.roll(toks, -1, axis=-1),
        )
    )
    assert scores.shape == (2, 4) and np.all(np.isfinite(scores))

    perp = keras_hub.metrics.Perplexity(from_logits=True)
    logits = gemma_lm.predict(
        {"token_ids": toks, "padding_mask": mask}, verbose=0
    )
    perp.update_state(toks, logits)
    assert np.isfinite(float(perp.result()))

    # 3. Issue #20: StableDiffusion3TextToImage float16 compiled vs eager
    # generate() parity.
    from keras_hub.models import StableDiffusion3Backbone
    from keras_hub.models import StableDiffusion3TextToImage
    from keras_hub.src.models.clip.clip_text_encoder import CLIPTextEncoder
    from keras_hub.src.models.vae.vae_backbone import VAEBackbone

    sd3_bb = StableDiffusion3Backbone(
        mmdit_patch_size=2,
        mmdit_hidden_dim=32,
        mmdit_num_layers=2,
        mmdit_num_heads=2,
        mmdit_position_size=192,
        mmdit_qk_norm=None,
        mmdit_dual_attention_indices=None,
        vae=VAEBackbone(
            [32, 32, 32, 32],
            [1, 1, 1, 1],
            [32, 32, 32, 32],
            [1, 1, 1, 1],
            sampler_method="mode",
            name="vae",
        ),
        clip_l=CLIPTextEncoder(
            20,
            64,
            64,
            2,
            2,
            128,
            "quick_gelu",
            -2,
            dtype="float16",
            name="clip_l",
        ),
        clip_g=CLIPTextEncoder(
            20, 128, 128, 2, 2, 256, "gelu", -2, dtype="float16", name="clip_g"
        ),
        image_shape=(64, 64, 3),
    )
    sd3 = StableDiffusion3TextToImage(backbone=sd3_bb, preprocessor=None)
    sd3.backbone.configure_scheduler(3)
    pos_toks = {
        "clip_l": np.array([[1, 5, 8, 2, 0]], dtype="int32"),
        "clip_g": np.array([[1, 5, 8, 2, 0]], dtype="int32"),
    }
    neg_toks = {
        "clip_l": np.array([[1, 2, 0, 0, 0]], dtype="int32"),
        "clip_g": np.array([[1, 2, 0, 0, 0]], dtype="int32"),
    }
    gen_inputs = (
        keras.random.normal((1, 8, 8, 16), seed=42),
        (pos_toks, neg_toks),
        np.array(3, dtype="int32"),
        np.array(5.0, dtype="float32"),
    )
    compiled_step = sd3.make_generate_function()
    compiled_img = np.asarray(compiled_step(*gen_inputs))
    sd3.run_eagerly = True
    eager_img = np.asarray(sd3.generate_step(*gen_inputs))
    np.testing.assert_allclose(compiled_img, eager_img, rtol=1e-2, atol=1e-2)
