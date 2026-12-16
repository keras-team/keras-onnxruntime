"""Execution provider discovery.

Also covers KERAS_ORT_PROVIDERS, keras.device, cache invalidation, and GPU
execution.
"""

import threading

import ml_dtypes
import numpy as np
import onnxruntime as ort
import pytest

import keras
import keras_onnxruntime
from keras import ops
from keras_onnxruntime.src.compiler import build_session
from keras_onnxruntime.src.compiler import placeholder
from keras_onnxruntime.src.compiler import provider_cache_key
from keras_onnxruntime.src.compiler import resolve_providers
from keras_onnxruntime.src.compiler import run_session


def test_provider_auto_discovery_priority_and_coreml_opt_in(monkeypatch):
    monkeypatch.delenv("KERAS_ORT_PROVIDERS", raising=False)

    # TensorRT is skipped by default unless explicitly requested via
    # KERAS_ORT_PROVIDERS.
    assert resolve_providers(
        available_providers=[
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
    ) == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    assert resolve_providers(
        available_providers=["DmlExecutionProvider", "CPUExecutionProvider"]
    ) == ["DmlExecutionProvider", "CPUExecutionProvider"]

    # CoreML is bundled in macOS CPU wheels and downcasts FP32 Conv to FP16, so
    # default stays CPU.
    assert resolve_providers(
        available_providers=[
            "CoreMLExecutionProvider",
            "AzureExecutionProvider",
            "CPUExecutionProvider",
        ]
    ) == ["CPUExecutionProvider"]

    assert resolve_providers(available_providers=["CPUExecutionProvider"]) == [
        "CPUExecutionProvider"
    ]


def test_keras_ort_providers_env_override_and_validation(monkeypatch):
    avail = [
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]

    monkeypatch.setenv("KERAS_ORT_PROVIDERS", "CUDAExecutionProvider")
    assert resolve_providers(available_providers=avail) == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]

    monkeypatch.setenv(
        "KERAS_ORT_PROVIDERS",
        " TensorrtExecutionProvider , CUDAExecutionProvider , "
        "TensorrtExecutionProvider ",
    )
    assert resolve_providers(available_providers=avail) == [
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]

    monkeypatch.setenv("KERAS_ORT_PROVIDERS", "CoreMLExecutionProvider")
    assert resolve_providers(available_providers=avail) == [
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]

    # Blank whitespace treats env var as unset; comma-only or unknown provider
    # raises ValueError.
    monkeypatch.setenv("KERAS_ORT_PROVIDERS", "   ")
    assert resolve_providers(available_providers=["CPUExecutionProvider"]) == [
        "CPUExecutionProvider"
    ]

    monkeypatch.setenv("KERAS_ORT_PROVIDERS", ",,,")
    with pytest.raises(ValueError, match="KERAS_ORT_PROVIDERS"):
        resolve_providers(available_providers=avail)

    monkeypatch.setenv("KERAS_ORT_PROVIDERS", "NonExistentExecutionProvider")
    with pytest.raises(ValueError, match="NonExistentExecutionProvider"):
        resolve_providers(available_providers=avail)


def test_device_scope_parsing_nesting_exception_and_thread_isolation(
    monkeypatch,
):
    monkeypatch.setenv("KERAS_ORT_PROVIDERS", "CUDAExecutionProvider")
    cuda_avail = [
        "CUDAExecutionProvider",
        "CoreMLExecutionProvider",
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]

    # `keras.device` takes precedence over `KERAS_ORT_PROVIDERS` and unwinds on
    # exit/exception.
    with keras.device("CPU:0") as dev_cpu:
        assert dev_cpu == "cpu:0"
        assert resolve_providers(available_providers=cuda_avail) == [
            "CPUExecutionProvider"
        ]
        with keras.device("/device:GPU:2") as dev_gpu2:
            assert dev_gpu2 == "gpu:2"
            resolved_g2 = resolve_providers(available_providers=cuda_avail)
            assert resolved_g2 == [
                ("CUDAExecutionProvider", {"device_id": "2"}),
                "CPUExecutionProvider",
            ]
            assert provider_cache_key(resolved_g2) != provider_cache_key(
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
            )
        # Back to outer `CPU:0` scope!
        assert resolve_providers(available_providers=cuda_avail) == [
            "CPUExecutionProvider"
        ]

    # Exception inside `keras.device` must unwind stack cleanly.
    with pytest.raises(RuntimeError, match="boom"):
        with keras.device("cpu"):
            raise RuntimeError("boom")
    assert resolve_providers(available_providers=cuda_avail) == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]

    # Generic `gpu:0` falls back across CUDA -> DML -> CoreML -> CPU (soft
    # placement).
    monkeypatch.delenv("KERAS_ORT_PROVIDERS", raising=False)
    assert resolve_providers(
        available_providers=["DmlExecutionProvider", "CPUExecutionProvider"]
    ) == ["DmlExecutionProvider", "CPUExecutionProvider"]
    with keras.device("gpu:1"):
        assert resolve_providers(
            available_providers=["DmlExecutionProvider", "CPUExecutionProvider"]
        ) == [
            ("DmlExecutionProvider", {"device_id": "1"}),
            "CPUExecutionProvider",
        ]
        assert resolve_providers(
            available_providers=["CPUExecutionProvider"]
        ) == ["CPUExecutionProvider"]
    with keras.device("gpu:0"):
        assert resolve_providers(
            available_providers=[
                "CoreMLExecutionProvider",
                "CPUExecutionProvider",
            ]
        ) == ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    # Single-slash TF device names and CoreML `gpu:1` fallback to CPU.
    with keras.device("/CPU:0") as dev_slash_cpu:
        assert dev_slash_cpu == "cpu:0"
        assert resolve_providers(available_providers=cuda_avail) == [
            "CPUExecutionProvider"
        ]
    with keras.device("/GPU:1") as dev_slash_gpu:
        assert dev_slash_gpu == "gpu:1"
        assert resolve_providers(
            available_providers=[
                "CoreMLExecutionProvider",
                "CPUExecutionProvider",
            ]
        ) == ["CPUExecutionProvider"]

    # Explicit `cuda`, `coreml`, `dml`/`directml` select that EP or raise
    # ValueError if unavailable.
    with keras.device("directml:2"):
        assert resolve_providers(
            available_providers=["DmlExecutionProvider", "CPUExecutionProvider"]
        ) == [
            ("DmlExecutionProvider", {"device_id": "2"}),
            "CPUExecutionProvider",
        ]
        with pytest.raises(ValueError, match="DmlExecutionProvider"):
            resolve_providers(available_providers=["CPUExecutionProvider"])
    with keras.device("cuda:0"):
        with pytest.raises(ValueError, match="CUDAExecutionProvider"):
            resolve_providers(available_providers=["CPUExecutionProvider"])
    with keras.device("coreml"):
        with pytest.raises(ValueError, match="CoreMLExecutionProvider"):
            resolve_providers(available_providers=["CPUExecutionProvider"])

    # Invalid `device_name` values fail eagerly on `keras.device(bad)` (even
    # before `__enter__()`).
    for bad in (
        123,
        "",
        "   ",
        "/",
        "/device:",
        "tpu:0",
        "gpu:abc",
        "gpu:-1",
        "gpu:²",
        "gpu:٢",
        "gpu:0:1",
        "coreml:1",
    ):
        with pytest.raises(ValueError, match="Received: device_name="):
            keras.device(bad)

    # Top-level `keras_onnxruntime.get_execution_providers()` works on CPU
    # runners too.
    monkeypatch.setenv("KERAS_ORT_PROVIDERS", "CPUExecutionProvider")
    assert keras_onnxruntime.get_execution_providers() == [
        "CPUExecutionProvider"
    ]
    monkeypatch.delenv("KERAS_ORT_PROVIDERS", raising=False)
    with keras.device("cpu"):
        assert keras_onnxruntime.get_execution_providers() == [
            "CPUExecutionProvider"
        ]

    # Thread isolation: entering `keras.device("cpu")` on main thread does not
    # affect worker thread.
    worker_seen = []
    with keras.device("cpu"):
        t = threading.Thread(
            target=lambda: worker_seen.append(
                resolve_providers(available_providers=cuda_avail)
            )
        )
        t.start()
        t.join()
    assert worker_seen == [["CUDAExecutionProvider", "CPUExecutionProvider"]]


def test_explicit_providers_tf32_toggle_preload_lock_and_coreml_zero_batch(
    monkeypatch,
):
    from keras_onnxruntime.src.compiler import build_model
    from keras_onnxruntime.src.compiler import effective_ort_providers
    from keras_onnxruntime.src.compiler import providers as providers_mod

    avail = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    for non_seq in (
        "CPUExecutionProvider",
        b"CPUExecutionProvider",
        123,
        {"CUDAExecutionProvider": {"device_id": "1"}},
    ):
        with pytest.raises(ValueError, match="sequence"):
            resolve_providers(providers=non_seq, available_providers=avail)
    with pytest.raises(ValueError, match="non-empty"):
        resolve_providers(providers=[], available_providers=avail)
    with pytest.raises(ValueError, match="Invalid provider entry"):
        resolve_providers(
            providers=[("CPUExecutionProvider",)], available_providers=avail
        )
    with pytest.raises(ValueError, match="not available"):
        resolve_providers(
            providers=["TensorrtExecutionProvider"], available_providers=avail
        )

    # Valid `(name, options_dict)` 2-tuple normalizes option values to strings
    # and appends CPU fallback.
    norm_tuple = resolve_providers(
        providers=[("CUDAExecutionProvider", {"device_id": 1})],
        available_providers=avail,
    )
    assert norm_tuple == [
        ("CUDAExecutionProvider", {"device_id": "1"}),
        "CPUExecutionProvider",
    ]

    # IEEE FP32 default (`use_tf32='0'`) vs `KERAS_ORT_ALLOW_TF32=1` opt-in &
    # cache key separation.
    monkeypatch.delenv("KERAS_ORT_ALLOW_TF32", raising=False)
    assert effective_ort_providers(
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
    ) == [
        ("CUDAExecutionProvider", {"use_tf32": "0"}),
        "CPUExecutionProvider",
    ]
    key_fp32 = provider_cache_key(
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    monkeypatch.setenv("KERAS_ORT_ALLOW_TF32", "1")
    assert effective_ort_providers(
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
    ) == [
        ("CUDAExecutionProvider", {"use_tf32": "1"}),
        "CPUExecutionProvider",
    ]
    assert (
        provider_cache_key(["CUDAExecutionProvider", "CPUExecutionProvider"])
        != key_fp32
    )
    # Explicit `use_tf32` in tuple options is preserved.
    assert effective_ort_providers(
        [("CUDAExecutionProvider", {"use_tf32": "0"})]
    ) == [("CUDAExecutionProvider", {"use_tf32": "0"})]
    monkeypatch.delenv("KERAS_ORT_ALLOW_TF32", raising=False)

    # Double-checked locking in `_maybe_preload_cuda_dlls`: second thread must
    # wait until preload finishes.
    entered = threading.Event()
    release = threading.Event()
    preload_done = [False]

    def slow_preload():
        entered.set()
        release.wait(timeout=5.0)
        preload_done[0] = True

    monkeypatch.setattr(providers_mod, "_CUDA_DLLS_PRELOADED", False)
    monkeypatch.setattr(ort, "preload_dlls", slow_preload, raising=False)
    t1 = threading.Thread(
        target=lambda: providers_mod._maybe_preload_cuda_dlls(
            ["CUDAExecutionProvider"]
        )
    )
    t1.start()
    assert entered.wait(timeout=5.0)

    t2_saw_done = []
    t2 = threading.Thread(
        target=lambda: (
            providers_mod._maybe_preload_cuda_dlls(["CUDAExecutionProvider"]),
            t2_saw_done.append(preload_done[0]),
        )
    )
    t2.start()
    release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert t2_saw_done == [True]

    # Verify CoreML zero-batch fallback on both `build_session` AND raw
    # `ort.InferenceSession`.
    x_ph = placeholder((None, 4), "float32")
    w = np.linspace(0.1, 1.0, 512, dtype="float32").reshape(4, 128)
    sess, names = build_session(
        [x_ph], [ops.matmul(x_ph, w)], providers=["CPUExecutionProvider"]
    )
    sess._active_providers = ("CoreMLExecutionProvider", "CPUExecutionProvider")
    empty_x = np.zeros((0, 4), dtype="float32")
    out_zero = run_session(sess, names, [empty_x])[0]
    assert out_zero.shape == (0, 128)
    assert getattr(sess, "_cpu_zero_session", None) is not None

    proto, raw_names = build_model([x_ph], [ops.matmul(x_ph, w)])
    raw_sess = ort.InferenceSession(
        proto.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    monkeypatch.setattr(
        raw_sess,
        "get_providers",
        lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    )
    raw_zero = run_session(raw_sess, raw_names, [empty_x])[0]
    assert raw_zero.shape == (0, 128)


def test_trainer_and_compile_generate_cache_thread_and_exception_safety(
    monkeypatch,
):
    active_state = threading.local()

    def fake_resolve(providers=None):
        if providers is not None:
            return list(providers)
        tag = getattr(active_state, "tag", "ep_a")
        return [("CPUExecutionProvider", {"arena_extend_strategy": tag})]

    monkeypatch.setattr(
        "keras_onnxruntime.src.compiler.providers.resolve_providers",
        fake_resolve,
    )
    monkeypatch.setattr(
        "keras_onnxruntime.src.trainer.resolve_providers", fake_resolve
    )
    monkeypatch.setattr(
        "keras_onnxruntime.src.compile_generate.resolve_providers", fake_resolve
    )
    monkeypatch.setattr(
        "keras_onnxruntime.src.compiler.builder.resolve_providers",
        lambda p=None: ["CPUExecutionProvider"],
    )

    model = keras.Sequential([keras.Input((4,)), keras.layers.Dense(3)])
    x = np.ones((2, 4), dtype="float32")
    active_state.tag = "ep_a"
    y1 = model.predict(x, verbose=0)
    sess1 = model._ort_session

    _ = model.predict(x, verbose=0)
    assert model._ort_session is sess1

    # Changing provider tag builds a distinct session, and switching back
    # reuses `sess1`!
    active_state.tag = "ep_b"
    y2 = model.predict(x, verbose=0)
    sess2 = model._ort_session
    assert sess2 is not sess1
    np.testing.assert_allclose(y1, y2, rtol=1e-6, atol=1e-6)

    active_state.tag = "ep_a"
    _ = model.predict(x, verbose=0)
    assert model._ort_session is sess1

    # Nested dict/list/tuple/deque/bool-vs-int keys & custom PyTree nodes hash
    # and isolate cleanly.
    import collections

    from keras.src.tree import register_tree_node_class

    @register_tree_node_class
    class TaggedBatch:
        def __init__(self, arr, mode, meta=None):
            self.arr = arr
            self.mode = mode
            self.meta = meta

        def __len__(self):
            return 1

        def tree_flatten(self):
            return [self.arr], (self.mode, self.meta)

        @classmethod
        def tree_unflatten(cls, aux, children):
            return cls(children[0], aux[0], aux[1])

    class ContainerBranchModel(keras.Model):
        def call(self, inputs):
            if isinstance(inputs, TaggedBatch):
                return (
                    inputs.arr + 1.0
                    if inputs.mode == "add"
                    else inputs.arr * 3.0
                )
            if isinstance(inputs, collections.deque):
                item = inputs[0]
                return item["a"] + 2.0 if "a" in item else item["b"] - 2.0
            if isinstance(inputs, dict):
                if any(isinstance(k, bool) for k in inputs):
                    return inputs[True] * 5.0
                if 1 in inputs:
                    return inputs[1] + 5.0
                return inputs["nested"][0] + inputs["nested"][1][0]
            return (
                inputs[0] + 10.0
                if isinstance(inputs, list)
                else inputs[0] - 10.0
            )

    cm = ContainerBranchModel()
    active_state.tag = "ep_a"
    nested_in = {"nested": [x, (x * 2.0,)]}
    ny_a = cm.predict(nested_in, verbose=0)
    nsess_a = cm._ort_session
    active_state.tag = "ep_b"
    ny_b = cm.predict(nested_in, verbose=0)
    assert cm._ort_session is not nsess_a
    np.testing.assert_allclose(ny_a, x * 3.0, rtol=1e-6)
    np.testing.assert_allclose(ny_b, x * 3.0, rtol=1e-6)
    active_state.tag = "ep_a"
    _ = cm.predict(nested_in, verbose=0)
    assert cm._ort_session is nsess_a

    # Distinct containers & keys must never collide in `_ort_session_cache`.
    np.testing.assert_allclose(cm.predict_on_batch([x]), x + 10.0, rtol=1e-6)
    np.testing.assert_allclose(cm.predict_on_batch((x,)), x - 10.0, rtol=1e-6)
    np.testing.assert_allclose(cm.predict_on_batch({1: x}), x + 5.0, rtol=1e-6)
    np.testing.assert_allclose(
        cm.predict_on_batch({True: x}), x * 5.0, rtol=1e-6
    )
    np.testing.assert_allclose(
        cm.predict_on_batch(collections.deque([{"a": x}])), x + 2.0, rtol=1e-6
    )
    np.testing.assert_allclose(
        cm.predict_on_batch(collections.deque([{"b": x}])), x - 2.0, rtol=1e-6
    )
    unhashable_meta = {"tag": [1, 2]}
    np.testing.assert_allclose(
        cm.predict_on_batch(TaggedBatch(x, "add", unhashable_meta)),
        x + 1.0,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        cm.predict_on_batch(TaggedBatch(x, "mul", unhashable_meta)),
        x * 3.0,
        rtol=1e-6,
    )

    # Exception safety: if `build_session` fails on a new provider tag, cached
    # `sess1` remains intact!
    orig_build_session = build_session

    def failing_build(*args, **kwargs):
        raise RuntimeError("simulated build_session failure")

    monkeypatch.setattr(
        "keras_onnxruntime.src.trainer.build_session", failing_build
    )
    active_state.tag = "ep_fail"
    with pytest.raises(RuntimeError, match="simulated build_session failure"):
        model.predict(x, verbose=0)
    assert model._ort_session is sess1
    monkeypatch.setattr(
        "keras_onnxruntime.src.trainer.build_session", orig_build_session
    )
    active_state.tag = "ep_a"
    np.testing.assert_allclose(model.predict(x, verbose=0), y1, rtol=1e-6)

    # Multi-threaded concurrency: threads with distinct provider tags execute
    # on their own session!
    seen_sessions = {}
    barrier = threading.Barrier(2)

    def tagged_build(inputs, outputs, providers=None):
        s, names = orig_build_session(
            inputs, outputs, providers=["CPUExecutionProvider"]
        )
        s._test_tag = providers[0][1]["arena_extend_strategy"]
        return s, names

    exec_tags = []
    orig_run_session = run_session

    def spied_run_session(session, input_names, arrays):
        exec_tags.append(
            (
                threading.current_thread().name,
                getattr(session, "_test_tag", None),
            )
        )
        return orig_run_session(session, input_names, arrays)

    monkeypatch.setattr(
        "keras_onnxruntime.src.trainer.build_session", tagged_build
    )
    monkeypatch.setattr(
        "keras_onnxruntime.src.trainer.run_session", spied_run_session
    )

    mt_model = keras.Sequential([keras.Input((4,)), keras.layers.Dense(3)])

    def worker(tag_name):
        active_state.tag = tag_name
        barrier.wait(timeout=5.0)
        for _ in range(4):
            res = mt_model.predict(x, verbose=0)
            seen_sessions[tag_name] = res

    ta = threading.Thread(target=worker, args=("thread_ep_1",), name="T1")
    tb = threading.Thread(target=worker, args=("thread_ep_2",), name="T2")
    ta.start()
    tb.start()
    ta.join(timeout=10.0)
    tb.join(timeout=10.0)
    assert set(seen_sessions) == {"thread_ep_1", "thread_ep_2"}
    np.testing.assert_allclose(
        seen_sessions["thread_ep_1"], seen_sessions["thread_ep_2"], rtol=1e-6
    )
    for t_name, s_tag in exec_tags:
        expected_tag = "thread_ep_1" if t_name == "T1" else "thread_ep_2"
        assert s_tag == expected_tag

    # Also verify `make_generate_function` traces separately when provider key
    # changes.
    trace_count = [0]

    def gen_step(t):
        trace_count[0] += 1
        return t * 2.0 + 1.0

    compiled_gen = keras_onnxruntime.make_generate_function(None, gen_step)
    active_state.tag = "ep_a"
    g1 = compiled_gen(x)
    _ = compiled_gen(x)
    assert trace_count[0] == 1

    active_state.tag = "ep_b"
    g2 = compiled_gen(x)
    assert trace_count[0] == 2
    np.testing.assert_allclose(g1, g2, rtol=1e-6, atol=1e-6)

    active_state.tag = "ep_a"
    _ = compiled_gen(x)
    assert trace_count[0] == 2


@pytest.mark.skipif(
    "CUDAExecutionProvider" not in ort.get_available_providers(),
    reason="CUDAExecutionProvider not installed in this environment.",
)
def test_live_cuda_execution_provider_models_dtypes_and_device_scope(
    monkeypatch,
):
    monkeypatch.delenv("KERAS_ORT_PROVIDERS", raising=False)
    assert keras_onnxruntime.get_execution_providers() == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]

    # 1. FP32 model with >= 1 KB zero-copy external initializer runs on
    #    CUDAExecutionProvider, switches to CPUExecutionProvider inside
    #    `with keras.device("cpu"):`, and returns to CUDA.
    inp = keras.Input((64,))
    dense = keras.layers.Dense(64, activation="gelu")
    model = keras.Model(inp, dense(inp))
    x = np.random.default_rng(7).normal(size=(4, 64)).astype("float32")

    out_cuda = model.predict(x, verbose=0)
    cuda_sess = model._ort_session
    assert cuda_sess.get_providers()[0] == "CUDAExecutionProvider"

    with keras.device("cpu"):
        assert keras_onnxruntime.get_execution_providers() == [
            "CPUExecutionProvider"
        ]
        out_cpu = model.predict(x, verbose=0)
        cpu_sess = model._ort_session
        assert cpu_sess is not cuda_sess
        assert cpu_sess.get_providers() == ["CPUExecutionProvider"]

    np.testing.assert_allclose(out_cuda, out_cpu, rtol=1e-3, atol=1e-4)

    # Exiting `keras.device("cpu")` restores CUDAExecutionProvider!
    out_cuda_again = model.predict(x, verbose=0)
    assert model._ort_session.get_providers()[0] == "CUDAExecutionProvider"
    np.testing.assert_allclose(out_cuda_again, out_cuda, rtol=1e-5, atol=1e-5)

    # Empty batch (0, 64) on CUDAExecutionProvider.
    out_empty = model.predict(np.zeros((0, 64), dtype="float32"), verbose=0)
    assert out_empty.shape == (0, 64)

    # 2. `mixed_float16` and `mixed_bfloat16` models on CUDAExecutionProvider.
    prev_policy = keras.mixed_precision.dtype_policy()
    try:
        for policy, np_dt in (
            ("mixed_float16", np.float16),
            ("mixed_bfloat16", ml_dtypes.bfloat16),
        ):
            keras.mixed_precision.set_dtype_policy(policy)
            m_mp = keras.Sequential(
                [
                    keras.Input((32,), dtype=policy.replace("mixed_", "")),
                    keras.layers.Dense(48, activation="silu"),
                    keras.layers.LayerNormalization(),
                    keras.layers.Dense(8),
                ]
            )
            x_mp = x[:, :32].astype(np_dt)
            y_gpu = m_mp.predict(x_mp, verbose=0)
            assert (
                m_mp._ort_session.get_providers()[0] == "CUDAExecutionProvider"
            )
            assert y_gpu.dtype == np_dt
            with keras.device("cpu"):
                y_cpu = m_mp.predict(x_mp, verbose=0)
            np.testing.assert_allclose(
                y_gpu.astype("float32"),
                y_cpu.astype("float32"),
                rtol=2e-2,
                atol=2e-2,
            )
    finally:
        keras.mixed_precision.set_dtype_policy(prev_policy)

    # 3. `make_generate_function` compiled `while_loop` (`Loop` subgraph) on
    #    CUDA vs CPU.
    def decode_loop(tokens):
        _, out_tokens = ops.while_loop(
            lambda step, _: step < 3,
            lambda step, cur: (
                step + 1,
                ops.slice_update(cur, [0, step], cur[:, step : step + 1] + 5),
            ),
            (ops.convert_to_tensor(0, "int32"), tokens),
        )
        return out_tokens

    gen_fn = keras_onnxruntime.make_generate_function(None, decode_loop)
    toks = np.array([[1, 2, 3, 4], [10, 20, 30, 40]], dtype="int32")
    got_cuda = gen_fn(toks)
    with keras.device("cpu"):
        got_cpu = gen_fn(toks)
    np.testing.assert_array_equal(got_cuda, got_cpu)
    np.testing.assert_array_equal(
        got_cuda, np.array([[6, 7, 8, 4], [15, 25, 35, 40]], dtype="int32")
    )


def test_importing_keras_onnxruntime_before_keras_avoids_circular_import():
    import os
    import subprocess
    import sys

    env = {
        k: v
        for k, v in os.environ.items()
        if k != "KERAS_ALLOW_UNOFFICIAL_BACKEND"
    }
    env["KERAS_BACKEND"] = "onnxruntime"

    for snippet in (
        "import sys, keras_onnxruntime; "
        "assert 'keras' not in sys.modules; "
        "assert 'keras_onnxruntime.src' not in sys.modules; "
        "assert isinstance(keras_onnxruntime.__version__, str); "
        "import keras; "
        "assert keras.config.backend() == 'onnxruntime'",
        "import keras_onnxruntime; "
        "assert keras_onnxruntime.get_execution_providers(); "
        "import keras; "
        "assert keras.config.backend() == 'onnxruntime'",
        "import keras_onnxruntime; "
        "assert callable("
        "keras_onnxruntime.make_generate_function(None, lambda x: x)"
        "); "
        "import keras; "
        "assert keras.config.backend() == 'onnxruntime'",
    ):
        res = subprocess.run(
            [sys.executable, "-c", snippet],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr


def test_missing_onnxruntime_raises_install_extras_hint(monkeypatch):
    from keras_onnxruntime.src.compiler import providers as providers_mod

    monkeypatch.setattr(providers_mod, "ort", None)
    with pytest.raises(
        ImportError,
        match=r"keras-onnxruntime\[cpu\].*keras-onnxruntime\[gpu\]",
    ):
        providers_mod.resolve_providers()
    with pytest.raises(
        ImportError,
        match=r"keras-onnxruntime\[cpu\].*keras-onnxruntime\[gpu\]",
    ):
        x = placeholder((2,), "float32")
        build_session([x], [x + 1.0])
