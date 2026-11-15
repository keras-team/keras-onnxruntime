"""Reproducible JAX vs ONNX Runtime numerical parity & latency benchmark on KerasHub models.

Usage (single environment containing both `jax` and `keras-onnxruntime`):
    python benchmarks/verify_kerashub_parity.py

Usage (separate per-backend virtual environments):
    python benchmarks/verify_kerashub_parity.py \
        --jax-python /path/to/jax-venv/bin/python \
        --ort-python /path/to/ort-venv/bin/python
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile

REPO_ROOT = str(pathlib.Path(__file__).resolve().parents[1])

WORKER_CODE = r'''
import json
import os
import sys
import time

backend_name, repo_root, work_dir, include_bert_base, include_gemma_2b = (
    sys.argv[1:6]
)
if backend_name == "onnxruntime":
    os.environ["KERAS_ALLOW_UNOFFICIAL_BACKEND"] = "1"
os.environ["KERAS_BACKEND"] = backend_name
sys.path.insert(0, repo_root)

import keras
import keras_hub
import numpy as np


def _bench_predict(model, inputs, warmup=2, runs=10):
    for _ in range(warmup):
        out = model.predict(inputs, verbose=0)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = model.predict(inputs, verbose=0)
        times.append((time.perf_counter() - t0) * 1000.0)
    return out, float(np.median(times))


results = {
    "backend": keras.config.backend(),
    "keras_version": keras.__version__,
    "kerashub_version": keras_hub.__version__,
    "models": {},
}

# 1. Pretrained BERT-Tiny SST-2 sentiment classifier (raw text strings -> tokenizer -> ONNX).
sst2_texts = [
    "An exhilarating masterpiece with brilliant performances and sharp direction.",
    "Dull, predictable, and painfully slow from start to finish.",
    "Warm, witty, and surprisingly moving cinema.",
    "A muddled script wastes an otherwise talented cast.",
]
bert_sst2 = keras_hub.models.BertTextClassifier.from_preset("bert_tiny_en_uncased_sst2")
sst2_out, sst2_ms = _bench_predict(bert_sst2, sst2_texts)
results["models"]["bert_tiny_en_uncased_sst2"] = {
    "params": int(bert_sst2.count_params()),
    "logits": np.asarray(sst2_out, dtype="float32").tolist(),
    "median_ms": sst2_ms,
}

# 2. Pretrained 12-layer BERT-Base backbone (109.5M parameters).
if include_bert_base == "1":
    bert_base = keras_hub.models.BertBackbone.from_preset("bert_base_en_uncased")
    rng = np.random.default_rng(7)
    bb_in = {
        "token_ids": rng.integers(100, 5000, size=(2, 32), dtype="int32"),
        "segment_ids": np.zeros((2, 32), dtype="int32"),
        "padding_mask": np.ones((2, 32), dtype="int32"),
    }
    bb_in["padding_mask"][0, 24:] = 0
    bb_out, bb_ms = _bench_predict(bert_base, bb_in, warmup=2, runs=5)
    results["models"]["bert_base_en_uncased"] = {
        "params": int(bert_base.count_params()),
        "logits": np.asarray(bb_out["pooled_output"], dtype="float32").tolist(),
        "sequence_slice": np.asarray(bb_out["sequence_output"][:, :4, :8], dtype="float32").tolist(),
        "median_ms": bb_ms,
    }

# 3. Pretrained Gemma 1 CausalLM (RoPE + GQA + RMSNorm + GeGLU + KV-cached generation).
gemma1 = keras_hub.models.GemmaCausalLM.from_preset(
    "hf://ariG23498/tiny-gemma-test", preprocessor=None
)
gemma1.compile(sampler="greedy")
g_in = {
    "token_ids": np.array(
        [[2, 14, 29, 43, 0, 0, 0, 0], [2, 8, 19, 37, 51, 0, 0, 0]], dtype="int32"
    ),
    "padding_mask": np.array(
        [[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0]], dtype="int32"
    ),
}
g1_out, g1_ms = _bench_predict(gemma1, g_in)
g1_gen = gemma1.generate(g_in, stop_token_ids=[1])
results["models"]["gemma_causal_lm"] = {
    "params": int(gemma1.count_params()),
    "logits": np.asarray(g1_out, dtype="float32").tolist(),
    "generated_ids": np.asarray(g1_gen["token_ids"], dtype="int32").tolist(),
    "median_ms": g1_ms,
}

# 4. Pretrained Gemma 2 CausalLM (sliding-window attention + logit soft-capping + post-norms).
gemma2 = keras_hub.models.GemmaCausalLM.from_preset(
    "hf://ariG23498/tiny-gemma-2-test", preprocessor=None
)
gemma2.compile(sampler="greedy")
g2_out, g2_ms = _bench_predict(gemma2, g_in)
g2_gen = gemma2.generate(g_in, stop_token_ids=[1])
results["models"]["gemma2_causal_lm"] = {
    "params": int(gemma2.count_params()),
    "logits": np.asarray(g2_out, dtype="float32").tolist(),
    "generated_ids": np.asarray(g2_gen["token_ids"], dtype="int32").tolist(),
    "median_ms": g2_ms,
}

# 5. Full pretrained Gemma 2B (2.5B parameters, ~10 GB fp32 — 5x the 2 GB protobuf limit).
if include_gemma_2b == "1":
    gemma_2b = keras_hub.models.GemmaCausalLM.from_preset(
        "gemma_2b_en", preprocessor=None
    )
    g2b_in = {
        "token_ids": np.array([[2, 651, 9456, 576, 2793, 603, 0, 0]], dtype="int32"),
        "padding_mask": np.array([[1, 1, 1, 1, 1, 1, 0, 0]], dtype="int32"),
    }
    g2b_out, g2b_ms = _bench_predict(gemma_2b, g2b_in, warmup=1, runs=3)
    results["models"]["gemma_2b_en"] = {
        "params": int(gemma_2b.count_params()),
        "logits": np.asarray(g2b_out[:, :6, :64], dtype="float32").tolist(),
        "median_ms": g2b_ms,
    }

out_file = os.path.join(work_dir, f"{backend_name}.json")
with open(out_file, "w") as f:
    json.dump(results, f)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jax-python", default=sys.executable)
    parser.add_argument("--ort-python", default=sys.executable)
    parser.add_argument(
        "--skip-bert-base",
        action="store_true",
        help="Skip the 109.5M-parameter bert_base_en_uncased checkpoint.",
    )
    parser.add_argument(
        "--include-gemma-2b",
        action="store_true",
        help="Include the 2.5B-parameter (~10 GB fp32) gemma_2b_en checkpoint.",
    )
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    include_bb = "0" if args.skip_bert_base else "1"
    include_g2b = "1" if args.include_gemma_2b else "0"
    with tempfile.TemporaryDirectory() as tmp:
        worker_path = os.path.join(tmp, "worker.py")
        with open(worker_path, "w") as f:
            f.write(WORKER_CODE)

        for backend_name, py_bin in (
            ("jax", args.jax_python),
            ("onnxruntime", args.ort_python),
        ):
            print(f"Running {backend_name} benchmark via {py_bin} ...", flush=True)
            subprocess.run(
                [
                    py_bin,
                    worker_path,
                    backend_name,
                    REPO_ROOT,
                    tmp,
                    include_bb,
                    include_g2b,
                ],
                check=True,
            )

        with open(os.path.join(tmp, "jax.json")) as f:
            jax_res = json.load(f)
        with open(os.path.join(tmp, "onnxruntime.json")) as f:
            ort_res = json.load(f)

    import numpy as np

    summary = {
        "jax_keras": jax_res["keras_version"],
        "ort_keras": ort_res["keras_version"],
        "comparisons": {},
    }
    print(
        "\nModel                          Params      Max |diff|   Mean |diff|  "
        "Top-1 Match   JAX (ms)   ORT (ms)"
    )
    print("-" * 98)
    for model_name, j_entry in jax_res["models"].items():
        o_entry = ort_res["models"][model_name]
        j_log = np.asarray(j_entry["logits"], dtype="float32")
        o_log = np.asarray(o_entry["logits"], dtype="float32")
        abs_diff = np.abs(j_log - o_log)
        max_diff = float(np.max(abs_diff))
        mean_diff = float(np.mean(abs_diff))
        top1_match = bool(
            np.array_equal(np.argmax(j_log, axis=-1), np.argmax(o_log, axis=-1))
        )
        np.testing.assert_allclose(o_log, j_log, rtol=1e-4, atol=1e-4)

        extra = {}
        if "sequence_slice" in j_entry:
            j_seq = np.asarray(j_entry["sequence_slice"], dtype="float32")
            o_seq = np.asarray(o_entry["sequence_slice"], dtype="float32")
            extra["seq_max_abs_diff"] = float(np.max(np.abs(j_seq - o_seq)))
            np.testing.assert_allclose(o_seq, j_seq, rtol=1e-4, atol=1e-4)
        if "generated_ids" in j_entry:
            gen_match = j_entry["generated_ids"] == o_entry["generated_ids"]
            extra["generated_ids_exact_match"] = gen_match
            assert gen_match, (
                f"Generated token mismatch on {model_name}: "
                f"{j_entry['generated_ids']} vs {o_entry['generated_ids']}"
            )

        summary["comparisons"][model_name] = {
            "params": j_entry["params"],
            "max_abs_diff": max_diff,
            "mean_abs_diff": mean_diff,
            "top1_match": top1_match,
            "jax_median_ms": j_entry["median_ms"],
            "ort_median_ms": o_entry["median_ms"],
            **extra,
        }
        print(
            f"{model_name:30s} {j_entry['params']:10,d}  {max_diff:10.3e}   "
            f"{mean_diff:10.3e}   {str(top1_match):11s}   "
            f"{j_entry['median_ms']:8.2f}   {o_entry['median_ms']:8.2f}"
        )

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
