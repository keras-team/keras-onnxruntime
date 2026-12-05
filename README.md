# ONNX Runtime backend implementation for Keras

`keras-onnxruntime` is an ONNX Runtime pluggable inference backend for **Keras 3** and **KerasHub**.

`keras-onnxruntime` runs Keras 3 models and pretrained KerasHub architectures (`Qwen3CausalLM`, `SmolVLM2CausalLM`, `Gemma4CausalLM`, `ModernBertTextEmbedder`, `BertTextClassifier`, CNNs, and Functional/Subclassed models) directly on **ONNX Runtime**; the backend itself has **zero runtime dependency on TensorFlow, JAX, or PyTorch**.

## Highlights

- **Dual-Mode Execution:**
  - **Eager mode** (`model(x)` / `keras.ops.*`): executes eagerly via immutable `ONNXTensor` buffers backed by NumPy/SciPy (keeping raw NumPy scalars/arrays distinct from backend tensors for nested `Layer` calls, preserving `ONNXTensor` across 0-D scalar ops, protecting variable weights as read-only, and yielding to `KerasTensor` in Functional API expressions).
  - **Compiled ONNX mode** (`model.predict(x)` / `model.evaluate(x, y)` / `keras_onnxruntime.make_generate_function`): traces `model.call` or autoregressive `generate_step` loops (`Loop` / `If` subgraphs) on symbolic `ONNXKerasTensor` placeholders into a validated **ONNX opset 18** (`IR v9`) `ModelProto` and executes via `onnxruntime.InferenceSession` across `float32`, `float16`, and `bfloat16`.
- **Hardware Execution Providers (GPU & CPU):** Automatically uses `CUDAExecutionProvider` or `DmlExecutionProvider` when `onnxruntime-gpu` or `onnxruntime-directml` is installed (falling back to `CPUExecutionProvider`), with explicit `KERAS_ORT_PROVIDERS` overrides and `with keras.device("cpu"):` / `with keras.device("gpu:0"):` scoping (including opt-in `CoreMLExecutionProvider` on Apple Silicon).
- **Unlimited Model Size (`> 2 GB` Zero-Copy Weights):** Weight tensors (`>= 1 KB`) are bound directly from memory via `onnxruntime.SessionOptions.add_external_initializers` and `OrtValue`, completely bypassing Protocol Buffers' 2 GB serialization ceiling with **zero temporary files on disk** and **zero per-model hooks in KerasHub**.
- **Lightweight & Framework-Free:** Requires only `keras`, `numpy`, `scipy`, `onnx`, and `onnxruntime`.
- **Numerical Parity:** Matches JAX/PyTorch float32 outputs within floating-point round-off and produces bit-identical greedy token sequences in autoregressive `.generate()`.

## Installation

`keras-onnxruntime` separates its CPU and NVIDIA GPU runtimes into optional extras (`[cpu]` and `[gpu]`) so `onnxruntime` and `onnxruntime-gpu` never conflict in the same environment.

### CPU (Standalone or Notebook)

```bash
pip install -U "git+https://github.com/keras-team/keras.git"
pip install -U "keras-onnxruntime[cpu,kerashub] @ git+https://github.com/keras-team/keras-onnxruntime.git"
pip install -U --no-deps "git+https://github.com/keras-team/keras-hub.git"
```

### NVIDIA CUDA GPU / Google Colab

```bash
pip install -U "git+https://github.com/keras-team/keras.git"
pip install -U "keras-onnxruntime[gpu,kerashub] @ git+https://github.com/keras-team/keras-onnxruntime.git"
pip install -U --no-deps "git+https://github.com/keras-team/keras-hub.git"
```

> **Note (Google Colab):** If `keras` was already imported in the notebook session before installing, click **Runtime -> Restart session** before running model code.

## Configuring your backend

Set `KERAS_ALLOW_UNOFFICIAL_BACKEND=1`, then select the backend either with the environment variable `KERAS_BACKEND` or in your local config file at `~/.keras/keras.json`. Example:

```
export KERAS_ALLOW_UNOFFICIAL_BACKEND=1
export KERAS_BACKEND="onnxruntime"
```

In Colab, you can do:

```python
import os

os.environ["KERAS_ALLOW_UNOFFICIAL_BACKEND"] = "1"
os.environ["KERAS_BACKEND"] = "onnxruntime"

import keras
```

**Note:** The backend must be configured before importing `keras`, and the backend cannot be changed after
the package has been imported.

**Note:** The ONNX Runtime backend is an inference-only backend. It runs `model.predict()`, `model.evaluate()`
and KerasHub `generate()`. `model.fit()` and `model.train_on_batch()` raise `NotImplementedError`.

## Execution Providers & Device Scoping

`keras_onnxruntime.get_execution_providers()` returns the active provider list:

1. **`with keras.device("..."):`** Scopes sessions to `"cpu"`, `"gpu:0"` (`CUDAExecutionProvider` -> `DmlExecutionProvider` -> `CoreMLExecutionProvider` -> `CPUExecutionProvider`), `"cuda:0"`, `"coreml"`, or `"dml:0"`, automatically rebuilding cached sessions when the active provider changes.
2. **`KERAS_ORT_PROVIDERS`:** Comma-separated provider list validated against `onnxruntime.get_available_providers()` (for example, `KERAS_ORT_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider` or `KERAS_ORT_PROVIDERS=CoreMLExecutionProvider`).
3. **Default Auto-Discovery & IEEE `float32` Precision:** Enables `CUDAExecutionProvider` or `DmlExecutionProvider` when installed, with `CPUExecutionProvider` fallback. On NVIDIA Ampere+ GPUs, `CUDAExecutionProvider` defaults to IEEE `float32` (`use_tf32=0`, matching PyTorch 2.x); set `KERAS_ORT_ALLOW_TF32=1` to opt into TF32 TensorCore accumulation.

## Quickstart

### Keras 3 Models

```python
import os

os.environ["KERAS_ALLOW_UNOFFICIAL_BACKEND"] = "1"
os.environ["KERAS_BACKEND"] = "onnxruntime"

import keras
import keras_onnxruntime
import numpy as np

print("Active providers:", keras_onnxruntime.get_execution_providers())

inputs = keras.Input(shape=(32, 32, 3))
x = keras.layers.Conv2D(16, 3, padding="same", activation="silu")(inputs)
x = keras.layers.BatchNormalization()(x)
x = keras.layers.GlobalAveragePooling2D()(x)
outputs = keras.layers.Dense(10, activation="softmax")(x)
model = keras.Model(inputs, outputs)

batch = np.random.randn(4, 32, 32, 3).astype("float32")
probs = model.predict(batch)  # Compiled & cached ONNX Runtime InferenceSession

with keras.device("cpu"):
    probs_cpu = model.predict(batch)  # Pinned to CPUExecutionProvider
```

### KerasHub Pretrained Models (`compile`, `predict`, & `generate`)

> **Note:** Both `model.predict()` / `model.evaluate()` and autoregressive / diffusion `model.generate()` compile to ONNX Runtime automatically via Keras 3.16's `Trainer` and KerasHub's pluggable backend generation hook (`keras_onnxruntime.src.keras_hub.make_generate_function`).

#### 1. `Qwen3CausalLM` — Decoder-Only Text LLM (Ungated Hugging Face Hub)

```python
import os

os.environ["KERAS_ALLOW_UNOFFICIAL_BACKEND"] = "1"
os.environ["KERAS_BACKEND"] = "onnxruntime"

import keras_hub
import keras_onnxruntime

print("Active ORT providers:", keras_onnxruntime.get_execution_providers())

qwen = keras_hub.models.Qwen3CausalLM.from_preset("hf://Qwen/Qwen3-0.6B")
qwen.preprocessor.sequence_length = 64
qwen.compile(sampler="greedy")

# Compiled ONNX Runtime predict()
logits = qwen.predict(["The capital of France is"])

# Compiled ONNX Runtime generate() — zero manual hook setup required
print(qwen.generate("The capital of France is", max_length=32))
```

#### 2. `SmolVLM2CausalLM` — Vision-Language Multimodal Model (Image + Text Generation)

```python
import os

os.environ["KERAS_ALLOW_UNOFFICIAL_BACKEND"] = "1"
os.environ["KERAS_BACKEND"] = "onnxruntime"

import keras_hub
import numpy as np

vlm = keras_hub.models.SmolVLM2CausalLM.from_preset(
    "hf://HuggingFaceTB/SmolVLM2-256M-Video-Instruct"
)
vlm.compile(sampler="greedy")

image = np.zeros((384, 384, 3), dtype="uint8")
response = vlm.generate(
    {
        "prompts": (
            "<|im_start|>User:<image>What color is this image?"
            "<end_of_utterance>\nAssistant:"
        ),
        "images": image,
    },
    max_length=1152,
)
print(response)
```

#### 3. `Gemma4CausalLM` — Multi-GB Multimodal LLM (`bfloat16`, `> 2 GB` Zero-Copy Weights)

> **Note:** `Gemma4CausalLMPreprocessor` in `keras-hub` currently uses TensorFlow string/ragged ops for preprocessing (pre-installed on Google Colab; run `pip install tensorflow-cpu` in standalone environments, or pass `preprocessor=None` for TF-free tokenized inputs).

```python
import os

os.environ["KERAS_ALLOW_UNOFFICIAL_BACKEND"] = "1"
os.environ["KERAS_BACKEND"] = "onnxruntime"
# Set KAGGLE_API_TOKEN (for KGAT_... tokens) or KAGGLE_USERNAME + KAGGLE_KEY
# after accepting the Gemma 4 license at https://www.kaggle.com/models/keras/gemma4

import keras
import keras_hub

keras.config.set_dtype_policy("bfloat16")
gemma4_lm = keras_hub.models.Gemma4CausalLM.from_preset("gemma4_instruct_2b")
gemma4_lm.compile(sampler="greedy")

# Compiled ONNX Runtime predict()
logits = gemma4_lm.predict(
    {
        "prompts": ["What is the capital of France?"],
        "responses": [""],
    }
)

# Compiled ONNX Runtime generate()
print(
    gemma4_lm.generate(
        "Explain ONNX Runtime in two sentences.",
        max_length=64,
    )
)
```

## Architecture

- **`keras_onnxruntime/src/compiler/`**: the symbolic `ONNXKerasTensor` graph recorder (including `Loop` / `If` subgraphs), ONNX opset 18 dtype guardrails, the `ModelProto` builder, execution-provider discovery with `keras.device(...)` scoping, and the `onnxruntime.InferenceSession` compiler with zero-copy external weights.
- **`keras_onnxruntime/src/tensor.py`**: the immutable eager `ONNXTensor`.
- **`keras_onnxruntime/src/ops/`**: the `keras.ops` namespaces `numpy`, `nn`, `math`, `linalg`, `image` and `core`. Ops compute with NumPy/SciPy for concrete inputs and record ONNX nodes when an input is symbolic.
- **`keras_onnxruntime/src/random.py`, `rnn.py` & `trainer.py`**: random ops, recurrent loops, and the `Trainer` behind `predict()` and `evaluate()`.
- **`keras_onnxruntime/src/compile_generate.py` & `keras_hub.py`**: compiled autoregressive generation and the KerasHub `generate()` hook (`make_generate_function`).

Tests for operations and dtypes that are not supported yet are skipped, see [Skipped tests](#skipped-tests).

## Local development

For development, you need the `keras-onnxruntime` repository checked out
locally, together with the `keras` and `keras-hub` repositories. That's because
most of the unit tests code is in those two repositories.

We first check out the `keras` and `keras-hub` repositories.

```
gh repo clone keras-team/keras
gh repo clone keras-team/keras-hub
```

To run the Keras or KerasHub suite, first install the test dependencies of that
repository, as CI does.

```
pip install -r keras/requirements.txt      # for the Keras suite
pip install -r keras-hub/requirements.txt  # for the KerasHub suite
```

Assuming you have a fork of `keras-onnxruntime`, you will run the following.
This also installs `keras-onnxruntime` locally so that `keras` can find and
import the `keras_onnxruntime` module.

```
gh repo clone <your_github_handle>/keras-onnxruntime
cd keras-onnxruntime
pip install -U "git+https://github.com/keras-team/keras.git"
pip install -e ".[cpu,dev,kerashub]"
pip install -U --no-deps "git+https://github.com/keras-team/keras-hub.git"
cd ..
```

### Running tests

There are three suites. The first one runs from the root of this repository,
the other two from the root of the `keras` and `keras-hub` checkouts.

```bash
# 1. ONNX Runtime compiler, session, provider & KerasHub parity tests
KERAS_ALLOW_UNOFFICIAL_BACKEND=1 KERAS_BACKEND=onnxruntime pytest tests/

# 2. Full Keras Core test suite (run from a keras checkout)
KERAS_ALLOW_UNOFFICIAL_BACKEND=1 KERAS_HOME=../keras-onnxruntime/.github/workflows/config \
  pytest keras -n auto --dist loadfile \
  --ignore keras/src/applications --ignore keras/src/wrappers

# 3. Full KerasHub test suite (run from a keras-hub checkout)
KERAS_ALLOW_UNOFFICIAL_BACKEND=1 KERAS_BACKEND=onnxruntime \
  pytest keras_hub -n auto --dist loadfile \
  -p keras_onnxruntime.pytest_kerashub_plugin
```

All three run against Keras and KerasHub `master`, on every pull request and
in a nightly workflow.

### Skipped tests

Tests of the shared suites that the backend cannot pass yet are skipped through
two lists at the root of this repository. They are found next to the package,
so they apply with the editable install above.

- `excluded_tests.txt`: Keras tests, one full pytest node id per line.
- `excluded_kerashub_tests.txt`: KerasHub tests, one full pytest node id or
  path prefix per line, applied by `keras_onnxruntime.pytest_kerashub_plugin`.

### When to add a test under `tests/`

The Keras and KerasHub suites are the main tests of this backend. `tests/`
holds what they cannot see: the ONNX compiler invariants (opset 18 guardrails,
`Loop` / `If` subgraphs), the traced ONNX path of an op with dynamic shapes,
execution providers and `keras.device` scoping, sessions, `> 2 GB` zero-copy
weights, `make_generate_function`, and end-to-end KerasHub parity checks. Write
such a test for the general contract of the op, not for the model that exposed
the bug. When a shared-suite test already covers the behaviour, fix the backend
or add the test to a skip list, and do not add a copy here.

## Formatting the code

The code is linted with [Ruff](https://docs.astral.sh/ruff/), including import
sorting, run through `pre-commit`. The first time you are setting up the repo,
please run `pre-commit install`. Note that this needs to be done only once at
the beginning.

Now, whenever you run `git commit -m "<message>"`, the code is automatically
linted and fixable errors are fixed. If there's any error, the commit will not
go through. Please fix the error (most of the times, the error is fixed
automatically by the linter) and re-run the following:

```
git add .
git commit -m "<message>"
```

In case you want to run the above manually on all files, you can do the
following:

```
pre-commit run --all-files
```
