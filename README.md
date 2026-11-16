# keras-onnxruntime

An ONNX Runtime pluggable inference backend for **Keras 3** and **KerasHub**.

`keras-onnxruntime` runs Keras 3 models and pretrained KerasHub architectures (`Qwen3CausalLM`, `SmolVLM2CausalLM`, `Gemma4CausalLM`, `ModernBertTextEmbedder`, `BertTextClassifier`, CNNs, and Functional/Subclassed models) directly on **ONNX Runtime**; the backend itself has **zero runtime dependency on TensorFlow, JAX, or PyTorch**.

## Highlights

- **Dual-Mode Execution:**
  - **Eager mode** (`model(x)` / `keras.ops.*`): executes immediately in NumPy/SciPy for interactive debugging, weight initialization, evaluation metrics, and eager control flow.
  - **Compiled ONNX mode** (`model.predict(x)` / `model.evaluate(x, y)` / `keras_onnxruntime.make_generate_function`): traces `model.call` or autoregressive `generate_step` loops (`Loop` / `If` subgraphs) on symbolic `ONNXKerasTensor` placeholders into a validated **ONNX opset 18** (`IR v9`) `ModelProto` and executes via `onnxruntime.InferenceSession` across `float32`, `float16`, and `bfloat16`.
- **Hardware Execution Providers (GPU & CPU):** Automatically uses `CUDAExecutionProvider` or `DmlExecutionProvider` when `onnxruntime-gpu` or `onnxruntime-directml` is installed (falling back to `CPUExecutionProvider`), with explicit `KERAS_ORT_PROVIDERS` overrides and `with keras.device("cpu"):` / `with keras.device("gpu:0"):` scoping (including opt-in `CoreMLExecutionProvider` on Apple Silicon).
- **Unlimited Model Size (`> 2 GB` Zero-Copy Weights):** Weight tensors (`>= 1 KB`) are bound directly from memory via `onnxruntime.SessionOptions.add_external_initializers` and `OrtValue`, completely bypassing Protocol Buffers' 2 GB serialization ceiling with **zero temporary files on disk** and **zero per-model hooks in KerasHub**.
- **Lightweight & Framework-Free:** Requires only `keras`, `numpy`, `scipy`, `onnx`, and `onnxruntime`.
- **Numerical Parity:** Matches JAX/PyTorch float32 outputs within floating-point round-off and produces bit-identical greedy token sequences in autoregressive `.generate()`.

## Installation

### CPU (Standalone or Notebook)

```bash
pip install -U "git+https://github.com/keras-team/keras.git"
pip install -U "keras-onnxruntime[kerashub] @ git+https://github.com/laxmareddyp/keras-onnxruntime.git"
pip install -U --no-deps "git+https://github.com/keras-team/keras-hub.git"
```

### NVIDIA CUDA GPU / Google Colab

```bash
pip install -U "git+https://github.com/keras-team/keras.git"
pip install -U "keras-onnxruntime[kerashub] @ git+https://github.com/laxmareddyp/keras-onnxruntime.git"
pip install -U --no-deps "git+https://github.com/keras-team/keras-hub.git"

# Replace CPU onnxruntime with CUDA + cuDNN runtime wheels
pip uninstall -y onnxruntime
pip install -U "onnxruntime-gpu[cuda,cudnn]"
```

> **Note (Google Colab):** If `keras` was already imported in the notebook session before installing, click **Runtime -> Restart session** before running model code.

### Local Development

```bash
pip install -U "git+https://github.com/keras-team/keras.git"
pip install -e ".[dev,kerashub]"
pip install -U --no-deps "git+https://github.com/keras-team/keras-hub.git"
```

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

> **Note:** `model.predict()` and `model.evaluate()` compile to ONNX Runtime automatically via Keras 3's `Trainer`. Attaching `model.generate_function = keras_onnxruntime.make_generate_function(...)` compiles autoregressive `.generate()` into an ONNX `Loop` graph today and will happen automatically once the generic backend generation hook lands in `keras-hub`.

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

# Compiled ONNX Runtime generate()
qwen.generate_function = keras_onnxruntime.make_generate_function(
    qwen, qwen.generate_step, static_argnames=("stop_token_ids",)
)
print(qwen.generate("The capital of France is", max_length=32))
```

#### 2. `SmolVLM2CausalLM` — Vision-Language Multimodal Model (Image + Text Generation)

```python
import os

os.environ["KERAS_ALLOW_UNOFFICIAL_BACKEND"] = "1"
os.environ["KERAS_BACKEND"] = "onnxruntime"

import keras_hub
import keras_onnxruntime
import numpy as np

vlm = keras_hub.models.SmolVLM2CausalLM.from_preset(
    "hf://HuggingFaceTB/SmolVLM2-256M-Video-Instruct"
)
vlm.compile(sampler="greedy")
vlm.generate_function = keras_onnxruntime.make_generate_function(
    vlm, vlm.generate_step, static_argnames=("stop_token_ids",)
)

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
import keras_onnxruntime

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
gemma4_lm.generate_function = keras_onnxruntime.make_generate_function(
    gemma4_lm, gemma4_lm.generate_step, static_argnames=("stop_token_ids",)
)
print(
    gemma4_lm.generate(
        "Explain ONNX Runtime in two sentences.",
        max_length=64,
    )
)
```

## Architecture & Operator Coverage

- **`keras_onnxruntime/src/compiler/` & `compile_generate.py`**: Symbolic `ONNXKerasTensor` graph recorder (`Loop` / `If` subgraphs, `bfloat16` / `float16` auto-fallback, fancy & boolean indexing), ONNX opset 18 dtype/schema guardrails, topological builder (`IR v9`), execution-provider discovery & `keras.device(...)` scoping (`providers.py`), zero-copy external-initializer `onnxruntime.InferenceSession` compiler, and `make_generate_function`.
- **`keras_onnxruntime/src/numpy.py`**: Elementwise arithmetic & trig, Keras dtype promotion, comparisons & logical ops, `where` (1-arg & 3-arg), `nonzero`, `broadcast_arrays`, `slogdet`, `divide_no_nan`, reductions (`sum`, `prod`, `mean`, `var`, `std`, `max`, `min`, `any`, `all`, `argmax`, `argmin`, `cumsum`, `cumprod`), rounding & predicates (`floor`, `ceil`, `round`, `isnan`, `isinf`, `isfinite`), tensor manipulation (`reshape`, `transpose`, `moveaxis`, `squeeze`, `expand_dims`, `concatenate`, `stack`, `split`, `tile`, `repeat`, `pad`, `flip`, `take`, `take_along_axis`, `broadcast_to`, `tril`, `triu`, `eye`, `identity`, `diag`), and contractions (`matmul`, `dot`, `tensordot`, `einsum`).
- **`keras_onnxruntime/src/nn.py`**: 1D/2D/3D `conv`, `depthwise_conv`, `separable_conv`, `conv_transpose`, `max_pool`, `average_pool`, fused & general `layer_normalization`, `rms_normalization`, `batch_normalization`, `moments`, `one_hot`, `dot_product_attention` (MHA, GQA, MQA, causal, masked), `softmax`, `log_softmax`, `gelu`, `silu`/`swish`, `relu`, `relu6`, `elu`, `selu`, `leaky_relu`, `softplus`, `log_sigmoid`, `hard_sigmoid`, `hard_silu`/`hard_swish`, and `squareplus`.
- **`keras_onnxruntime/src/math.py`, `linalg.py`, `image.py`, `rnn.py`, `random.py` & `core.py`**: Spectral ops (`fft`, `fft2`, `ifft2`, `rfft`, `irfft`, `stft`, `istft`), special & segment ops (`erf`, `erfinv`, `lgamma`, `digamma`, `igamma`, `igammac`, `bessel_i0e`, `bessel_i1e`, `rsqrt`, `logsumexp`, `top_k`, `in_top_k`, `extract_sequences`, `segment_sum`, `segment_max`), linear algebra (`qr`, `svd`, `cholesky`, `inv`, `solve`, `solve_triangular`, `lu_factor`, `norm`, `matrix_power`, `pinv`, `slogdet`), full `ops.image` (`resize` with bilinear/nearest/bicubic/lanczos3/lanczos5/area & antialiasing, `affine_transform`, `perspective_transform`, `map_coordinates`, `gaussian_blur`, `elastic_transform`, `crop_images`, `pad_images`, `rgb_to_grayscale`, `rgb_to_hsv`, `hsv_to_rgb`), recurrent loops (`rnn`), symbolic & eager `random.*`, `slice`, `slice_update`, `scatter`, `scatter_update`, `while_loop`, `fori_loop`, `cond`, `switch`, and `Trainer`.

## Running Tests

`tests/` covers ONNX Runtime–specific internals (`CUDAExecutionProvider` / `keras.device` scoping, `> 2 GB` zero-copy external weight binding, opset-18 IR & `Loop`/`If` compiler invariants, and `make_generate_function`):

```bash
# 1. ONNX Runtime compiler, session, provider & KerasHub parity tests
KERAS_ALLOW_UNOFFICIAL_BACKEND=1 KERAS_BACKEND=onnxruntime pytest tests/

# 2. Full Keras Core test suite (run from a keras checkout)
KERAS_ALLOW_UNOFFICIAL_BACKEND=1 KERAS_HOME=../keras-onnxruntime/.github/workflows/config \
  pytest keras -n auto --dist loadscope \
  --ignore keras/src/applications --ignore keras/src/wrappers

# 3. Full KerasHub test suite (run from a keras-hub checkout)
KERAS_ALLOW_UNOFFICIAL_BACKEND=1 KERAS_BACKEND=onnxruntime \
  pytest keras_hub -n auto --dist loadscope \
  -p keras_onnxruntime.pytest_kerashub_plugin
```
