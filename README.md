# keras-onnxruntime

An ONNX Runtime pluggable inference backend for **Keras 3** and **KerasHub**.

`keras-onnxruntime` runs Keras 3 models and pretrained KerasHub architectures (`BertTextClassifier`, `BertBackbone`, `GemmaCausalLM`, `GemmaBackbone`, CNNs, and Functional/Subclassed models) directly on **ONNX Runtime** with **zero runtime dependency on TensorFlow, JAX, or PyTorch**.

## Highlights

- **Dual-Mode Execution:**
  - **Eager mode** (`model(x)` / `keras.ops.*`): executes immediately in NumPy/SciPy for interactive debugging, weight initialization, evaluation metrics, and eager control flow.
  - **Compiled ONNX mode** (`model.predict(x)` / `model.evaluate(x, y)` / `keras_onnxruntime.make_generate_function`): traces `model.call` or autoregressive `generate_step` loops (`Loop` / `If` subgraphs) on symbolic `ONNXKerasTensor` placeholders into a validated **ONNX opset 18** (`IR v9`) `ModelProto` and executes via `onnxruntime.InferenceSession` across `float32`, `float16`, and `bfloat16`.
- **Hardware Execution Providers (GPU & CPU):** Automatically uses `CUDAExecutionProvider` or `DmlExecutionProvider` when `onnxruntime-gpu` or `onnxruntime-directml` is installed (falling back to `CPUExecutionProvider`), with explicit `KERAS_ORT_PROVIDERS` overrides and `with keras.device("cpu"):` / `with keras.device("gpu:0"):` scoping (including opt-in `CoreMLExecutionProvider` on Apple Silicon).
- **Unlimited Model Size (`> 2 GB` Zero-Copy Weights):** Weight tensors (`>= 1 KB`) are bound directly from memory via `onnxruntime.SessionOptions.add_external_initializers` and `OrtValue`, completely bypassing Protocol Buffers' 2 GB serialization ceiling with **zero temporary files on disk** and **zero per-model hooks in KerasHub**.
- **Lightweight & Framework-Free:** Requires only `keras`, `numpy`, `scipy`, `onnx`, and `onnxruntime`.
- **Numerical Parity with JAX:** Matches `KERAS_BACKEND=jax` within float32 round-off (`4.5e-7` to `5.3e-5` max absolute difference from 4M-parameter BERT-Tiny up to 2.5B-parameter `gemma_2b_en`) and produces bit-identical greedy token sequences in `GemmaCausalLM.generate()`.

## Installation

```bash
# CPU (default)
pip install -e .

# NVIDIA CUDA GPU (bundles CUDA & cuDNN runtime wheels)
pip install -e ".[gpu]"

# Optional: TensorFlow-free KerasHub & test dependencies
pip install -e ".[dev,kerashub]"
pip install --no-deps git+https://github.com/keras-team/keras-hub.git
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

### KerasHub Pretrained Models (`BertTextClassifier` & `GemmaCausalLM`, Including Multi-GB Checkpoints)

```python
import os

os.environ["KERAS_ALLOW_UNOFFICIAL_BACKEND"] = "1"
os.environ["KERAS_BACKEND"] = "onnxruntime"

import keras_hub
import numpy as np

# 1. Pretrained BERT text classification from raw strings
classifier = keras_hub.models.BertTextClassifier.from_preset(
    "bert_tiny_en_uncased_sst2"
)
logits = classifier.predict(
    [
        "An exhilarating masterpiece with brilliant performances.",
        "Dull, predictable, and painfully slow.",
    ]
)

# 2. Pretrained 2.5B Gemma (~10 GB fp32) — zero 2 GB cap, zero temp files
gemma_2b = keras_hub.models.GemmaCausalLM.from_preset(
    "gemma_2b_en", preprocessor=None
)
prompt = {
    "token_ids": np.array([[2, 651, 9456, 576, 2793, 603, 0, 0]], dtype="int32"),
    "padding_mask": np.array([[1, 1, 1, 1, 1, 1, 0, 0]], dtype="int32"),
}
logits_2b = gemma_2b.predict(prompt)
```

## KerasHub Numerical Parity & CPU Benchmark (JAX vs ONNX Runtime)

Measured on Linux `x86_64` (`n2-highmem-64`, `onnxruntime 1.32.0`, `jax 0.10.2`, `float32`, CPU):

| Pretrained Model | Parameters | Max `\|JAX - ORT\|` | Mean `\|JAX - ORT\|` | Top-1 / Token Match | JAX Median (ms) | ORT Median (ms) |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| `bert_tiny_en_uncased_sst2` (`BertTextClassifier`, raw strings) | 4,386,178 | `7.153e-07` | `5.364e-07` | `True` | 1063.47 | **61.81** |
| `bert_base_en_uncased` (`BertBackbone`, 12-layer encoder) | 109,482,240 | `3.487e-06` | `2.020e-07` | `True` | 40.05 | 57.22 |
| `hf://ariG23498/tiny-gemma-test` (`GemmaCausalLM`, `.predict` + `.generate`) | 8,342,624 | `4.470e-07` | `5.176e-08` | `True` (exact IDs) | 39.76 | **4.96** |
| `hf://ariG23498/tiny-gemma-2-test` (`GemmaCausalLM`, sliding window + softcap) | 8,473,760 | `5.960e-07` | `7.718e-08` | `True` (exact IDs) | 42.60 | **6.64** |
| `gemma_2b_en` (`GemmaCausalLM`, 2.5B params / ~10 GB `float32`) | 2,506,172,416 | `5.341e-05` | `1.722e-05` | `True` (top-5 match) | 302.00 | 1359.90 |

Reproduce with:

```bash
python benchmarks/verify_kerashub_parity.py --include-gemma-2b
```

## Architecture & Operator Coverage

- **`keras_onnxruntime/src/compiler/` & `compile_generate.py`**: Symbolic `ONNXKerasTensor` graph recorder (`Loop` / `If` subgraphs, `bfloat16` / `float16` auto-fallback, fancy & boolean indexing), ONNX opset 18 dtype/schema guardrails, topological builder (`IR v9`), execution-provider discovery & `keras.device(...)` scoping (`providers.py`), zero-copy external-initializer `onnxruntime.InferenceSession` compiler, and `make_generate_function`.
- **`keras_onnxruntime/src/numpy.py`**: Elementwise arithmetic & trig, Keras dtype promotion, comparisons & logical ops, `where` (1-arg & 3-arg), `nonzero`, `broadcast_arrays`, `slogdet`, `divide_no_nan`, reductions (`sum`, `prod`, `mean`, `var`, `std`, `max`, `min`, `any`, `all`, `argmax`, `argmin`, `cumsum`, `cumprod`), rounding & predicates (`floor`, `ceil`, `round`, `isnan`, `isinf`, `isfinite`), tensor manipulation (`reshape`, `transpose`, `moveaxis`, `squeeze`, `expand_dims`, `concatenate`, `stack`, `split`, `tile`, `repeat`, `pad`, `flip`, `take`, `take_along_axis`, `broadcast_to`, `tril`, `triu`, `eye`, `identity`, `diag`), and contractions (`matmul`, `dot`, `tensordot`, `einsum`).
- **`keras_onnxruntime/src/nn.py`**: 1D/2D/3D `conv`, `depthwise_conv`, `separable_conv`, `conv_transpose`, `max_pool`, `average_pool`, fused & general `layer_normalization`, `rms_normalization`, `batch_normalization`, `moments`, `one_hot`, `dot_product_attention` (MHA, GQA, MQA, causal, masked), `softmax`, `log_softmax`, `gelu`, `silu`/`swish`, `relu`, `relu6`, `elu`, `selu`, `leaky_relu`, `softplus`, `log_sigmoid`, `hard_sigmoid`, `hard_silu`/`hard_swish`, and `squareplus`.
- **`keras_onnxruntime/src/math.py`, `linalg.py`, `image.py`, `rnn.py`, `random.py` & `core.py`**: Spectral ops (`fft`, `fft2`, `ifft2`, `rfft`, `irfft`, `stft`, `istft`), special & segment ops (`erf`, `erfinv`, `lgamma`, `digamma`, `igamma`, `igammac`, `bessel_i0e`, `bessel_i1e`, `rsqrt`, `logsumexp`, `top_k`, `in_top_k`, `extract_sequences`, `segment_sum`, `segment_max`), linear algebra (`qr`, `svd`, `cholesky`, `inv`, `solve`, `solve_triangular`, `lu_factor`, `norm`, `matrix_power`, `pinv`, `slogdet`), full `ops.image` (`resize` with bilinear/nearest/bicubic/lanczos3/lanczos5/area & antialiasing, `affine_transform`, `perspective_transform`, `map_coordinates`, `gaussian_blur`, `elastic_transform`, `crop_images`, `pad_images`, `rgb_to_grayscale`, `rgb_to_hsv`, `hsv_to_rgb`), recurrent loops (`rnn`), symbolic & eager `random.*`, `slice`, `slice_update`, `scatter`, `scatter_update`, `while_loop`, `fori_loop`, `cond`, `switch`, and `Trainer`.

## Running Tests

```bash
# Backend unit & KerasHub parity tests
KERAS_ALLOW_UNOFFICIAL_BACKEND=1 KERAS_BACKEND=onnxruntime pytest tests/

# Full Keras Core test suite (with excluded_tests.txt)
KERAS_ALLOW_UNOFFICIAL_BACKEND=1 KERAS_HOME=$PWD/.github/workflows/config \
  pytest ../keras/keras -n auto --dist loadfile \
  --ignore ../keras/keras/src/applications --ignore ../keras/keras/src/wrappers
```
