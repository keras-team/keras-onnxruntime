# Keras ONNX Runtime Backend: End-to-End Implementation Plan

This document outlines the complete architectural vision and implementation strategy for building `keras_onnxruntime`, a fully compliant pluggable backend for Keras 3.

## 1. Architectural Overview

Keras 3 requires a backend to provide an eager-execution style Python API for over 100 mathematical and neural network operations. It also handles state (Variables), contexts, and optionally gradients and JIT compilation.

Since ONNX Runtime (ORT) is fundamentally a graph-execution engine rather than an eager tensor manipulation library (like PyTorch or JAX), we have a unique architectural challenge. We will solve this with a dual-mode approach:

*   **Eager Mode (Fallback/Debug):** For line-by-line Python execution, we can back our operations with `numpy` arrays (or lightweight single-node ORT InferenceSessions) to satisfy the Keras eager API requirements.
*   **Graph/JIT Mode (Performance):** The true power of ONNX comes from executing a full computational graph. We will implement a custom `@jit` or trace compilation mechanism. When a Keras model is executed, we will trace the Keras Symbolic Tensors, build an `onnx.ModelProto`, and execute the entire model at once using a single `onnxruntime.InferenceSession`. 

### Capabilities Flags
Our `__init__.py` will initially declare:
*   `SUPPORTS_GRADIENT = False` (Focus on inference first. ONNX Runtime Training can be integrated later).
*   `SUPPORTS_COMPLEX_DTYPES = False` (ONNX support for complex numbers is limited).
*   `SUPPORTS_RAGGED_TENSORS = False`
*   `IS_THREAD_SAFE = True` (ORT Sessions can be thread-safe).

---

## 2. Complete Repository Structure

The complete repository will mirror the Keras 3 backend structure:

```text
keras-onnxruntime/
├── pyproject.toml
├── README.md
├── IMPLEMENTATION_PLAN.md
├── tests/                           # Unit tests verifying Keras API compliance
└── keras_onnxruntime/
    ├── __init__.py                  # Exposes all required modules and capability flags
    ├── core.py                      # Tensor conversion (convert_to_tensor, convert_to_numpy)
    ├── variable.py                  # keras_onnxruntime.Variable implementation
    ├── name_scope.py                # name_scope and device_scope context managers
    ├── compiler.py                  # ONNX graph builder and ORT InferenceSession wrapper
    ├── numpy.py                     # Keras NumPy API (add, matmul, reshape, etc.)
    ├── nn.py                        # Keras NN API (conv2d, relu, softmax, pool)
    ├── random.py                    # RNG generators (stateless random ops)
    └── distribution_lib.py          # Distribution strategy stubs (if any)
```

---

## 3. Step-by-Step Implementation Phases

### Phase 1: Core Infrastructure and Variables
Before we compute anything, we need to handle data.
1.  **`core.py`:** Implement `convert_to_tensor(x, dtype)` and `convert_to_numpy(x)`. Since we need an eager representation, our backing tensor format can simply be `numpy.ndarray` for the eager path.
2.  **`variable.py`:** Implement the `Variable` class. It must hold a mutable value (numpy array) and support `.assign()`, `.assign_add()`, and `.assign_sub()`.
3.  **`name_scope` & `device_scope`:** Implement basic context managers. We can track the current scope in a thread-local stack, which will be useful for naming ONNX nodes during graph tracing.

### Phase 2: Essential Math & Numpy Ops (`numpy.py`)
Keras relies on `backend.numpy` for fundamental math.
1.  **Basic Math:** `add`, `subtract`, `multiply`, `divide`, `log`, `exp`. 
2.  **Reduction Ops:** `sum`, `mean`, `max`, `min`.
3.  **Shape Ops:** `reshape`, `transpose`, `expand_dims`, `squeeze`.
4.  **Matrix Ops:** `matmul`.

*Implementation detail:* For eager execution, these can literally wrap NumPy or `onnxruntime` C++ eager bindings. But crucially, these functions must check if the input is a **Keras Symbolic Tensor**. If it is symbolic, they must emit an ONNX Node into the current trace context instead of computing eagerly.

### Phase 3: Neural Network Ops (`nn.py`)
This is where the deep learning happens.
1.  **Activations:** `relu`, `gelu`, `softmax`, `sigmoid`.
2.  **Convolutions:** `conv1d`, `conv2d`, `conv3d`, `depthwise_conv2d`. (Mapping Keras padding/strides to ONNX `Conv` node parameters).
3.  **Pooling:** `max_pool2d`, `average_pool2d`.
4.  **Normalization:** `batch_normalization`, `layer_normalization`.

### Phase 4: Random Ops (`random.py`)
Keras uses stateless random operations.
1.  Implement `random.SeedGenerator`.
2.  Implement `random.normal`, `random.uniform`, `random.dropout`.
*Note:* ONNX provides `RandomNormal` and `RandomUniform` nodes.

### Phase 5: The Graph Compiler (The "Secret Sauce")
To make the backend actually useful and fast, we need graph tracing.
1.  Create a mechanism where calling a Keras Model triggers a trace.
2.  When traced, our ops in `numpy.py` and `nn.py` generate `onnx.helper.make_node(...)`.
3.  Collect all nodes, inputs, and outputs to generate an `onnx.ModelProto`.
4.  Feed the `ModelProto` to `onnxruntime.InferenceSession`.
5.  Return a callable that takes numpy arrays, feeds them to the session, and returns the ORT outputs.

### Phase 6: Testing and CI
1.  Write a robust test suite in `tests/` that instantiates common Keras models (like a simple Sequential dense network, and a ConvNet).
2.  Assert that `model.predict(x)` using `keras_onnxruntime` returns the exact same numerical results as `keras_tensorflow` or `keras_numpy`.

---

## 4. End-to-End Walkthrough of a Model Call

Let's trace what happens when a user runs `model(inputs)` with our completed backend:

1.  **User defines a Model:** `model = keras.Sequential([keras.layers.Dense(10)])`
2.  **Weights Initialization:** Keras calls `backend.Variable(...)`. Our backend creates a mutable numpy array wrapper.
3.  **Execution (Graph Mode):**
    *   The user calls `model(x)`. 
    *   Our JIT compiler intercepts this and passes dummy *Symbolic Tensors* through the network.
    *   The `Dense` layer calls `backend.numpy.matmul(x, w)`. 
    *   Our `matmul` function sees the inputs are symbolic, so it writes an `onnx.NodeProto` for `MatMul` into the active graph scope.
    *   Once the trace finishes, we build the ONNX Graph (`onnx.helper.make_graph`).
    *   We instantiate an `ort.InferenceSession(graph.SerializeToString())`.
    *   We run the session with the real data `x`, and return the numpy array result to the user!

## 5. The Path to KerasHub Model Support

To reach the ultimate goal of running any state-of-the-art model from KerasHub (like Llama 3, Gemma, or Whisper), the backend must systematically implement the remaining Keras operations. This is broken down into logical phases for future work:

### Phase 7: Core Tensor and Shape Manipulations
Models rely heavily on reshaping, splitting, and concatenating tensors to route data through attention heads.
*   **Eager Ops:** `concatenate`, `stack`, `split`, `slice`, `squeeze`, `expand_dims`, `tile`, `repeat`, `cast`.
*   **ONNX Builders:** `Concat`, `Split`, `Slice`, `Squeeze`, `Unsqueeze`, `Tile`, `Cast`.

### Phase 8: Advanced Mathematical Operations
*   **Eager Ops:** `dot`, `tensordot`, `einsum`, `clip`, `abs`, `sign`, `top_k`, and broadcasted arithmetic.
*   **ONNX Builders:** `Einsum` (or decomposed into MatMul/Transpose operations), `Clip`, `Abs`, `Sign`, `TopK`.

### Phase 9: Core Neural Network Layers (CNNs)
*   **Eager Ops:** `conv1d`, `conv2d`, `conv3d`, `depthwise_conv2d`, `separable_conv2d`, `conv2d_transpose`, `max_pool2d`, `average_pool2d`.
*   **ONNX Builders:** `Conv`, `ConvTranspose`, `MaxPool`, `AveragePool`. 
*   *Critical Challenge:* Translating Keras's dynamic `padding="same"` or `"valid"` string arguments into exact integer padding arrays for ONNX nodes.

### Phase 10: Normalization and Embedding (LLM Prerequisites)
Large Language Models heavily depend on embeddings and normalizations.
*   **Eager Ops:** `layer_normalization`, `batch_normalization`, `embedding`, `one_hot`.
*   **ONNX Builders:** `LayerNormalization`, `BatchNormalization`, `Gather` (for embeddings).

### Phase 11: KerasHub Model Validation (The Milestone)
Once Phases 7-10 are complete, the backend will have the vocabulary required to trace massive architectures.
1.  Write integration tests in `tests/test_kerashub.py`.
2.  Instantiate `keras_hub.models.BertClassifier` and `keras_hub.models.GemmaCausalLM` using `keras_onnxruntime`.
3.  Execute `.predict()` and verify output numerical parity (using `np.allclose`) against the `tensorflow` backend.
4.  Resolve any missing operation fallbacks discovered during the execution trace of these models.
