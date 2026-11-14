## Description

This PR implements the beginning of Phase 3 for the `keras-onnxruntime` backend: **Neural Network Ops**.

It implements basic neural network activation functions inside `keras_onnxruntime/src/nn.py` using numpy (and scipy for gelu) as eager-mode fallbacks:
- `relu`
- `sigmoid`
- `softmax`
- `gelu`

It also adds the `scipy` dependency to `pyproject.toml` to support the calculation of the Error Function (`erf`) inside the exact `gelu` mathematical formulation expected by Keras, and it introduces unit tests for these activations in `tests/test_nn.py`.
