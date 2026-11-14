# keras-onnxruntime

An unofficial ONNX Runtime pluggable backend for Keras 3.

## Installation

```bash
pip install -e .
```

## Usage

```python
import os
os.environ["KERAS_ALLOW_UNOFFICIAL_BACKEND"] = "1"
os.environ["KERAS_BACKEND"] = "onnxruntime"

import keras
```
