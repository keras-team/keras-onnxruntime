## Description

This PR implements **Phase 5: The Graph Compiler (Proof-of-Concept)**.

It overrides the `Trainer` class inside `keras_onnxruntime/src/trainer.py` to intercept Keras's `predict()` calls. Instead of evaluating layers eagerly, it parses the Keras layers (currently focusing on `Dense` architectures), translates the layer weights and activations into an `onnx.ModelProto`, compiles the graph, and completely hands off execution to `onnxruntime.InferenceSession`. 

This proves end-to-end viability for Keras Models to be executed directly via the ONNX Runtime! It introduces a basic `tests/test_model.py` that verifies `model.predict()` evaluates cleanly and successfully runs through the generated `ort` session.
