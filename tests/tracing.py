"""Helper for testing the traced (ONNX) path of backend ops directly."""

import numpy as np
import onnxruntime as ort

from keras import tree
from keras_onnxruntime.src.compiler import build_model
from keras_onnxruntime.src.compiler import placeholder
from keras_onnxruntime.src.compiler import resolve_providers
from keras_onnxruntime.src.compiler import run_session
from keras_onnxruntime.src.ops.core import convert_to_tensor


def run_graph(inputs, outputs, arrays):
    """Builds the graph from `inputs` to `outputs` and runs it on `arrays`.

    Returns:
        A `(results, model)` tuple: the list of output arrays and the
        `onnx.ModelProto` that produced them.
    """
    model, input_names = build_model(inputs, tree.flatten(outputs))
    session = ort.InferenceSession(
        model.SerializeToString(), providers=resolve_providers()
    )
    return run_session(
        session, input_names, [np.asarray(a) for a in arrays]
    ), model


def run_traced(fn, *arrays):
    """Traces `fn` on placeholders, then runs the graph on `arrays`.

    The first dimension of every placeholder is left unknown, as it is when
    a model is traced for `predict`.

    Returns:
        A `(results, op_types)` tuple: the flat list of output arrays and the
        set of ONNX op types in the graph.
    """
    capped = [convert_to_tensor(a) for a in arrays]
    inputs = [placeholder((None,) + a.shape[1:], a.dtype) for a in capped]
    results, model = run_graph(inputs, fn(*inputs), capped)
    return results, {node.op_type for node in model.graph.node}
