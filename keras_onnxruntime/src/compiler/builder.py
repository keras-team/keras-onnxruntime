"""Turns traced `ONNXKerasTensor` outputs into an ONNX Runtime session."""

import numpy as np
import onnxruntime as ort
from keras.src.backend.common import standardize_dtype
from onnx import StringStringEntryProto
from onnx import TensorProto
from onnx import helper
from onnx import numpy_helper

from .tensor import constant
from .tensor import is_symbolic
from .tensor import to_onnx_dtype

OPSET_VERSION = 18
IR_VERSION = 9
# Constants below 1 KB (shapes, axes, slice bounds, pads, scalars) stay inline
# so ONNX shape inference and constant folding can read them statically; larger
# weight tensors are bound zero-copy in memory via SessionOptions.
_EXTERNALIZE_MIN_BYTES = 1024


def _sorted_nodes(outputs):
    """Nodes reachable from `outputs`, each after the nodes it depends on.

    Iterative, since a deep model would overflow a recursive walk.
    """
    ordered = []
    done = set()
    stack = [(t.node, False) for t in outputs if t.node is not None]
    while stack:
        node, inputs_done = stack.pop()
        if id(node) in done:
            continue
        if inputs_done:
            done.add(id(node))
            ordered.append(node)
            continue
        stack.append((node, True))
        for x in node.inputs:
            if x is not None and is_symbolic(x) and x.node is not None:
                stack.append((x.node, False))
    return ordered


def _constant_output(x):
    """A model output that is a plain value instead of a traced tensor.

    Python scalars take the Keras default dtype for their type (float32,
    int32) instead of NumPy's 64-bit defaults.
    """
    if isinstance(x, (bool, int, float)):
        return constant(x, standardize_dtype(type(x)))
    return constant(x, None)


def _external_tensor_proto(array, name):
    """Builds a metadata-only `TensorProto` backed by an in-memory buffer."""
    tensor = TensorProto(
        name=name,
        data_type=to_onnx_dtype(array.dtype),
        dims=list(array.shape),
        data_location=TensorProto.EXTERNAL,
    )
    tensor.external_data.append(
        StringStringEntryProto(
            key="location", value="in_memory_external_weights"
        )
    )
    return tensor


def _build_model(inputs, outputs, externalize_min_bytes=None):
    """Builds an `onnx.ModelProto` and optional external weight bindings."""
    names = {}
    initializers = []
    ext_names = []
    ext_arrays = []

    def name_of(x):
        key = id(x)
        if key in names:
            return names[key]
        if is_symbolic(x):
            raise ValueError(
                "The traced graph depends on a symbolic tensor that is not "
                f"one of the model inputs: {x}."
            )
        const_name = f"const_{len(initializers)}"
        names[key] = const_name
        if (
            externalize_min_bytes is not None
            and x.nbytes >= externalize_min_bytes
        ):
            initializers.append(_external_tensor_proto(x, const_name))
            ext_names.append(const_name)
            ext_arrays.append(x if x.flags.c_contiguous else np.ascontiguousarray(x))
        else:
            initializers.append(numpy_helper.from_array(x, name=const_name))
        return const_name

    input_names = []
    graph_inputs = []
    for i, tensor in enumerate(inputs):
        names[id(tensor)] = f"input_{i}"
        input_names.append(names[id(tensor)])
        graph_inputs.append(
            helper.make_tensor_value_info(
                names[id(tensor)], to_onnx_dtype(tensor.dtype), tensor.shape
            )
        )

    outputs = [x if is_symbolic(x) else _constant_output(x) for x in outputs]

    onnx_nodes = []
    sorted_nodes = _sorted_nodes([x for x in outputs if is_symbolic(x)])
    for i, node in enumerate(sorted_nodes):
        input_names_of_node = [
            "" if x is None else name_of(x) for x in node.inputs
        ]
        output_names = []
        for tensor in node.outputs:
            names[id(tensor)] = f"t_{i}_{tensor.index}"
            output_names.append(names[id(tensor)])
        onnx_nodes.append(
            helper.make_node(
                node.op_type,
                input_names_of_node,
                output_names,
                name=f"{node.op_type}_{i}",
                **node.attrs,
            )
        )

    # Each output goes through an `Identity` so that an input or a constant
    # returned as is, or the same tensor returned twice, still gets its own
    # uniquely named graph output.
    graph_outputs = []
    for i, tensor in enumerate(outputs):
        name = f"output_{i}"
        onnx_nodes.append(
            helper.make_node(
                "Identity", [name_of(tensor)], [name], name=f"Identity_{name}"
            )
        )
        # Only the rank is declared: the traced dimensions are an estimate,
        # so no sizes are promised for the outputs.
        graph_outputs.append(
            helper.make_tensor_value_info(
                name, to_onnx_dtype(tensor.dtype), [None] * len(tensor.shape)
            )
        )

    graph = helper.make_graph(
        onnx_nodes,
        "keras_onnx_model",
        graph_inputs,
        graph_outputs,
        initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="keras-onnxruntime",
        opset_imports=[helper.make_opsetid("", OPSET_VERSION)],
    )
    model.ir_version = IR_VERSION
    return model, input_names, ext_names, ext_arrays


def build_model(inputs, outputs):
    """Builds an `onnx.ModelProto` computing `outputs` from `inputs`.

    Args:
        inputs: Flat list of placeholder `ONNXKerasTensor`s.
        outputs: Flat list of traced tensors. NumPy values are allowed and
            become constant outputs.

    Returns:
        A `(model, input_names)` tuple. `input_names[i]` is the feed name for
        `inputs[i]`.
    """
    model, input_names, _, _ = _build_model(inputs, outputs)
    return model, input_names


def build_session(inputs, outputs):
    """Builds an `onnxruntime.InferenceSession` for the traced graph.

    Weight tensors of at least 1 KB are bound zero-copy in memory through
    `SessionOptions.add_external_initializers`, bypassing Protocol Buffers'
    2 GB serialization limit without writing temporary files to disk.

    Returns:
        A `(session, input_names)` tuple.
    """
    model, input_names, ext_names, ext_arrays = _build_model(
        inputs, outputs, externalize_min_bytes=_EXTERNALIZE_MIN_BYTES
    )
    sess_options = ort.SessionOptions()
    ext_ort_values = [
        ort.OrtValue.ortvalue_from_numpy(arr) for arr in ext_arrays
    ]
    if ext_names:
        sess_options.add_external_initializers(ext_names, ext_ort_values)
    session = ort.InferenceSession(
        model.SerializeToString(), sess_options=sess_options
    )
    # Keep backing NumPy arrays and OrtValue handles alive for the session's
    # lifetime since `ortvalue_from_numpy` shares the raw memory buffer.
    session._external_buffers = (ext_arrays, ext_ort_values)
    return session, input_names
