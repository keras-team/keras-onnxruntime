"""Turns traced `ONNXKerasTensor` outputs into an ONNX Runtime session."""

import onnxruntime as ort
from keras.src.backend.common import standardize_dtype
from onnx import helper
from onnx import numpy_helper

from .tensor import constant
from .tensor import is_symbolic
from .tensor import to_onnx_dtype

OPSET_VERSION = 18
IR_VERSION = 9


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
    names = {}
    initializers = []

    def name_of(x):
        key = id(x)
        if key in names:
            return names[key]
        if is_symbolic(x):
            raise ValueError(
                "The traced graph depends on a symbolic tensor that is not "
                f"one of the model inputs: {x}."
            )
        names[key] = f"const_{len(initializers)}"
        initializers.append(numpy_helper.from_array(x, name=names[key]))
        return names[key]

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
    for i, node in enumerate(_sorted_nodes([x for x in outputs if is_symbolic(x)])):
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
        onnx_nodes, "keras_onnx_model", graph_inputs, graph_outputs, initializers
    )
    model = helper.make_model(
        graph,
        producer_name="keras-onnxruntime",
        opset_imports=[helper.make_opsetid("", OPSET_VERSION)],
    )
    model.ir_version = IR_VERSION
    return model, input_names


def build_session(inputs, outputs):
    """Builds an `onnxruntime.InferenceSession` for the traced graph.

    Returns:
        A `(session, input_names)` tuple.
    """
    model, input_names = build_model(inputs, outputs)
    return ort.InferenceSession(model.SerializeToString()), input_names
