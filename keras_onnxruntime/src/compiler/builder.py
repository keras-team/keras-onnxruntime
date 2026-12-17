"""Turns traced `ONNXKerasTensor` outputs into an ONNX Runtime session."""

import ctypes

import numpy as np
from onnx import StringStringEntryProto
from onnx import TensorProto
from onnx import helper
from onnx import numpy_helper

from keras.src.backend.common import standardize_dtype
from keras_onnxruntime.src.compiler.providers import effective_ort_providers
from keras_onnxruntime.src.compiler.providers import require_onnxruntime
from keras_onnxruntime.src.compiler.providers import resolve_providers
from keras_onnxruntime.src.compiler.tracing import SubgraphSpec
from keras_onnxruntime.src.compiler.tracing import constant
from keras_onnxruntime.src.compiler.tracing import is_symbolic
from keras_onnxruntime.src.compiler.tracing import to_onnx_dtype

OPSET_VERSION = 18
IR_VERSION = 9
# Constants below 1 KB (shapes, axes, slice bounds, pads, scalars) stay inline
# so ONNX shape inference and constant folding can read them statically; larger
# weight tensors are bound zero-copy in memory via SessionOptions.
_EXTERNALIZE_MIN_BYTES = 1024


def _sorted_nodes(outputs, min_uid=0):
    """Topological order of the `uid >= min_uid` nodes reachable from `outputs`.

    Iterative, since a deep model would overflow a recursive walk.
    """
    ordered = []
    done = set()
    stack = [
        (t.node, False)
        for t in outputs
        if t.node is not None and t.node.uid >= min_uid
    ]
    while stack:
        node, inputs_done = stack.pop()
        if id(node) in done:
            continue
        if inputs_done:
            done.add(id(node))
            ordered.append(node)
            continue
        stack.append((node, True))
        for x in (*node.inputs, *node.outer_deps):
            if (
                x is not None
                and is_symbolic(x)
                and x.node is not None
                and x.node.uid >= min_uid
            ):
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
    const_names = {}
    initializers = []
    ext_names = []
    ext_arrays = []

    def register_const(x):
        arr = np.asarray(x)
        key = id(x)
        if key in const_names:
            return const_names[key]
        const_name = f"const_{len(initializers)}"
        const_names[key] = const_name
        if (
            externalize_min_bytes is not None
            and arr.nbytes >= externalize_min_bytes
        ):
            initializers.append(_external_tensor_proto(arr, const_name))
            ext_names.append(const_name)
            ext_arrays.append(
                arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
            )
        else:
            initializers.append(numpy_helper.from_array(arr, name=const_name))
        return const_name

    def compile_graph(
        graph_name,
        g_inputs,
        g_outputs,
        outer_tensor_names,
        min_uid=0,
        prefix="",
    ):
        tensor_names = dict(outer_tensor_names)

        def name_of(x):
            key = id(x)
            if key in tensor_names:
                return tensor_names[key]
            if is_symbolic(x):
                raise ValueError(
                    "The traced graph depends on a symbolic tensor that is not "
                    f"one of the model inputs: {x}."
                )
            return register_const(x)

        in_names = []
        graph_inputs = []
        for i, tensor in enumerate(g_inputs):
            in_name = f"{prefix}input_{i}"
            tensor_names[id(tensor)] = in_name
            in_names.append(in_name)
            graph_inputs.append(
                helper.make_tensor_value_info(
                    in_name, to_onnx_dtype(tensor.dtype), list(tensor.shape)
                )
            )

        resolved_outputs = [
            x if is_symbolic(x) else _constant_output(x) for x in g_outputs
        ]

        onnx_nodes = []
        sorted_nodes = _sorted_nodes(
            [x for x in resolved_outputs if is_symbolic(x)], min_uid=min_uid
        )
        for i, node in enumerate(sorted_nodes):
            input_names_of_node = [
                "" if x is None else name_of(x) for x in node.inputs
            ]
            output_names = []
            for tensor in node.outputs:
                t_name = f"{prefix}t_{i}_{tensor.index}"
                tensor_names[id(tensor)] = t_name
                output_names.append(t_name)
            resolved_attrs = {}
            for k, v in node.attrs.items():
                if isinstance(v, SubgraphSpec):
                    sub_graph, _ = compile_graph(
                        v.name,
                        v.inputs,
                        v.outputs,
                        tensor_names,
                        min_uid=v.start_uid,
                        prefix=f"{prefix}{v.name}_{i}_{k}_",
                    )
                    resolved_attrs[k] = sub_graph
                else:
                    resolved_attrs[k] = v
            onnx_nodes.append(
                helper.make_node(
                    node.op_type,
                    input_names_of_node,
                    output_names,
                    name=f"{prefix}{node.op_type}_{i}",
                    **resolved_attrs,
                )
            )

        graph_outputs = []
        for i, tensor in enumerate(resolved_outputs):
            out_name = f"{prefix}output_{i}"
            onnx_nodes.append(
                helper.make_node(
                    "Identity",
                    [name_of(tensor)],
                    [out_name],
                    name=f"{prefix}Identity_{out_name}",
                )
            )
            graph_outputs.append(
                helper.make_tensor_value_info(
                    out_name,
                    to_onnx_dtype(tensor.dtype),
                    list(tensor.shape)
                    if prefix
                    else [None] * len(tensor.shape),
                )
            )

        graph_inits = initializers if prefix == "" else []
        graph = helper.make_graph(
            onnx_nodes,
            graph_name,
            graph_inputs,
            graph_outputs,
            graph_inits,
        )
        return graph, in_names

    graph, input_names = compile_graph(
        "keras_onnx_model", inputs, outputs, {}, min_uid=0, prefix=""
    )
    model = helper.make_model(
        graph,
        producer_name="keras-onnxruntime",
        opset_imports=[helper.make_opsetid("", OPSET_VERSION)],
    )
    model.ir_version = IR_VERSION
    return model, input_names, ext_names, ext_arrays


def _to_ort_value(arr):
    ort = require_onnxruntime()
    contig = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
    if standardize_dtype(contig.dtype) == "bfloat16":
        return contig, ort.OrtValue.ortvalue_from_numpy_with_onnx_type(
            contig.view(np.uint16), TensorProto.BFLOAT16
        )
    return contig, ort.OrtValue.ortvalue_from_numpy(contig)


def _from_ort_value(ov):
    if ov.data_type() != "tensor(bfloat16)":
        return ov.numpy()
    import ml_dtypes

    shape = tuple(ov.shape())
    n_elem = int(np.prod(shape)) if shape else 1
    if n_elem == 0:
        return np.empty(shape, dtype=ml_dtypes.bfloat16)
    buf = (ctypes.c_uint16 * n_elem).from_address(ov.data_ptr())
    return np.frombuffer(buf, dtype=ml_dtypes.bfloat16).reshape(shape).copy()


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


def build_session(inputs, outputs, providers=None):
    """Builds an `onnxruntime.InferenceSession` for the traced graph.

    Weight tensors of at least 1 KB are bound zero-copy in memory through
    `SessionOptions.add_external_initializers`, bypassing Protocol Buffers'
    2 GB serialization limit without writing temporary files to disk.

    Args:
        inputs: Flat list of placeholder `ONNXKerasTensor`s.
        outputs: Flat list of traced tensors or constants.
        providers: Optional sequence of execution provider names or
            `(name, options_dict)` tuples. Defaults to `resolve_providers()`.

    Returns:
        A `(session, input_names)` tuple.
    """
    model, input_names, ext_names, ext_arrays = _build_model(
        inputs, outputs, externalize_min_bytes=_EXTERNALIZE_MIN_BYTES
    )
    ort = require_onnxruntime()
    resolved_providers = resolve_providers(providers)
    sess_options = ort.SessionOptions()
    ext_pairs = [_to_ort_value(arr) for arr in ext_arrays]
    ext_backing = [p[0] for p in ext_pairs]
    ext_ort_values = [p[1] for p in ext_pairs]
    if ext_names:
        sess_options.add_external_initializers(ext_names, ext_ort_values)
    model_bytes = model.SerializeToString()
    session = ort.InferenceSession(
        model_bytes,
        sess_options=sess_options,
        providers=effective_ort_providers(resolved_providers),
    )
    # Keep backing NumPy arrays and OrtValue handles alive for the session's
    # lifetime since OrtValue shares the raw memory buffer.
    session._external_buffers = (ext_backing, ext_ort_values)
    session._external_names = ext_names
    session._kort_model_bytes = model_bytes
    session._requested_providers = resolved_providers
    session._active_providers = tuple(session.get_providers())
    sess_outs = session.get_outputs()
    session._output_names = [o.name for o in sess_outs]
    session._has_bf16_output = any(
        o.type == "tensor(bfloat16)" for o in sess_outs
    )
    return session, input_names


def _session_model_bytes(session):
    data = getattr(session, "_kort_model_bytes", None)
    if data is not None:
        return data
    data = getattr(session, "_model_bytes", None)
    return data if isinstance(data, (bytes, bytearray)) else None


def _cpu_zero_batch_session(session, model_bytes):
    cpu_sess = getattr(session, "_cpu_zero_session", None)
    if cpu_sess is not None:
        return cpu_sess
    ort = require_onnxruntime()
    sess_options = ort.SessionOptions()
    ext_names = getattr(session, "_external_names", ())
    ext_buffers = getattr(session, "_external_buffers", None)
    if ext_names and ext_buffers is not None:
        sess_options.add_external_initializers(ext_names, ext_buffers[1])
    cpu_sess = ort.InferenceSession(
        model_bytes,
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )
    if ext_buffers is not None:
        cpu_sess._external_buffers = ext_buffers
    sess_outs = cpu_sess.get_outputs()
    cpu_sess._output_names = getattr(
        session, "_output_names", [o.name for o in sess_outs]
    )
    cpu_sess._has_bf16_output = getattr(
        session,
        "_has_bf16_output",
        any(o.type == "tensor(bfloat16)" for o in sess_outs),
    )
    session._cpu_zero_session = cpu_sess
    return cpu_sess


def run_session(session, input_names, arrays):
    """Executes `session` on `arrays`, handling `bfloat16` `OrtValue` I/O."""
    np_arrays = [np.asarray(a) for a in arrays]
    target_session = session
    if any(a.size == 0 for a in np_arrays):
        active_eps = getattr(session, "_active_providers", None)
        if active_eps is None:
            active_eps = tuple(session.get_providers())
            session._active_providers = active_eps
        if "CoreMLExecutionProvider" in active_eps:
            model_bytes = _session_model_bytes(session)
            if model_bytes is not None:
                target_session = _cpu_zero_batch_session(session, model_bytes)
    has_bf16_out = getattr(target_session, "_has_bf16_output", None)
    if has_bf16_out is None:
        has_bf16_out = any(
            o.type == "tensor(bfloat16)" for o in target_session.get_outputs()
        )
        target_session._has_bf16_output = has_bf16_out
    if not has_bf16_out and not any(
        standardize_dtype(a.dtype) == "bfloat16" for a in np_arrays
    ):
        return target_session.run(None, dict(zip(input_names, np_arrays)))
    pairs = [_to_ort_value(a) for a in np_arrays]
    keep_alive = [p[0] for p in pairs]
    feed = {name: p[1] for name, p in zip(input_names, pairs)}
    out_names = getattr(
        target_session,
        "_output_names",
        [o.name for o in target_session.get_outputs()],
    )
    ort_outs = target_session.run_with_ort_values(out_names, feed)
    del keep_alive
    return [_from_ort_value(ov) for ov in ort_outs]
