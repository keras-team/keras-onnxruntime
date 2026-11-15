"""ONNX compiler, IR topology, opset-18 dtype guardrails, and Loop/If subgraphs."""

import keras
import ml_dtypes
import numpy as np
import onnx
import pytest
from keras import ops
from keras.src import backend
from keras.src.backend.common.symbolic_scope import in_symbolic_scope

from keras_onnxruntime.src import nn as nn_ops
from keras_onnxruntime.src import numpy as numpy_ops
from keras_onnxruntime.src import ops as backend_ops
from keras_onnxruntime.src import random as random_ops
from keras_onnxruntime.src.compiler import build_model
from keras_onnxruntime.src.compiler import build_session
from keras_onnxruntime.src.compiler import placeholder
from keras_onnxruntime.src.compiler import run_session

from .tracing import run_graph
from .tracing import run_traced


def test_graph_outputs_can_be_inputs_constants_and_duplicates():
    x = placeholder((None, 2), "float32")
    doubled = ops.add(x, x)
    const_arr = np.array([7, 8], "int64")
    outputs = [x, doubled, doubled, const_arr, 2.5, 3]
    feed = np.array([[1.0, 2.0]], "float32")

    results, model = run_graph([x], outputs, [feed])

    onnx.checker.check_model(model, full_check=True)
    assert [o.name for o in model.graph.output] == [
        f"output_{i}" for i in range(6)
    ]
    declared_ranks = [
        len(o.type.tensor_type.shape.dim) for o in model.graph.output
    ]
    assert declared_ranks == [2, 2, 2, 1, 0, 0]
    assert all(
        not dim.HasField("dim_value")
        for o in model.graph.output
        for dim in o.type.tensor_type.shape.dim
    )
    node_names = [node.name for node in model.graph.node]
    assert all(node_names) and len(set(node_names)) == len(node_names)
    expected = [feed, feed * 2, feed * 2, const_arr, np.float32(2.5), np.int32(3)]
    for got, exp in zip(results, expected):
        assert got.dtype == exp.dtype and got.shape == exp.shape
        np.testing.assert_allclose(got, exp, rtol=1e-6, atol=1e-6)


def test_graph_deduplicates_shared_diamond_nodes_and_validates_inputs():
    x = placeholder((None, 2), "float32")
    y = ops.add(x, x)
    z = ops.add(y, y)
    model, _ = build_model([x], [z])
    add_nodes = [n for n in model.graph.node if n.op_type == "Add"]
    assert len(add_nodes) == 2

    stray = placeholder((None, 2), "float32")
    with pytest.raises(ValueError, match="not one of the model inputs"):
        build_model([x], [ops.add(x, stray)])


def test_symbolic_tensor_contract_and_dynamic_shape_queries():
    x = placeholder((None, 3, None), "float32")
    other = placeholder((None, 3, None), "float32")
    assert ops.is_tensor(x)
    with pytest.raises(ValueError, match="cannot be converted"):
        ops.convert_to_numpy(x)
    with pytest.raises(TypeError, match="Python bool"):
        bool(x)

    assert (x == None) is False  # noqa: E711
    assert (x != None) is True  # noqa: E711
    assert None not in (x,)
    assert (x == "not_a_tensor") is False
    assert (x != "not_a_tensor") is True
    assert len({x, other, x}) == 2

    batch, rows, columns = ops.shape(x)
    assert rows == 3
    assert (batch.shape, batch.dtype) == ((), "int64")
    assert ops.shape(placeholder((2, 3), "float32")) == (2, 3)

    for batch_size, width in ((2, 4), (5, 7)):
        feed = np.zeros((batch_size, 3, width), "float32")
        results, _ = run_graph([x], [batch, columns], [feed])
        assert (int(results[0]), int(results[1])) == (batch_size, width)


DTYPES = [
    "bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64",
    "uint64", "float16", "bfloat16", "float32", "float64",
]  # fmt: skip
DTYPE_GUARDRAIL_OPS = {
    "relu": ops.relu,
    "softmax": ops.softmax,
    "add": lambda a: ops.add(a, a),
    "matmul": lambda a: ops.matmul(a, a),
    "einsum": lambda a: ops.einsum("ij,jk->ik", a, a),
    "where": lambda a: ops.where(a == a, a, a),
    "erf": ops.erf,
    "argmax": lambda a: ops.argmax(a, axis=1),
    "cumsum": lambda a: ops.cumsum(a, axis=1),
    "pad": lambda a: ops.pad(a, 1),
    "conv": lambda a: ops.conv(
        ops.expand_dims(a, 0), np.ones((2, 3, 2), dtype=a.dtype)
    ),
}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", DTYPE_GUARDRAIL_OPS)
def test_opset18_dtype_guardrail_never_leaks_to_runtime_error(name, dtype):
    """Unsupported dtypes raise `NotImplementedError` during tracing, never ORT `Fail`."""
    fn = DTYPE_GUARDRAIL_OPS[name]
    raw = np.arange(9).reshape(3, 3) % 3
    a = raw.astype(ml_dtypes.bfloat16 if dtype == "bfloat16" else dtype)
    try:
        traced, _ = run_traced(fn, a)
    except NotImplementedError as error:
        assert "does not support" in str(error)
        return
    eager = np.asarray(fn(a))
    assert traced[0].dtype == eager.dtype
    np.testing.assert_allclose(
        traced[0].astype("float64"),
        eager.astype("float64"),
        rtol=2e-2 if dtype == "bfloat16" else 1e-3,
        atol=2e-2 if dtype == "bfloat16" else 1e-3,
    )


def test_unsupported_traced_dtypes_and_arguments_name_op_and_dtype():
    from keras_onnxruntime.src.compiler import tensor as tracing_mod

    with pytest.raises(NotImplementedError, match="`Relu`.*uint32"):
        ops.relu(placeholder((None, 3), "uint32"))
    with pytest.raises(NotImplementedError, match="`Einsum`.*uint32"):
        ops.einsum(
            "ij,jk->ik",
            placeholder((3, 3), "uint32"),
            placeholder((3, 3), "uint32"),
        )
    with pytest.raises(NotImplementedError, match="`Where`.*uint64"):
        ops.where(
            placeholder((3,), "bool"),
            placeholder((3,), "uint64"),
            placeholder((3,), "uint64"),
        )
    with pytest.raises(NotImplementedError, match="`Conv`.*float64"):
        ops.conv(
            placeholder((None, 4, 3), "float64"),
            np.ones((2, 3, 2), "float64"),
        )
    with pytest.raises(NotImplementedError, match="`OneHot`.*int32"):
        tracing_mod.emit(
            "OneHot",
            [
                placeholder((None,), "int64"),
                tracing_mod.constant(4, "int64"),
                tracing_mod.constant([0, 1], "int32"),
            ],
            placeholder((None, 4), "int32"),
        )

    x = placeholder((None, 3), "float32")
    idx = placeholder((), "int32")
    with pytest.raises(NotImplementedError, match="symbolic `repeats`"):
        numpy_ops.repeat(x, idx, axis=1)
    with pytest.raises(NotImplementedError, match="mode='wrap'"):
        numpy_ops.pad(x, 1, mode="wrap")
    with pytest.raises(NotImplementedError, match="symbolic `num_classes`"):
        nn_ops.one_hot(placeholder((None,), "int32"), idx)
    with pytest.raises(NotImplementedError, match="Symbolic slice step"):
        _ = x[::idx]


@pytest.mark.parametrize(
    "module, mod_name",
    [
        (numpy_ops, "numpy"),
        (nn_ops, "nn"),
        (random_ops, "random"),
        (backend_ops.math, "math"),
        (backend_ops.image, "image"),
        (backend_ops.linalg, "linalg"),
        (backend_ops.core, "core"),
    ],
)
def test_missing_backend_op_raises_not_implemented_and_hides_dunders(
    module, mod_name
):
    assert hasattr(module, "not_a_real_op")
    with pytest.raises(NotImplementedError, match=f"{mod_name}.not_a_real_op"):
        module.not_a_real_op(np.zeros((2, 2), "float32"))
    assert not hasattr(module, "__not_a_real_dunder__")


def test_compute_output_spec_stateless_and_symbolic_scopes():
    counter = keras.Variable(0.0)

    def stateful_fn(x):
        counter.assign_add(1.0)
        return ops.add(x, 1.0), np.ones((2, 5), "int32"), in_symbolic_scope()

    traced, array, symbolic = backend.compute_output_spec(
        stateful_fn, keras.KerasTensor((None, 4))
    )
    assert isinstance(traced, keras.KerasTensor) and traced.shape == (None, 4)
    assert (array.shape, array.dtype) == ((2, 5), "int32")
    assert symbolic is True
    assert counter.numpy() == 0.0

    ortho_spec = backend.compute_output_spec(
        keras.layers.Dense(4, kernel_initializer="orthogonal"),
        keras.KerasTensor((None, 6)),
    )
    assert (ortho_spec.shape, ortho_spec.dtype) == ((None, 4), "float32")


def test_symbolic_loop_and_if_subgraphs_outer_capture_and_shape_relaxation():
    x_ph = placeholder((None, 4), "float32")
    limit_ph = placeholder((), "int32")
    max_it_ph = placeholder((), "int32")
    pred_ph = placeholder((), "bool")

    # >= 1 KB outer weight captured inside Loop body tests root external initializer sharing.
    w_outer = np.linspace(0.1, 0.9, 512, dtype="float32").reshape(4, 128)
    proj_outer = ops.matmul(x_ph, w_outer)[:, :4]

    final_step, final_state = ops.while_loop(
        lambda step, state: step < limit_ph,
        lambda step, state: (
            step + 1,
            {
                "sum": state["sum"] + proj_outer + ops.cast(step, "float32"),
                "bf16": state["bf16"] + ops.cast(0.5, "bfloat16"),
            },
        ),
        [
            ops.convert_to_tensor(0, "int32"),
            {"sum": ops.zeros_like(x_ph), "bf16": ops.cast(x_ph, "bfloat16")},
        ],
        maximum_iterations=max_it_ph,
    )

    _, grown, len_acc = ops.while_loop(
        lambda i, t, s: i < limit_ph,
        lambda i, t, s: (
            i + 1,
            ops.concatenate([t, x_ph[:, :1]], axis=1),
            s + ops.cast(ops.shape(t)[1], "int32"),
        ),
        (
            ops.convert_to_tensor(0, "int32"),
            x_ph[:, :1],
            ops.convert_to_tensor(0, "int32"),
        ),
    )
    assert grown.shape == (None, None)

    branched = ops.cond(
        pred_ph,
        lambda: (final_state["sum"][:, :2], ops.convert_to_tensor(5, "int32")),
        lambda: (final_state["sum"], ops.convert_to_tensor(2.5, "float32")),
    )
    assert branched[0].shape == (None, None) and branched[1].dtype == "float32"

    sess, in_names = build_session(
        [x_ph, limit_ph, max_it_ph, pred_ph],
        [
            final_step,
            final_state["sum"],
            final_state["bf16"],
            grown,
            len_acc,
            branched[0],
            branched[1],
        ],
    )
    x_np = np.array([[1.0, 2.0, 0.5, -1.0], [0.5, -0.5, 1.5, 2.0]], "float32")
    p_np = (x_np @ w_outer)[:, :4]

    st, s_val, bf_val, gr_val, la_val, br0, br1 = run_session(
        sess, in_names, [x_np, np.int32(3), np.int32(10), np.bool_(True)]
    )
    assert int(st) == 3 and int(la_val) == 6
    np.testing.assert_allclose(s_val, 3.0 * p_np + 3.0, rtol=1e-5, atol=1e-5)
    assert bf_val.dtype == ml_dtypes.bfloat16
    np.testing.assert_allclose(
        bf_val.astype("float32"), x_np + 1.5, rtol=2e-2, atol=2e-2
    )
    assert gr_val.shape == (2, 4) and br0.shape == (2, 2)
    assert float(br1) == 5.0
