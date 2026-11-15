"""Op-level tracing: every op must give the NumPy answer on both paths."""

import keras
import numpy as np
import onnx
import pytest
import scipy.special
from keras import ops
from keras import tree
from keras.src import backend
from keras.src.backend.common.symbolic_scope import in_symbolic_scope

from keras_onnxruntime.src import nn as nn_ops
from keras_onnxruntime.src import numpy as numpy_ops
from keras_onnxruntime.src import ops as backend_ops
from keras_onnxruntime.src import random as random_ops
from keras_onnxruntime.src.compiler import build_model
from keras_onnxruntime.src.compiler import placeholder

from .tracing import run_graph
from .tracing import run_traced

X = np.arange(24, dtype="float32").reshape(2, 3, 4)
Y = X[::-1] * 0.5 + 1.0
INTS = np.arange(24, dtype="int32").reshape(2, 3, 4)
THIN = np.arange(8, dtype="float32").reshape(2, 1, 4)
SIGNED = np.linspace(-3.0, 3.0, 24, dtype="float32").reshape(2, 3, 4)
POSITIVE = X + 1.0


def assert_same(actual, expected):
    actual, expected = tree.flatten(actual), tree.flatten(expected)
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert a.dtype == e.dtype
        assert a.shape == e.shape
        np.testing.assert_allclose(a, e, rtol=1e-6, atol=1e-6)


# name: (keras function, NumPy reference, inputs, ONNX op the graph must use)
PHASE_7_CASES = {
    "concatenate_first_axis": (
        lambda a, b: ops.concatenate([a, b], axis=0),
        lambda a, b: np.concatenate([a, b], axis=0),
        (X, Y),
        "Concat",
    ),
    "concatenate_last_axis": (
        lambda a, b: ops.concatenate([a, b], axis=-1),
        lambda a, b: np.concatenate([a, b], axis=-1),
        (X, Y),
        "Concat",
    ),
    "concatenate_promotes_int_with_float": (
        lambda a, b: ops.concatenate([a, b], axis=1),
        lambda a, b: np.concatenate([a.astype("float32"), b], axis=1),
        (INTS, X),
        "Concat",
    ),
    "concatenate_with_constant": (
        lambda a: ops.concatenate([a, Y], axis=2),
        lambda a: np.concatenate([a, Y], axis=2),
        (X,),
        "Concat",
    ),
    "concatenate_keeps_int64": (
        lambda a, b: ops.concatenate([a, b], axis=0),
        lambda a, b: np.concatenate([a, b], axis=0),
        (INTS.astype("int64"), INTS.astype("int64")),
        "Concat",
    ),
    "stack_first_axis": (
        lambda a, b: ops.stack([a, b], axis=0),
        lambda a, b: np.stack([a, b], axis=0),
        (X, Y),
        "Unsqueeze",
    ),
    "stack_middle_axis": (
        lambda a, b: ops.stack([a, b], axis=2),
        lambda a, b: np.stack([a, b], axis=2),
        (X, Y),
        "Unsqueeze",
    ),
    "stack_last_axis": (
        lambda a, b: ops.stack([a, b], axis=-1),
        lambda a, b: np.stack([a, b], axis=-1),
        (X, Y),
        "Unsqueeze",
    ),
    "split_equal_sections": (
        lambda a: ops.split(a, 2, axis=2),
        lambda a: np.split(a, 2, axis=2),
        (X,),
        "Split",
    ),
    "split_equal_sections_unknown_dim": (
        lambda a: ops.split(a, 2, axis=0),
        lambda a: np.split(a, 2, axis=0),
        (X,),
        "Split",
    ),
    "split_at_indices": (
        lambda a: ops.split(a, [1, 3], axis=2),
        lambda a: np.split(a, [1, 3], axis=2),
        (X,),
        "Slice",
    ),
    "split_at_indices_negative_axis": (
        lambda a: ops.split(a, [2], axis=-2),
        lambda a: np.split(a, [2], axis=-2),
        (X,),
        "Slice",
    ),
    "slice_fixed_sizes": (
        lambda a: ops.slice(a, [0, 1, 1], [2, 2, 3]),
        lambda a: a[0:2, 1:3, 1:4],
        (X,),
        "Slice",
    ),
    "slice_to_end": (
        lambda a: ops.slice(a, [1, 0, 2], [-1, 3, -1]),
        lambda a: a[1:, 0:3, 2:],
        (X,),
        "Slice",
    ),
    "squeeze_one_axis": (
        lambda a: ops.squeeze(a, axis=1),
        lambda a: np.squeeze(a, axis=1),
        (THIN.reshape(2, 1, 1, 4),),
        "Squeeze",
    ),
    "squeeze_all_axes": (
        lambda a: ops.squeeze(a),
        lambda a: np.squeeze(a),
        (THIN,),
        "Squeeze",
    ),
    "squeeze_no_axes": (
        lambda a: ops.squeeze(a, axis=()),
        lambda a: np.squeeze(a, axis=()),
        (THIN,),
        "Identity",
    ),
    "expand_dims_middle": (
        lambda a: ops.expand_dims(a, axis=1),
        lambda a: np.expand_dims(a, axis=1),
        (X,),
        "Unsqueeze",
    ),
    "expand_dims_last": (
        lambda a: ops.expand_dims(a, axis=-1),
        lambda a: np.expand_dims(a, axis=-1),
        (X,),
        "Unsqueeze",
    ),
    "expand_dims_two_axes": (
        lambda a: ops.expand_dims(a, axis=(1, 3)),
        lambda a: np.expand_dims(a, axis=(1, 3)),
        (X,),
        "Unsqueeze",
    ),
    "tile_every_axis": (
        lambda a: ops.tile(a, (2, 1, 3)),
        lambda a: np.tile(a, (2, 1, 3)),
        (X,),
        "Tile",
    ),
    "tile_fewer_repeats_than_axes": (
        lambda a: ops.tile(a, (2,)),
        lambda a: np.tile(a, (2,)),
        (X,),
        "Tile",
    ),
    "tile_more_repeats_than_axes": (
        lambda a: ops.tile(a, (2, 1, 1, 3)),
        lambda a: np.tile(a, (2, 1, 1, 3)),
        (X,),
        "Tile",
    ),
    "repeat_along_axis": (
        lambda a: ops.repeat(a, 2, axis=1),
        lambda a: np.repeat(a, 2, axis=1),
        (X,),
        "Tile",
    ),
    "repeat_along_last_axis": (
        lambda a: ops.repeat(a, 3, axis=-1),
        lambda a: np.repeat(a, 3, axis=-1),
        (X,),
        "Tile",
    ),
    "repeat_along_unknown_dim": (
        lambda a: ops.repeat(a, 2, axis=0),
        lambda a: np.repeat(a, 2, axis=0),
        (X,),
        "Tile",
    ),
    "repeat_flattened": (
        lambda a: ops.repeat(a, 3),
        lambda a: np.repeat(a, 3),
        (X,),
        "Tile",
    ),
    "repeat_per_element_counts": (
        lambda a: ops.repeat(a, [1, 0, 2], axis=1),
        lambda a: np.repeat(a, [1, 0, 2], axis=1),
        (X,),
        "Gather",
    ),
    "repeat_numpy_integer_count": (
        lambda a: ops.repeat(a, np.int64(2), axis=1),
        lambda a: np.repeat(a, 2, axis=1),
        (X,),
        "Tile",
    ),
    "repeat_numpy_array_counts": (
        lambda a: ops.repeat(a, np.array([2, 1, 0, 1]), axis=2),
        lambda a: np.repeat(a, [2, 1, 0, 1], axis=2),
        (X,),
        "Gather",
    ),
    "repeat_zero_count": (
        lambda a: ops.repeat(a, 0, axis=1),
        lambda a: np.repeat(a, 0, axis=1),
        (X,),
        "Slice",
    ),
    "repeat_static_zero_trailing_dim": (
        lambda a: ops.repeat(a, 3, axis=0),
        lambda a: np.repeat(a, 3, axis=0),
        (np.zeros((2, 0), "float32"),),
        "Tile",
    ),
    "split_numpy_integer_sections": (
        lambda a: ops.split(a, np.int64(2), axis=2),
        lambda a: np.split(a, 2, axis=2),
        (X,),
        "Split",
    ),
    "split_at_negative_index": (
        lambda a: ops.split(a, [-1], axis=2),
        lambda a: np.split(a, [-1], axis=2),
        (X,),
        "Slice",
    ),
    "split_at_index_past_the_end": (
        lambda a: ops.split(a, [2, 9], axis=2),
        lambda a: np.split(a, [2, 9], axis=2),
        (X,),
        "Slice",
    ),
    "split_at_descending_indices": (
        lambda a: ops.split(a, [3, 1], axis=2),
        lambda a: np.split(a, [3, 1], axis=2),
        (X,),
        "Slice",
    ),
    "split_at_indices_unknown_dim": (
        lambda a: ops.split(a, [1], axis=0),
        lambda a: np.split(a, [1], axis=0),
        (X,),
        "Slice",
    ),
    "cast_float_to_int": (
        lambda a: ops.cast(a, "int32"),
        lambda a: a.astype("int32"),
        (SIGNED,),
        "Cast",
    ),
    "cast_int_to_float": (
        lambda a: ops.cast(a, "float32"),
        lambda a: a.astype("float32"),
        (INTS,),
        "Cast",
    ),
    "cast_to_bool": (
        lambda a: ops.cast(a, "bool"),
        lambda a: a.astype("bool"),
        (INTS,),
        "Cast",
    ),
}


@pytest.mark.parametrize(
    "keras_fn, numpy_fn, arrays, onnx_op",
    PHASE_7_CASES.values(),
    ids=PHASE_7_CASES.keys(),
)
def test_phase_7_op_eager_and_traced(keras_fn, numpy_fn, arrays, onnx_op):
    expected = numpy_fn(*arrays)
    assert_same(keras_fn(*arrays), expected)
    traced, op_types = run_traced(keras_fn, *arrays)
    assert_same(traced, expected)
    assert onnx_op in op_types


def _gelu(x, approximate):
    if approximate:
        return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))
    return x * 0.5 * (1 + scipy.special.erf(x / np.sqrt(2)))


def _softmax(x, axis):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


# The ops that existed before tracing. Their eager path is unchanged and has
# its own tests, so only the traced path is checked here.
TRACED_CASES = {
    "add": (ops.add, np.add, (X, Y)),
    "add_scalar": (lambda a: ops.add(a, 2), lambda a: a + 2, (X,)),
    "add_int_and_float": (
        ops.add,
        lambda a, b: a.astype("float32") + b,
        (INTS, X),
    ),
    "subtract": (ops.subtract, np.subtract, (X, Y)),
    "multiply": (ops.multiply, np.multiply, (X, Y)),
    "divide": (ops.divide, np.divide, (X, POSITIVE)),
    "divide_ints_gives_float": (
        ops.divide,
        lambda a, b: (a / b).astype("float32"),
        (INTS, INTS + 1),
    ),
    "log": (ops.log, np.log, (POSITIVE,)),
    "exp": (ops.exp, np.exp, (SIGNED,)),
    "sum_all": (
        lambda a: ops.sum(a),
        lambda a: np.sum(a),
        (X,),
    ),
    "sum_axis_keepdims": (
        lambda a: ops.sum(a, axis=1, keepdims=True),
        lambda a: np.sum(a, axis=1, keepdims=True),
        (X,),
    ),
    "sum_two_axes": (
        lambda a: ops.sum(a, axis=(1, 2)),
        lambda a: np.sum(a, axis=(1, 2)),
        (X,),
    ),
    "mean_axis": (
        lambda a: ops.mean(a, axis=-1),
        lambda a: np.mean(a, axis=-1),
        (X,),
    ),
    "mean_of_ints_is_float": (
        lambda a: ops.mean(a, axis=1),
        lambda a: np.mean(a, axis=1).astype("float32"),
        (INTS,),
    ),
    "max_axis": (
        lambda a: ops.max(a, axis=2),
        lambda a: np.max(a, axis=2),
        (SIGNED,),
    ),
    "max_with_initial": (
        lambda a: ops.max(a, axis=2, initial=1.0),
        lambda a: np.max(a, axis=2, initial=1.0),
        (SIGNED,),
    ),
    "min_axis_keepdims": (
        lambda a: ops.min(a, axis=1, keepdims=True),
        lambda a: np.min(a, axis=1, keepdims=True),
        (SIGNED,),
    ),
    "min_with_initial": (
        lambda a: ops.min(a, axis=2, initial=-1.0),
        lambda a: np.min(a, axis=2, initial=-1.0),
        (SIGNED,),
    ),
    "reshape": (
        lambda a: ops.reshape(a, (-1, 6, 2)),
        lambda a: np.reshape(a, (-1, 6, 2)),
        (X,),
    ),
    "transpose_default": (ops.transpose, np.transpose, (X,)),
    "transpose_axes": (
        lambda a: ops.transpose(a, (0, 2, 1)),
        lambda a: np.transpose(a, (0, 2, 1)),
        (X,),
    ),
    "matmul": (
        ops.matmul,
        np.matmul,
        (X, np.transpose(Y, (0, 2, 1)).copy()),
    ),
    "matmul_with_constant": (
        lambda a: ops.matmul(a, Y[0].T),
        lambda a: np.matmul(a, Y[0].T),
        (X,),
    ),
    "python_operators": (
        lambda a, b: (2.0 * a - b) / (b + 1.0) + (-a) * 0.5,
        lambda a, b: (2.0 * a - b) / (b + 1.0) + (-a) * 0.5,
        (X, POSITIVE),
    ),
    "reflected_operators_with_array_on_the_left": (
        lambda a: (Y - a) + (Y / a) + (Y + a) * (Y * a),
        lambda a: (Y - a) + (Y / a) + (Y + a) * (Y * a),
        (POSITIVE,),
    ),
    "reflected_matmul_with_array_on_the_left": (
        lambda a: Y[0].T @ a,
        lambda a: Y[0].T @ a,
        (X,),
    ),
    "sum_over_no_axes": (
        lambda a: ops.sum(a, axis=()),
        lambda a: np.sum(a, axis=()),
        (X,),
    ),
    "reshape_to_int": (
        lambda a: ops.reshape(a, -1),
        lambda a: np.reshape(a, -1),
        (X,),
    ),
    "reshape_with_runtime_batch": (
        lambda a: ops.reshape(a, (ops.shape(a)[0], -1)),
        lambda a: np.reshape(a, (a.shape[0], -1)),
        (X,),
    ),
    "reshape_with_runtime_batch_and_static_dims": (
        lambda a: ops.reshape(a, (ops.shape(a)[0], 2, 6)),
        lambda a: np.reshape(a, (a.shape[0], 2, 6)),
        (X,),
    ),
    "reshape_with_computed_runtime_dimension": (
        lambda a: ops.reshape(a, (ops.shape(a)[0] * 3, -1)),
        lambda a: np.reshape(a, (a.shape[0] * 3, -1)),
        (X,),
    ),
    "reshape_to_numpy_array_shape": (
        lambda a: ops.reshape(a, np.array([-1, 12])),
        lambda a: np.reshape(a, (-1, 12)),
        (X,),
    ),
    "negate_unsigned_wraps_around": (
        lambda a: -a,
        lambda a: np.negative(a),
        (INTS.astype("uint32"),),
    ),
    "negate_uint64_preserves_64bit": (
        lambda a: -a,
        lambda a: np.negative(a),
        (INTS.astype("uint64"),),
    ),
    "negate_int64_preserves_64bit": (
        lambda a: -a,
        lambda a: np.negative(a),
        (INTS.astype("int64"),),
    ),
    "negative_float64_preserves_64bit": (
        ops.negative,
        np.negative,
        (SIGNED.astype("float64"),),
    ),
    "true_divide": (
        ops.true_divide,
        np.true_divide,
        (X, POSITIVE),
    ),
    "transpose_negative_axes": (
        lambda a: ops.transpose(a, (0, -1, -2)),
        lambda a: np.transpose(a, (0, -1, -2)),
        (X,),
    ),
    "relu": (ops.relu, lambda a: np.maximum(a, 0), (SIGNED,)),
    "sigmoid": (ops.sigmoid, lambda a: 1 / (1 + np.exp(-a)), (SIGNED,)),
    "softmax_last_axis": (ops.softmax, lambda a: _softmax(a, -1), (SIGNED,)),
    "softmax_middle_axis": (
        lambda a: ops.softmax(a, axis=1),
        lambda a: _softmax(a, 1),
        (SIGNED,),
    ),
    "gelu_exact": (
        lambda a: ops.gelu(a, approximate=False),
        lambda a: _gelu(a, False).astype("float32"),
        (SIGNED,),
    ),
    "gelu_approximate": (
        lambda a: ops.gelu(a, approximate=True),
        lambda a: _gelu(a, True).astype("float32"),
        (SIGNED,),
    ),
}


@pytest.mark.parametrize(
    "keras_fn, numpy_fn, arrays", TRACED_CASES.values(), ids=TRACED_CASES.keys()
)
def test_existing_op_traced(keras_fn, numpy_fn, arrays):
    traced, _ = run_traced(keras_fn, *arrays)
    assert_same(traced, numpy_fn(*arrays))


def test_traced_shape_matches_keras_inference():
    x = placeholder((None, 3, 4), "float32")
    assert ops.concatenate([x, x], axis=1).shape == (None, 6, 4)
    assert ops.stack([x, x], axis=1).shape == (None, 2, 3, 4)
    assert [t.shape for t in ops.split(x, 2, axis=2)] == [(None, 3, 2)] * 2
    assert [t.shape for t in ops.split(x, [1, 3], axis=2)] == [
        (None, 3, 1),
        (None, 3, 2),
        (None, 3, 1),
    ]
    assert [t.shape for t in ops.split(x, [1], axis=0)] == [(None, 3, 4)] * 2
    assert ops.slice(x, [0, 1, 0], [2, -1, 4]).shape == (2, 2, 4)
    assert ops.expand_dims(x, 1).shape == (None, 1, 3, 4)
    assert ops.tile(x, (2, 2, 1)).shape == (None, 6, 4)
    assert ops.repeat(x, 2, axis=1).shape == (None, 6, 4)
    assert ops.repeat(x, 2, axis=2).shape == (None, 3, 8)
    assert ops.cast(x, "int32").dtype == "int32"


@pytest.mark.parametrize(
    "name",
    ["cast", "shape", "slice", "convert_to_tensor", "convert_to_numpy", "is_tensor"],
)
def test_core_op_is_exported_where_keras_looks_it_up(name):
    assert getattr(backend_ops, name) is getattr(backend_ops.core, name)


@pytest.mark.parametrize("approximate", [False, True])
def test_traced_gelu_keeps_float16(approximate):
    x = placeholder((None, 3), "float16")
    assert ops.gelu(x, approximate=approximate).dtype == "float16"


def test_graph_outputs_can_be_inputs_constants_and_duplicates():
    x = placeholder((None, 2), "float32")
    doubled = ops.add(x, x)
    constant = np.array([7, 8], "int64")
    outputs = [x, doubled, doubled, constant, 2.5, 3]
    feed = np.array([[1.0, 2.0]], "float32")

    results, model = run_graph([x], outputs, [feed])

    onnx.checker.check_model(model)
    assert [o.name for o in model.graph.output] == [
        f"output_{i}" for i in range(6)
    ]
    declared_ranks = [len(o.type.tensor_type.shape.dim) for o in model.graph.output]
    assert declared_ranks == [2, 2, 2, 1, 0, 0]
    assert all(
        not dim.HasField("dim_value")
        for o in model.graph.output
        for dim in o.type.tensor_type.shape.dim
    )
    node_names = [node.name for node in model.graph.node]
    assert all(node_names) and len(set(node_names)) == len(node_names)
    assert_same(
        results,
        [feed, feed * 2, feed * 2, constant, np.float32(2.5), np.int32(3)],
    )


def test_graph_deduplicates_shared_diamond_nodes():
    x = placeholder((None, 2), "float32")
    y = ops.add(x, x)
    z = ops.add(y, y)
    model, _ = build_model([x], [z])
    add_nodes = [n for n in model.graph.node if n.op_type == "Add"]
    assert len(add_nodes) == 2


@pytest.mark.parametrize("axis", [0, 1, None])
def test_repeat_supports_empty_runtime_batch(axis):
    x = placeholder((None, 3, 2), "float32")
    empty = np.zeros((0, 3, 2), "float32")
    results, _ = run_graph([x], ops.repeat(x, 2, axis=axis), [empty])
    assert_same(results, [np.repeat(empty, 2, axis=axis)])


def test_repeat_supports_runtime_zero_trailing_dim():
    x = placeholder((None, None), "float32")
    empty_trailing = np.zeros((2, 0), "float32")
    results, _ = run_graph([x], ops.repeat(x, 3, axis=0), [empty_trailing])
    assert_same(results, [np.repeat(empty_trailing, 3, axis=0)])

    inp = keras.Input((4,))
    model = keras.Model(inp, ops.repeat(ops.transpose(inp), 3, axis=0))
    empty_batch = np.zeros((0, 4), "float32")
    assert_same([model.predict(empty_batch)], [np.zeros((12, 0), "float32")])


def test_graph_rejects_placeholder_that_is_not_an_input():
    x = placeholder((None, 2), "float32")
    stray = placeholder((None, 2), "float32")
    with pytest.raises(ValueError, match="not one of the model inputs"):
        build_model([x], [ops.add(x, stray)])


def test_symbolic_tensor_has_no_value():
    x = placeholder((None, 2), "float32")
    assert keras.ops.is_tensor(x)
    with pytest.raises(ValueError, match="cannot be converted"):
        keras.ops.convert_to_numpy(x)
    with pytest.raises(TypeError, match="Python bool"):
        bool(x)


def test_symbolic_comparisons_emit_bool_tensors_and_preserve_none_and_hashing():
    x = placeholder((None, 2), "float32")
    other = placeholder((None, 2), "float32")
    eq = x == 0.0
    neq = x != other
    assert (eq.shape, eq.dtype) == ((None, 2), "bool")
    assert (neq.shape, neq.dtype) == ((None, 2), "bool")

    a = np.array([[0.0, 2.0], [3.0, 0.0]], "float32")
    b = np.array([[1.0, 2.0], [3.0, 4.0]], "float32")
    results, _ = run_graph([x, other], [eq, neq], [a, b])
    assert_same(results, [a == 0.0, a != b])

    # None and non-tensor objects still compare as Python values, and hashing works.
    assert (x == None) is False  # noqa: E711
    assert (x != None) is True  # noqa: E711
    assert None not in (x,)
    assert (x == "not_a_tensor") is False
    assert (x != "not_a_tensor") is True
    assert len({x, other, x}) == 2


def test_shape_of_unknown_dimension_is_read_at_run_time():
    x = placeholder((None, 3, None), "float32")
    batch, rows, columns = ops.shape(x)
    assert rows == 3
    assert (batch.shape, batch.dtype) == ((), "int64")
    assert ops.shape(placeholder((2, 3), "float32")) == (2, 3)

    for batch_size, width in ((2, 4), (5, 7)):
        feed = np.zeros((batch_size, 3, width), "float32")
        results, _ = run_graph([x], [batch, columns], [feed])
        assert (results[0], results[1]) == (batch_size, width)


def test_reshape_with_runtime_dimension_reports_static_ones():
    x = placeholder((None, 3, 4), "float32")
    batch = ops.shape(x)[0]
    assert ops.reshape(x, (batch, 12)).shape == (None, 12)
    assert ops.reshape(x, (batch, -1)).shape == (None, None)


def test_backend_reshape_accepts_a_bare_int():
    # `keras.ops.reshape` wraps an int itself, so call the backend directly.
    x = placeholder((None, 3, 4), "float32")
    results, _ = run_graph([x], numpy_ops.reshape(x, -1), [X])
    assert_same(results, [X.reshape(-1)])


DTYPES = [
    "bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64",
    "uint64", "float16", "float32", "float64",
]  # fmt: skip
DTYPE_SENSITIVE_OPS = {
    "relu": ops.relu,
    "relu6": ops.relu6,
    "sigmoid": ops.sigmoid,
    "silu": ops.silu,
    "elu": ops.elu,
    "selu": ops.selu,
    "leaky_relu": ops.leaky_relu,
    "softplus": ops.softplus,
    "log_sigmoid": ops.log_sigmoid,
    "hard_sigmoid": ops.hard_sigmoid,
    "hard_silu": ops.hard_silu,
    "squareplus": ops.squareplus,
    "softmax": ops.softmax,
    "log_softmax": ops.log_softmax,
    "add": lambda a: ops.add(a, a),
    "subtract": lambda a: ops.subtract(a, a),
    "multiply": lambda a: ops.multiply(a, a),
    "matmul": lambda a: ops.matmul(a, a),
    "einsum": lambda a: ops.einsum("ij,jk->ik", a, a),
    "clip": lambda a: ops.clip(a, 0, 2),
    "abs": ops.abs,
    "power": lambda a: ops.power(a, a),
    "maximum": lambda a: ops.maximum(a, a),
    "minimum": lambda a: ops.minimum(a, a),
    "where": lambda a: ops.where(a == a, a, a),
    "equal": lambda a: ops.equal(a, a),
    "greater": lambda a: ops.greater(a, a),
    "triu": ops.triu,
    "top_k": lambda a: ops.top_k(a, k=2)[0],
    "rsqrt": lambda a: ops.rsqrt(a + 1),
    "erf": ops.erf,
    "logsumexp": lambda a: ops.logsumexp(a, axis=1),
    "sum": lambda a: ops.sum(a, axis=1),
    "mean": lambda a: ops.mean(a, axis=1),
    "var": lambda a: ops.var(a, axis=1),
    "std": lambda a: ops.std(a, axis=1),
    "moments": lambda a: ops.moments(a, axes=[1])[0],
    "max": lambda a: ops.max(a, axis=1),
    "min": lambda a: ops.min(a, axis=1),
    "any": lambda a: ops.any(a, axis=1),
    "all": lambda a: ops.all(a, axis=1),
    "argmax": lambda a: ops.argmax(a, axis=1),
    "argmin": lambda a: ops.argmin(a, axis=1),
    "cumsum": lambda a: ops.cumsum(a, axis=1),
    "slice_update": lambda a: ops.slice_update(a, [1, 0], a[:1, :]),
    "pad": lambda a: ops.pad(a, 1),
    "take": lambda a: ops.take(a, np.array([0, 2], dtype="int32"), axis=0),
    "one_hot": lambda a: ops.one_hot(ops.cast(a, "int32"), 4, dtype=a.dtype),
    "conv": lambda a: ops.conv(
        ops.expand_dims(a, 0), np.ones((2, 3, 2), dtype=a.dtype)
    ),
    "depthwise_conv": lambda a: ops.depthwise_conv(
        ops.expand_dims(a, 0), np.ones((2, 3, 2), dtype=a.dtype)
    ),
    "separable_conv": lambda a: ops.separable_conv(
        ops.expand_dims(a, 0),
        np.ones((2, 3, 2), dtype=a.dtype),
        np.ones((1, 6, 2), dtype=a.dtype),
    ),
    "conv_transpose": lambda a: ops.conv_transpose(
        ops.expand_dims(a, 0), np.ones((2, 2, 3), dtype=a.dtype)
    ),
    "max_pool": lambda a: ops.max_pool(ops.expand_dims(a, 0), pool_size=2),
    "average_pool": lambda a: ops.average_pool(
        ops.expand_dims(a, 0), pool_size=2
    ),
}

_FLOAT_PROMOTING_OPS = (
    "sigmoid",
    "silu",
    "elu",
    "selu",
    "leaky_relu",
    "softplus",
    "log_sigmoid",
    "hard_sigmoid",
    "hard_silu",
    "squareplus",
    "softmax",
    "log_softmax",
    "var",
    "std",
    "moments",
)


def _must_run(name, dtype):
    """Whether ONNX Runtime opset 18 is known to support `name` on `dtype`."""
    if name in (
        "erf",
        "conv",
        "depthwise_conv",
        "separable_conv",
        "conv_transpose",
    ):
        return dtype in ("float16", "float32")
    if name == "average_pool":
        return dtype != "float64"
    if name == "max_pool":
        return dtype in ("int8", "uint8", "float16", "float32", "float64")
    if name in ("argmax", "argmin"):
        return dtype in (
            "bool",
            "int8",
            "uint8",
            "int32",
            "int64",
            "float16",
            "float32",
            "float64",
        )
    if name == "cumsum":
        return dtype in ("bool", "int32", "int64", "float16", "float32", "float64")
    if name == "pad":
        return dtype not in ("int16", "uint16")
    if (
        name in ("take", "one_hot", "slice_update", "any", "all", "equal", "greater", "abs")
        or name in _FLOAT_PROMOTING_OPS
    ):
        return True
    if dtype in ("float32", "float64"):
        return True
    if name in ("rsqrt", "logsumexp", "mean"):
        return dtype == "float16"
    if dtype == "bool" and name in ("power", "clip", "maximum", "minimum", "where", "triu", "sum"):
        return True
    if dtype in ("int32", "int64"):
        return True
    if dtype == "int8":
        return name in (
            "relu", "relu6", "add", "subtract", "multiply", "matmul", "einsum", "clip",
            "maximum", "minimum", "where", "top_k", "sum", "max", "min",
        )
    if dtype == "uint8":
        return name in (
            "relu6", "add", "subtract", "multiply", "clip", "maximum",
            "minimum", "where", "top_k", "max", "min",
        )
    if dtype in ("uint32", "uint64"):
        if name == "where":
            return dtype == "uint32"
        return name in ("relu6", "add", "subtract", "multiply", "matmul", "clip", "maximum", "minimum")
    return False


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", DTYPE_SENSITIVE_OPS)
def test_dtype_is_computed_correctly_or_rejected_while_tracing(name, dtype):
    """No dtype may get as far as ONNX Runtime and fail there."""
    fn = DTYPE_SENSITIVE_OPS[name]
    a = (np.arange(9).reshape(3, 3) % 3).astype(dtype)
    must_run = _must_run(name, dtype)
    try:
        traced, _ = run_traced(fn, a)
    except NotImplementedError as error:
        # Keras may promote first (`sum` turns uint8 into uint32), so the
        # message names the dtype the ONNX op was given.
        assert "does not support" in str(error)
        assert not must_run
        return
    eager = np.asarray(fn(a))
    assert traced[0].dtype == eager.dtype
    np.testing.assert_allclose(
        traced[0].astype("float64"),
        eager.astype("float64"),
        rtol=1e-3,
        atol=1e-3,
    )


def test_unsupported_dtype_error_names_the_op_and_dtype():
    with pytest.raises(NotImplementedError, match="`Relu`.*uint32"):
        ops.relu(placeholder((None, 3), "uint32"))
    with pytest.raises(NotImplementedError, match="`Einsum`.*uint32"):
        ops.einsum("ij,jk->ik", placeholder((3, 3), "uint32"), placeholder((3, 3), "uint32"))
    with pytest.raises(NotImplementedError, match="`Where`.*uint64"):
        ops.where(placeholder((3,), "bool"), placeholder((3,), "uint64"), placeholder((3,), "uint64"))
    with pytest.raises(NotImplementedError, match="`Erf`.*float64"):
        ops.erf(placeholder((None, 3), "float64"))
    with pytest.raises(NotImplementedError, match="`Conv`.*float64"):
        ops.conv(placeholder((None, 4, 3), "float64"), np.ones((2, 3, 2), "float64"))
    with pytest.raises(NotImplementedError, match="`ConvTranspose`.*float64"):
        ops.conv_transpose(placeholder((None, 4, 3), "float64"), np.ones((2, 2, 3), "float64"))
    with pytest.raises(NotImplementedError, match="`AveragePool`.*float64"):
        ops.average_pool(placeholder((None, 4, 3), "float64"), pool_size=2)
    with pytest.raises(NotImplementedError, match="`Pad`.*int16"):
        ops.pad(placeholder((None, 3), "int16"), 1)
    with pytest.raises(NotImplementedError, match="`ArgMax`.*uint32"):
        ops.argmax(placeholder((None, 3), "uint32"), axis=1)
    with pytest.raises(NotImplementedError, match="`CumSum`.*uint8"):
        ops.cumsum(placeholder((None, 3), "uint8"), axis=1)
    with pytest.raises(NotImplementedError, match="`OneHot`.*int32"):
        from keras_onnxruntime.src.compiler import tensor as tracing_mod

        tracing_mod.emit(
            "OneHot",
            [
                placeholder((None,), "int64"),
                tracing_mod.constant(4, "int64"),
                tracing_mod.constant([0, 1], "int32"),
            ],
            placeholder((None, 4), "int32"),
        )


def test_lists_and_scalars_are_accepted_next_to_tensors():
    assert_same(ops.concatenate([[1, 2], [3, 4]]), np.array([1, 2, 3, 4]))
    assert_same(ops.stack([[1, 2], [3, 4]]), np.array([[1, 2], [3, 4]]))

    x = placeholder((), "float32")
    results, _ = run_graph([x], ops.stack([x, 2.0]), [np.float32(3.0)])
    assert_same(results, [np.array([3.0, 2.0], "float32")])


@pytest.mark.parametrize(
    "reduce", [ops.sum, ops.mean, ops.max, ops.min, ops.any, ops.all]
)
def test_eager_reduction_accepts_a_list_axis(reduce):
    numpy_fn = getattr(np, reduce.__name__)
    assert_same(reduce(X, axis=[0, 2]), numpy_fn(X, axis=(0, 2)))


def test_eager_max_and_min_use_initial():
    assert_same(ops.max(SIGNED, axis=2, initial=1.0), np.max(SIGNED, axis=2, initial=1.0))
    assert_same(ops.min(SIGNED, axis=2, initial=-1.0), np.min(SIGNED, axis=2, initial=-1.0))


def test_not_yet_supported_traced_arguments_raise():
    x = placeholder((None, 3), "float32")
    index = placeholder((), "int32")
    with pytest.raises(NotImplementedError, match="does not support bool"):
        -placeholder((None, 3), "bool")
    with pytest.raises(TypeError, match="bool"):
        ops.sign(placeholder((None, 3), "bool"))
    with pytest.raises(NotImplementedError, match="symbolic `repeats`"):
        numpy_ops.repeat(x, index, axis=1)
    with pytest.raises(NotImplementedError, match="unknown size"):
        ops.repeat(x, [1, 2], axis=0)
    with pytest.raises(NotImplementedError, match="mode='wrap'"):
        numpy_ops.pad(x, 1, mode="wrap")
    with pytest.raises(NotImplementedError, match="symbolic `num_classes`"):
        nn_ops.one_hot(placeholder((None,), "int32"), index)
    with pytest.raises(NotImplementedError, match="synchronized=True"):
        nn_ops.moments(x, axes=[1], synchronized=True)
    with pytest.raises(NotImplementedError, match="Symbolic `dropout`"):
        random_ops.dropout(x, 0.5)
    with pytest.raises(NotImplementedError, match="Symbolic `while_loop`"):
        backend_ops.core.while_loop(lambda v: True, lambda v: v, (x,))
    with pytest.raises(NotImplementedError, match="Symbolic `cond`"):
        backend_ops.core.cond(placeholder((), "bool"), lambda: 1, lambda: 0)
    with pytest.raises(NotImplementedError, match="Single-argument `where"):
        numpy_ops.where(x > 0)
    with pytest.raises(NotImplementedError, match="Boolean.*indexing"):
        _ = x[x > 0]
    with pytest.raises(NotImplementedError, match="Fancy"):
        _ = x[[0, 1]]
    with pytest.raises(NotImplementedError, match="Symbolic slice bounds"):
        _ = x[:index]


@pytest.mark.parametrize(
    "module, name",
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
def test_missing_op_raises_instead_of_returning_none(module, name):
    assert hasattr(module, "not_a_real_op")
    with pytest.raises(NotImplementedError, match=f"{name}.not_a_real_op"):
        module.not_a_real_op(X)
    # Dunder lookups (copy, pickle, `import *`) must see a missing attribute.
    assert not hasattr(module, "__not_a_real_dunder__")


def test_compute_output_spec_on_layer_that_is_not_built():
    spec = backend.compute_output_spec(
        keras.layers.Dense(3), keras.KerasTensor((None, 4))
    )
    assert (spec.shape, spec.dtype) == ((None, 3), "float32")


def test_compute_output_spec_scopes_and_array_outputs():
    counter = keras.Variable(0.0)

    def fn(x):
        counter.assign_add(1.0)
        return ops.add(x, 1.0), np.ones((2, 5), "int32"), in_symbolic_scope()

    traced, array, symbolic = backend.compute_output_spec(
        fn, keras.KerasTensor((None, 4))
    )

    assert isinstance(traced, keras.KerasTensor) and traced.shape == (None, 4)
    assert isinstance(array, keras.KerasTensor)
    assert (array.shape, array.dtype) == ((2, 5), "int32")
    assert symbolic is True
    # Shape inference must not change real state.
    assert counter.numpy() == 0.0
