"""ONNX compiler, IR topology, opset-18 dtype guardrails, Loop/If subgraphs."""

import ml_dtypes
import numpy as np
import onnx
import pytest

import keras
from keras import ops
from keras.src import backend
from keras.src.backend.common.symbolic_scope import in_symbolic_scope
from keras_onnxruntime.src import ops as backend_ops
from keras_onnxruntime.src import random as random_ops
from keras_onnxruntime.src.compiler import build_model
from keras_onnxruntime.src.compiler import build_session
from keras_onnxruntime.src.compiler import placeholder
from keras_onnxruntime.src.compiler import run_session
from keras_onnxruntime.src.ops import nn as nn_ops
from keras_onnxruntime.src.ops import numpy as numpy_ops
from tests.tracing import run_graph
from tests.tracing import run_traced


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
    expected = [
        feed,
        feed * 2,
        feed * 2,
        const_arr,
        np.float32(2.5),
        np.int32(3),
    ]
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
    "arctan": ops.arctan,
    "tan": ops.tan,
    "arcsinh": ops.arcsinh,
    "argmax": lambda a: ops.argmax(a, axis=1),
    "cumsum": lambda a: ops.cumsum(a, axis=1),
    "pad": lambda a: ops.pad(a, 1),
    "conv": lambda a: ops.conv(
        ops.expand_dims(a, 0),
        ops.ones((2, 3, 2), dtype=a.dtype),
    ),
}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", DTYPE_GUARDRAIL_OPS)
def test_opset18_dtype_guardrail_never_leaks_to_runtime_error(name, dtype):
    """Unsupported dtypes raise `NotImplementedError` during tracing.

    They never raise ORT `Fail`.
    """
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
    from keras_onnxruntime.src.compiler import tracing as tracing_mod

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
    for trig_fn, onnx_name in (
        (ops.arctan, "Atan"),
        (ops.tan, "Tan"),
        (ops.sinh, "Sinh"),
        (ops.cosh, "Cosh"),
        (ops.arcsin, "Asin"),
        (ops.arccos, "Acos"),
        (ops.arcsinh, "Asinh"),
        (ops.arccosh, "Acosh"),
        (ops.arctanh, "Atanh"),
    ):
        with pytest.raises(
            NotImplementedError, match=f"`{onnx_name}`.*float64"
        ):
            trig_fn(placeholder((None, 3), "float64"))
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
    idx_1d = placeholder((3,), "int32")
    with pytest.raises(
        NotImplementedError, match="non-scalar symbolic `repeats`"
    ):
        numpy_ops.repeat(x, idx_1d, axis=1)
    with pytest.raises(NotImplementedError, match="mode='wrap'"):
        numpy_ops.pad(x, 1, mode="wrap")
    with pytest.raises(NotImplementedError, match="symbolic `num_classes`"):
        nn_ops.one_hot(placeholder((None,), "int32"), idx)
    with pytest.raises(NotImplementedError, match="Symbolic slice step"):
        _ = x[::idx]


def test_pad_accepts_symbolic_pad_width():
    """Pad amount computed from a run-time shape feeds the ONNX `Pad` input."""
    x = placeholder((None, 3), "float32")
    ids = placeholder((None,), "int32")
    fixed = np.arange(6, dtype="float32").reshape(2, 3)
    cap = 4
    seq_len = ops.shape(x)[0]
    amount = ((seq_len + cap - 1) // cap) * cap - seq_len

    outputs = [
        ops.pad(x, [[0, amount], [0, 0]]),
        ops.pad(ids, [[0, amount]], constant_values=-1),
        ops.pad(x, [[amount, 0], [1, 2]], mode="edge"),
        ops.pad(fixed, [[0, amount], [0, 0]]),
        numpy_ops.pad(x, [amount, 1]),
        numpy_ops.pad(x, amount),
        numpy_ops.pad(x, [amount]),
        numpy_ops.pad(x, [[amount]]),
    ]
    assert [o.shape for o in outputs[:4]] == [
        (None, 3),
        (None,),
        (None, 6),
        (None, 3),
    ]
    with pytest.raises(NotImplementedError, match="symbolic `pad_width`"):
        ops.pad(x, [[0, amount], [0, 0]], mode="symmetric")
    with pytest.raises(ValueError, match="negative"):
        ops.pad(x, [[-1, amount], [0, 0]])

    for n in (5, 8, 2):
        x_np = np.arange(n * 3, dtype="float32").reshape(n, 3)
        ids_np = np.arange(n, dtype="int32")
        p = -n % cap
        results, _ = run_graph([x, ids], outputs, [x_np, ids_np])
        expected = [
            np.pad(x_np, [[0, p], [0, 0]]),
            np.pad(ids_np, [[0, p]], constant_values=-1),
            np.pad(x_np, [[p, 0], [1, 2]], mode="edge"),
            np.pad(fixed, [[0, p], [0, 0]]),
            np.pad(x_np, [p, 1]),
            np.pad(x_np, p),
            np.pad(x_np, [p]),
            np.pad(x_np, [[p]]),
        ]
        for got, exp in zip(results, expected):
            assert got.dtype == exp.dtype
            np.testing.assert_array_equal(got, exp)


@pytest.mark.parametrize(
    "module",
    [
        numpy_ops,
        nn_ops,
        random_ops,
        backend_ops.math,
        backend_ops.image,
        backend_ops.linalg,
        backend_ops.core,
    ],
)
def test_missing_backend_op_raises_attribute_error_for_keras_fallbacks(module):
    assert not hasattr(module, "not_a_real_op")
    with pytest.raises(AttributeError):
        _ = module.not_a_real_op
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

    # >= 1 KB outer weight captured inside Loop body tests root external
    # initializer sharing.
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


def test_static_empty_axis_reductions_fold_without_reduce_nodes():
    x4 = placeholder((None, 0, 0, 4), "float32")
    x3 = placeholder((None, 0, 4), "float32")
    xb = placeholder((None, 0, 4), "bool")
    x_bf16 = placeholder((None, 0, 0, 4), "bfloat16")

    outputs = [
        ops.sum(x4),
        ops.sum(x3, axis=1),
        ops.sum(x3, axis=1, keepdims=True),
        ops.sum(x4, axis=1),
        ops.prod(x3, axis=1),
        ops.mean(x3, axis=1),
        ops.logsumexp(x3, axis=1),
        ops.any(xb, axis=1),
        ops.all(xb, axis=1),
        ops.max(x3, axis=1, initial=-3.5),
        ops.min(x3, axis=1, initial=7.5),
        ops.sum(x_bf16),
    ]
    feeds = [
        np.empty((2, 0, 0, 4), dtype="float32"),
        np.empty((2, 0, 4), dtype="float32"),
        np.empty((2, 0, 4), dtype="bool"),
        np.empty((2, 0, 0, 4), dtype=ml_dtypes.bfloat16),
    ]
    results, model = run_graph([x4, x3, xb, x_bf16], outputs, feeds)
    onnx.checker.check_model(model, full_check=True)
    reduce_ops = [
        n.op_type for n in model.graph.node if n.op_type.startswith("Reduce")
    ]
    assert reduce_ops == []

    (
        s_all,
        s_ax1,
        s_kd,
        s_rem_zero,
        p_ax1,
        m_ax1,
        lse_ax1,
        any_ax1,
        all_ax1,
        max_init,
        min_init,
        s_bf16,
    ) = results
    assert s_all.shape == () and float(s_all) == 0.0
    np.testing.assert_array_equal(s_ax1, np.zeros((2, 4), dtype="float32"))
    np.testing.assert_array_equal(s_kd, np.zeros((2, 1, 4), dtype="float32"))
    assert s_rem_zero.shape == (2, 0, 4)
    np.testing.assert_array_equal(p_ax1, np.ones((2, 4), dtype="float32"))
    assert m_ax1.shape == (2, 4) and np.all(np.isnan(m_ax1))
    assert lse_ax1.shape == (2, 4) and np.all(np.isneginf(lse_ax1))
    np.testing.assert_array_equal(any_ax1, np.zeros((2, 4), dtype="bool"))
    np.testing.assert_array_equal(all_ax1, np.ones((2, 4), dtype="bool"))
    np.testing.assert_array_equal(
        max_init, np.full((2, 4), -3.5, dtype="float32")
    )
    np.testing.assert_array_equal(
        min_init, np.full((2, 4), 7.5, dtype="float32")
    )
    assert s_bf16.dtype == ml_dtypes.bfloat16 and float(s_bf16) == 0.0


def test_dynamic_empty_axis_reductions_guard_empty_and_nonempty_runs():
    x = placeholder((None, None, None, 4), "float32")
    xb = placeholder((None, None), "bool")

    outputs = [
        ops.sum(x),
        ops.sum(x, axis=(1, -2)),
        ops.sum(x, axis=1, keepdims=True),
        ops.prod(x, axis=1, keepdims=True),
        ops.mean(x, axis=1, keepdims=True),
        ops.logsumexp(x, axis=1, keepdims=True),
        ops.any(xb, axis=1),
        ops.all(xb, axis=1),
        ops.max(x, axis=1, initial=0.0),
        ops.min(x, axis=1, initial=0.0),
    ]
    model, _ = build_model([x, xb], outputs)
    onnx.checker.check_model(model, full_check=True)
    sess, in_names = build_session([x, xb], outputs)

    empty_x = np.empty((2, 0, 0, 4), dtype="float32")
    empty_b = np.empty((2, 0), dtype="bool")
    s0, s12, skd, pkd, mkd, lsekd, any1, all1, mx0, mn0 = run_session(
        sess, in_names, [empty_x, empty_b]
    )
    assert s0.shape == () and float(s0) == 0.0
    np.testing.assert_array_equal(s12, np.zeros((2, 4), dtype="float32"))
    assert skd.shape == (2, 1, 0, 4)
    assert pkd.shape == (2, 1, 0, 4)
    assert mkd.shape == (2, 1, 0, 4)
    assert lsekd.shape == (2, 1, 0, 4)
    assert mx0.shape == (2, 0, 4) and mn0.shape == (2, 0, 4)
    np.testing.assert_array_equal(any1, np.array([False, False]))
    np.testing.assert_array_equal(all1, np.array([True, True]))

    empty_single = np.empty((2, 0, 3, 4), dtype="float32")
    _, _, _, p_s, m_s, lse_s, _, _, mx_s, mn_s = run_session(
        sess, in_names, [empty_single, empty_b]
    )
    np.testing.assert_array_equal(p_s, np.ones((2, 1, 3, 4), dtype="float32"))
    assert m_s.shape == (2, 1, 3, 4) and np.all(np.isnan(m_s))
    assert lse_s.shape == (2, 1, 3, 4) and np.all(np.isneginf(lse_s))
    np.testing.assert_array_equal(mx_s, np.zeros((2, 3, 4), dtype="float32"))
    np.testing.assert_array_equal(mn_s, np.zeros((2, 3, 4), dtype="float32"))

    rng = np.random.default_rng(0)
    full_x = rng.standard_normal((2, 3, 2, 4), dtype="float32")
    full_b = np.array([[True, False, False], [True, True, True]])
    s0_f, s12_f, skd_f, pkd_f, mkd_f, lsekd_f, any1_f, all1_f, mx_f, mn_f = (
        run_session(sess, in_names, [full_x, full_b])
    )
    np.testing.assert_allclose(s0_f, np.sum(full_x), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        s12_f, np.sum(full_x, axis=(1, 2)), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        skd_f, np.sum(full_x, axis=1, keepdims=True), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        pkd_f, np.prod(full_x, axis=1, keepdims=True), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        mkd_f, np.mean(full_x, axis=1, keepdims=True), rtol=1e-5, atol=1e-5
    )
    ref_lse = np.log(np.sum(np.exp(full_x), axis=1, keepdims=True))
    np.testing.assert_allclose(lsekd_f, ref_lse, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(any1_f, np.array([True, True]))
    np.testing.assert_array_equal(all1_f, np.array([False, True]))
    np.testing.assert_allclose(
        mx_f, np.max(full_x, axis=1, initial=0.0), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        mn_f, np.min(full_x, axis=1, initial=0.0), rtol=1e-5, atol=1e-5
    )


def test_reduction_zero_overhead_and_axis_validation():
    x_pos = placeholder((None, 3, 4), "float32")
    x_unred_zero = placeholder((None, 0, 4), "float32")
    x_dyn = placeholder((None, None), "float32")
    s_ph = placeholder((), "int32")
    frac_f32 = placeholder((2,), "float32")

    outputs = [
        ops.sum(x_pos, axis=(1, -1)),
        ops.mean(x_unred_zero, axis=-1),
        ops.max(x_dyn, axis=1),
        ops.min(x_dyn, axis=1),
        ops.sum(x_pos, axis=()),
        ops.sum(s_ph),
        ops.mean(s_ph),
        ops.prod(frac_f32, dtype="bool"),
    ]
    feeds = [
        np.ones((2, 3, 4), dtype="float32"),
        np.empty((2, 0, 4), dtype="float32"),
        np.array([[1.0, 3.0], [-2.0, 0.5]], dtype="float32"),
        np.int32(7),
        np.array([0.5, 0.5], dtype="float32"),
    ]
    results, model = run_graph(
        [x_pos, x_unred_zero, x_dyn, s_ph, frac_f32], outputs, feeds
    )
    onnx.checker.check_model(model, full_check=True)
    assert "If" not in {n.op_type for n in model.graph.node}
    np.testing.assert_allclose(results[0], [12.0, 12.0])
    assert results[1].shape == (2, 0)
    np.testing.assert_allclose(results[2], [3.0, 0.5])
    np.testing.assert_allclose(results[3], [1.0, -2.0])
    assert results[4].shape == (2, 3, 4)
    assert results[5].dtype == "int32" and int(results[5]) == 7
    assert results[6].dtype == "float32" and float(results[6]) == 7.0
    assert results[7].dtype == "bool" and bool(results[7]) is True

    for dup_axis in ((1, -2), (0, 0), (2, -1)):
        with pytest.raises(ValueError, match="Duplicate value in `axis`"):
            ops.sum(placeholder((2, 0, 4), "float32"), axis=dup_axis)
        with pytest.raises(ValueError, match="Duplicate value in `axis`"):
            ops.prod(placeholder((2, 3, 4), "float32"), axis=dup_axis)
    with pytest.raises(ValueError, match="out of bounds"):
        ops.sum(placeholder((), "float32"), axis=0)
    with pytest.raises(NotImplementedError, match="ReduceSum"):
        ops.sum(placeholder((2, 0), "uint64"), axis=1)
    with pytest.raises(NotImplementedError, match="ReduceSum"):
        ops.sum(placeholder((None, None), "uint64"), axis=1)


@pytest.mark.parametrize(
    "dtype", [d for d in DTYPES if d not in ("int64", "uint64", "float64")]
)
def test_empty_and_nonempty_reduction_parity_across_dtypes(dtype):
    np_dt = ml_dtypes.bfloat16 if dtype == "bfloat16" else dtype
    x_static = placeholder((2, 0), dtype)
    x_dyn = placeholder((None, None), dtype)
    init_val = True if dtype == "bool" else 1

    static_outs = [
        ops.sum(x_static, axis=1),
        ops.prod(x_static, axis=1),
        ops.mean(x_static, axis=1),
        ops.max(x_static, axis=1, initial=init_val),
        ops.min(x_static, axis=1, initial=init_val),
    ]
    dyn_outs = [
        ops.sum(x_dyn, axis=1),
        ops.prod(x_dyn, axis=1),
        ops.mean(x_dyn, axis=1),
        ops.max(x_dyn, axis=1, initial=init_val),
        ops.min(x_dyn, axis=1, initial=init_val),
    ]
    empty_arr = np.empty((2, 0), dtype=np_dt)
    nonempty_arr = np.array([[1, 2], [0, 3]], dtype=np_dt)

    s_res, s_model = run_graph([x_static], static_outs, [empty_arr])
    onnx.checker.check_model(s_model, full_check=True)
    sess, names = build_session([x_dyn], dyn_outs)
    d_empty = run_session(sess, names, [empty_arr])
    d_full = run_session(sess, names, [nonempty_arr])

    eager_empty = [
        np.asarray(ops.sum(empty_arr, axis=1)),
        np.asarray(ops.prod(empty_arr, axis=1)),
        np.asarray(ops.mean(empty_arr, axis=1)),
        np.asarray(ops.max(empty_arr, axis=1, initial=init_val)),
        np.asarray(ops.min(empty_arr, axis=1, initial=init_val)),
    ]
    eager_full = [
        np.asarray(ops.sum(nonempty_arr, axis=1)),
        np.asarray(ops.prod(nonempty_arr, axis=1)),
        np.asarray(ops.mean(nonempty_arr, axis=1)),
        np.asarray(ops.max(nonempty_arr, axis=1, initial=init_val)),
        np.asarray(ops.min(nonempty_arr, axis=1, initial=init_val)),
    ]
    for got_s, got_d, exp_e in zip(s_res, d_empty, eager_empty):
        assert got_s.dtype == exp_e.dtype and got_d.dtype == exp_e.dtype
        np.testing.assert_allclose(
            got_s.astype("float64"),
            exp_e.astype("float64"),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            got_d.astype("float64"),
            exp_e.astype("float64"),
            equal_nan=True,
        )
    for got_f, exp_f in zip(d_full, eager_full):
        assert got_f.dtype == exp_f.dtype
        np.testing.assert_allclose(
            got_f.astype("float64"),
            exp_f.astype("float64"),
            rtol=2e-2 if dtype == "bfloat16" else 1e-3,
            atol=2e-2 if dtype == "bfloat16" else 1e-3,
        )


class _EmptyVisionInterleave(keras.layers.Layer):
    def call(self, text_emb, img_emb, vis_idx):
        dummy = ops.sum(img_emb) + ops.sum(ops.cast(vis_idx, img_emb.dtype))
        return text_emb + dummy * ops.cast(0.0, text_emb.dtype)


def test_multimodal_empty_branch_predict_matches_eager():
    text_in = keras.Input(shape=(6, 8), dtype="bfloat16", name="text")
    img_in = keras.Input(shape=(None, None, 8), dtype="bfloat16", name="img")
    idx_in = keras.Input(shape=(None,), dtype="int32", name="idx")
    out = _EmptyVisionInterleave()(text_in, img_in, idx_in)
    model = keras.Model({"text": text_in, "img": img_in, "idx": idx_in}, out)

    text_arr = (
        np.arange(48, dtype="float32")
        .reshape(1, 6, 8)
        .astype(ml_dtypes.bfloat16)
    )
    empty_batch = {
        "text": text_arr,
        "img": np.empty((1, 0, 0, 8), dtype=ml_dtypes.bfloat16),
        "idx": np.empty((1, 0), dtype="int32"),
    }
    pred_empty = model.predict(empty_batch, verbose=0)
    eager_empty = np.asarray(model(empty_batch))
    np.testing.assert_array_equal(
        pred_empty.astype("float32"), eager_empty.astype("float32")
    )

    nonempty_batch = {
        "text": text_arr,
        "img": np.ones((1, 1, 2, 8), dtype=ml_dtypes.bfloat16),
        "idx": np.array([[1, 2]], dtype="int32"),
    }
    pred_full = model.predict(nonempty_batch, verbose=0)
    eager_full = np.asarray(model(nonempty_batch))
    np.testing.assert_array_equal(
        pred_full.astype("float32"), eager_full.astype("float32")
    )


def test_keras_316_seed_dtype_x64_capping_overflow_and_float_promotion():
    assert random_ops.seed_dtype() == "int32"
    seed_gen = keras.random.SeedGenerator(42)
    assert str(seed_gen.state.dtype) == "int32"
    assert ops.convert_to_tensor(np.ones((2,), "float64")).dtype == np.float32
    assert ops.convert_to_tensor(np.ones((2,), "int64")).dtype == np.int32
    assert ops.convert_to_tensor(np.ones((2,), "uint64")).dtype == np.uint32
    assert str(keras.Variable(np.ones((2,), "float64")).dtype) == "float32"
    assert (
        str(keras.Variable("ones", shape=(2,), dtype="float64").dtype)
        == "float32"
    )

    with pytest.raises(OverflowError):
        ops.convert_to_tensor(300, dtype="int8")
    with pytest.raises(OverflowError):
        ops.convert_to_tensor(2**40)
    with pytest.raises(OverflowError):
        ops.arange(2**40, 2**40 + 3)

    for fn in (ops.erf, ops.rsqrt):
        for dt in ("bool", "int8", "int32", "int64"):
            arr = np.array([1, 2], dtype=dt)
            eager = np.asarray(fn(arr))
            traced, _ = run_traced(fn, arr)
            assert eager.dtype == np.float32 and traced[0].dtype == np.float32
            np.testing.assert_allclose(traced[0], eager, rtol=1e-5, atol=1e-5)

    uncompiled = keras.Sequential([keras.Input((3,)), keras.layers.Dense(2)])
    with pytest.raises(ValueError, match="compile"):
        uncompiled.evaluate(
            np.ones((2, 3), "float32"), np.ones((2, 2), "float32")
        )

    vals, _ = run_traced(
        lambda z: ops.top_k(z, 2), np.array([[3.0, 1.0, 2.0]], "float32")
    )
    np.testing.assert_allclose(vals[0], [[3.0, 2.0]])
    np.testing.assert_array_equal(vals[1], [[0, 2]])


def test_secondary_ops_dynamic_tile_cumprod_cross_entropy_and_fp16_parity():
    a = np.array([[1.5, -2.0, 3.0], [0.5, 4.0, -1.5]], "float32")
    b = np.array([[0.5, 2.0, -1.0], [-1.5, 1.0, 2.5]], "float32")
    nan_a = np.array([[1.0, np.nan, 3.0], [2.0, 4.0, np.nan]], "float32")

    for fn, args in [
        (ops.allclose, (a, a)),
        (ops.hypot, (a, b)),
        (ops.cbrt, (a,)),
        (ops.angle, (a,)),
        (ops.copysign, (a, b)),
        (ops.arctan2, (a, b)),
        (ops.cov, (a,)),
        (ops.corrcoef, (a,)),
        (lambda z: ops.diagonal(z, offset=1), (a,)),
        (ops.trace, (a,)),
        (lambda z: ops.roll(z, shift=-1, axis=1), (a,)),
        (lambda z: ops.roll(z, shift=2), (a,)),
        (
            lambda u, v: tuple(ops.meshgrid(u, v, indexing="xy")),
            (
                np.array([1.0, 2.0], "float32"),
                np.array([3.0, 4.0, 5.0], "float32"),
            ),
        ),
        (ops.empty_like, (a,)),
        (ops.tan, (np.array([0.2, -0.4, 0.7], "float32"),)),
        (ops.sinh, (a,)),
        (ops.cosh, (a,)),
        (ops.arcsin, (np.array([-0.5, 0.0, 0.5], "float32"),)),
        (ops.arccos, (np.array([-0.5, 0.0, 0.5], "float32"),)),
        (ops.arcsinh, (a,)),
        (ops.arccosh, (np.array([1.2, 2.0, 3.5], "float32"),)),
        (ops.arctanh, (np.array([-0.5, 0.0, 0.5], "float32"),)),
        (ops.lgamma, (np.abs(a) + 0.25,)),
        (lambda z: ops.nansum(z, axis=1), (nan_a,)),
        (lambda z: ops.nanmean(z, axis=1), (nan_a,)),
        (lambda z: ops.nancumprod(z, axis=1), (nan_a,)),
        (
            lambda z: ops.cumprod(z, axis=1),
            (np.array([[2.0, 0.0, 3.0], [-1.0, 4.0, 2.0]], "float32"),),
        ),
        (
            lambda z: ops.cumprod(z, axis=0),
            (np.array([[2, 3, 4], [5, 0, 2], [3, 2, 1]], "int32"),),
        ),
        (
            lambda z: tuple(ops.array_split(z, 2, axis=0)),
            (np.arange(15, dtype="float32").reshape(5, 3),),
        ),
        (nn_ops.tanh, (a,)),
        (ops.celu, (a,)),
        (ops.softsign, (a,)),
        (ops.sparse_sigmoid, (a,)),
        (ops.glu, (np.arange(8, dtype="float32").reshape(2, 4),)),
    ]:
        eager = fn(*args)
        traced, _ = run_traced(fn, *args)
        eager_list = (
            list(eager) if isinstance(eager, (list, tuple)) else [eager]
        )
        for got, exp in zip(traced, eager_list):
            np.testing.assert_allclose(
                got, np.asarray(exp), rtol=1e-4, atol=1e-4
            )

    # Constant [CLS] weight tiled by dynamic batch dimension + scalar symbolic
    # repeat.
    cls_tok = np.array([[[0.25, -0.5, 0.75, 1.25]]], "float32")
    x_ph = placeholder((None, 2, 4), "float32")
    rep_ph = placeholder((), "int32")
    bsz = ops.shape(x_ph)[0]
    cls_tiled = ops.tile(cls_tok, [bsz, 1, 1])
    joined = ops.concatenate([cls_tiled, x_ph], axis=1)
    rep_out = ops.repeat(joined, rep_ph, axis=1)
    sess, in_names = build_session([x_ph, rep_ph], [joined, rep_out])
    for batch_n, r_cnt in ((1, 2), (3, 3)):
        feed_x = np.ones((batch_n, 2, 4), "float32") * 2.0
        got_j, got_r = run_session(sess, in_names, [feed_x, np.int32(r_cnt)])
        exp_j = np.concatenate(
            [np.tile(cls_tok, (batch_n, 1, 1)), feed_x], axis=1
        )
        np.testing.assert_allclose(got_j, exp_j, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(
            got_r, np.repeat(exp_j, r_cnt, axis=1), rtol=1e-6, atol=1e-6
        )

    # Cross-entropy ops (from_logits=True/False) + flash_attention validation.
    logits = np.array([[2.0, -1.0, 0.5], [-0.5, 1.5, 0.0]], "float32")
    probs = np.asarray(ops.softmax(logits, axis=-1))
    onehot_t = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], "float32")
    sparse_t = np.array([0, 1], "int32")
    bin_t = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], "float32")
    sig_probs = np.asarray(ops.sigmoid(logits))

    for ce_fn, ce_args in [
        (
            lambda y, p: ops.categorical_crossentropy(y, p, from_logits=True),
            (onehot_t, logits),
        ),
        (
            lambda y, p: ops.categorical_crossentropy(y, p, from_logits=False),
            (onehot_t, probs),
        ),
        (
            lambda y, p: ops.sparse_categorical_crossentropy(
                y, p, from_logits=True
            ),
            (sparse_t, logits),
        ),
        (
            lambda y, p: ops.sparse_categorical_crossentropy(
                y, p, from_logits=False
            ),
            (sparse_t, probs),
        ),
        (
            lambda y, p: ops.binary_crossentropy(y, p, from_logits=True),
            (bin_t, logits),
        ),
        (
            lambda y, p: ops.binary_crossentropy(y, p, from_logits=False),
            (bin_t, sig_probs),
        ),
    ]:
        exp_ce = np.asarray(ce_fn(*ce_args))
        got_ce, _ = run_traced(ce_fn, *ce_args)
        np.testing.assert_allclose(got_ce[0], exp_ce, rtol=1e-5, atol=1e-5)

    q4 = np.ones((1, 2, 2, 4), "float32")
    with pytest.raises(ValueError, match="Flash attention"):
        ops.dot_product_attention(q4, q4, q4, flash_attention=True)

    # Issue #20: float16 contractions accumulate in float32 on both eager and
    # ONNX paths (in raw float16 accumulation, 2048.0 + 0.5 rounds back to
    # 2048.0 on every step -> 2048.0 != 2560.0).
    m1 = np.empty((2, 1025), dtype="float16")
    m1[:, 0] = np.float16(2048.0)
    m1[:, 1:] = np.float16(0.5)
    m2 = np.ones((1025, 2), dtype="float16")
    for op_fn in (
        lambda u, v: ops.matmul(u, v),
        lambda u, v: ops.einsum("bik,bkj->bij", u[None], v[None])[0],
        lambda u, v: ops.tensordot(u, v, axes=1),
        lambda u, v: ops.dot(u, v),
    ):
        eager_fp16 = np.asarray(op_fn(m1, m2))
        traced_fp16, op_types = run_traced(op_fn, m1, m2)
        ref_fp32 = (m1.astype("float32") @ m2.astype("float32")).astype(
            "float16"
        )
        assert (
            eager_fp16.dtype == np.float16
            and traced_fp16[0].dtype == np.float16
        )
        np.testing.assert_array_equal(eager_fp16, ref_fp32)
        np.testing.assert_array_equal(traced_fp16[0], ref_fp32)
        assert "Cast" in op_types

    # Mixed concrete + symbolic `roll` and `meshgrid`.
    concrete_vec = np.array([10.0, 20.0, 30.0, 40.0], "float32")
    shift_ph = placeholder((), "int32")
    rolled_sym = ops.roll(concrete_vec, shift_ph, axis=0)
    roll_sess, roll_in = build_session([shift_ph], [rolled_sym])
    (got_roll,) = run_session(roll_sess, roll_in, [np.int32(2)])
    np.testing.assert_array_equal(got_roll, np.roll(concrete_vec, 2, axis=0))

    sym_axis = placeholder((None,), "float32")
    gx_sym, gy_sym = ops.meshgrid(sym_axis, concrete_vec, indexing="xy")
    mg_sess, mg_in = build_session([sym_axis], [gx_sym, gy_sym])
    feed_ax = np.array([1.0, 2.0, 3.0], "float32")
    got_gx, got_gy = run_session(mg_sess, mg_in, [feed_ax])
    exp_gx, exp_gy = np.meshgrid(feed_ax, concrete_vec, indexing="xy")
    np.testing.assert_array_equal(got_gx, exp_gx)
    np.testing.assert_array_equal(got_gy, exp_gy)

    # `trunc` preserves non-float dtypes (int*, uint*, bool) on eager & traced.
    for dt_name, vals in (
        ("int32", [-3, 0, 5]),
        ("int8", [-2, 4, 7]),
        ("uint8", [0, 3, 9]),
        ("bool", [True, False, True]),
    ):
        arr_in = np.array(vals, dtype=dt_name)
        eager_tr = np.asarray(ops.trunc(arr_in))
        (traced_tr,), _ = run_traced(ops.trunc, arr_in)
        assert eager_tr.dtype == np.dtype(dt_name)
        assert traced_tr.dtype == np.dtype(dt_name)
        np.testing.assert_array_equal(eager_tr, arr_in)
        np.testing.assert_array_equal(traced_tr, arr_in)

    # Low-precision cross-entropy at exact 0.0 / 1.0 probability boundaries.
    for lp_dt in (np.float16, ml_dtypes.bfloat16):
        b_tgt = np.array([1.0, 0.0], dtype=lp_dt)
        b_out = np.array([1.0, 0.0], dtype=lp_dt)
        c_tgt = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=lp_dt)
        c_out = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=lp_dt)
        s_tgt = np.array([0, 1], dtype="int32")
        for fn_lp, args_lp in (
            (
                lambda y, p: ops.binary_crossentropy(y, p, from_logits=False),
                (b_tgt, b_out),
            ),
            (
                lambda y, p: ops.categorical_crossentropy(
                    y, p, from_logits=False
                ),
                (c_tgt, c_out),
            ),
            (
                lambda y, p: ops.sparse_categorical_crossentropy(
                    y, p, from_logits=False
                ),
                (s_tgt, c_out),
            ),
        ):
            eager_lp = np.asarray(fn_lp(*args_lp))
            (traced_lp,), _ = run_traced(fn_lp, *args_lp)
            assert eager_lp.dtype == np.dtype(lp_dt)
            assert traced_lp.dtype == np.dtype(lp_dt)
            assert np.all(np.isfinite(eager_lp.astype("float32")))
            assert np.all(np.isfinite(traced_lp.astype("float32")))
            np.testing.assert_allclose(
                traced_lp.astype("float32"), 0.0, atol=1e-3
            )


class _TokenIdPacker(keras.layers.Layer):
    """Mirrors the flags of KerasHub's `PreprocessingLayer`."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._convert_input_args = False
        self._allow_non_tensor_positional_args = True

    def call(self, inputs):
        return ops.convert_to_tensor([[int(v) for v in row] for row in inputs])


class _MultimodalLossLayer(keras.layers.Layer):
    """Exercises both PreprocessingLayer mixed dict inputs and MoE add_loss."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._convert_input_args = False
        self._allow_non_tensor_positional_args = True

    def call(self, inputs):
        img = ops.convert_to_tensor(inputs["images"], dtype="float32")
        loss = 0.01 * ops.mean(img)
        assert ops.is_tensor(loss)
        self.add_loss(loss)
        return ops.sum(img, axis=(0, 1))


def test_numpy_scalars_are_not_tensors_in_nested_layer_args():
    assert not ops.is_tensor(np.array(3, "int32"))
    assert not ops.is_tensor(np.ones((2,), "float32"))
    assert not ops.is_tensor(np.int32(3))
    assert not ops.is_tensor(np.float32(1.5))

    t = ops.convert_to_tensor(np.ones((2, 3), "float32"))
    assert ops.is_tensor(t) and not isinstance(t, np.ndarray)
    assert t.shape == (2, 3) and t.dtype == np.float32
    np_copy = t.numpy()
    assert isinstance(np_copy, np.ndarray) and np_copy.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        t[0, 0] = 5.0

    # Scalar ops preserve ONNXTensor so Layer.add_loss(0.01 * aux_loss) never
    # unboxes to np.float32, and mixed prompt+image dicts work in Layers.
    scalar_prod = 0.01 * ops.sum(t)
    assert ops.is_tensor(scalar_prod) and scalar_prod.shape == ()
    assert ops.is_tensor(ops.convert_to_tensor(3, "int32")[()])
    assert not ops.is_tensor(ops.convert_to_numpy(t))
    assert ops.convert_to_numpy(keras.Variable(0.0)).shape == ()
    assert ops.convert_to_numpy(np.float32(0.0)).shape == ()
    assert ops.convert_to_numpy(ops.transpose(t)).flags.c_contiguous

    # Eager ONNXTensor inputs work in stride/in-place/SeedSequence ops.
    seq = keras.ops.extract_sequences(ops.arange(10, dtype="float32"), 4, 2)
    assert ops.is_tensor(seq) and seq.shape == (4, 4)
    aff = keras.ops.image.affine_transform(
        ops.ones((1, 4, 4, 3), "float32"),
        ops.convert_to_tensor(
            [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0], "float32"
        ),
    )
    assert ops.is_tensor(aff) and aff.shape == (1, 4, 4, 3)
    ela = keras.ops.image.elastic_transform(
        ops.ones((1, 4, 4, 3), "float32"), seed=keras.random.SeedGenerator(42)
    )
    assert ops.is_tensor(ela) and ela.shape == (1, 4, 4, 3)

    # Eager ONNXTensor yields to symbolic KerasTensor in Functional API ops.
    kt_in = keras.Input(batch_shape=(2, 3), dtype="float32")
    c_t = ops.convert_to_tensor([2.0, 3.0, 4.0], "float32")
    kt_out = c_t * kt_in + keras.layers.Dense(3, activity_regularizer="l2")(
        kt_in
    )
    assert keras.backend.is_keras_tensor(kt_out)
    assert keras.backend.is_keras_tensor(
        ops.convert_to_tensor(1.0, "float32") < kt_in
    )

    mm_layer = _MultimodalLossLayer()
    mm_out = mm_layer(
        {
            "prompts": ["describe this image"],
            "images": np.ones((4, 4, 3), "uint8"),
        }
    )
    assert ops.is_tensor(mm_out) and len(mm_layer.losses) == 1
    np.testing.assert_allclose(mm_layer.losses[0], 0.01, rtol=1e-5, atol=1e-5)

    # KerasHub multimodal preprocessors build token id lists that mix Python
    # ints (special tokens) with `np.int32` scalars (tokenizer output).
    mixed_ids = [
        [1, np.int32(11126), np.int32(42), 49189],
        [1, np.int32(7), 2, 3],
    ]
    packed = _TokenIdPacker()(mixed_ids)
    assert ops.is_tensor(packed) and not isinstance(packed, np.ndarray)
    np.testing.assert_array_equal(
        packed, np.array([[1, 11126, 42, 49189], [1, 7, 2, 3]], "int32")
    )


def test_pr_d_numpy_ops_eager_and_traced():
    import inspect

    from keras.src import ops as src_ops
    from keras.src.ops.ops_test import OPS_MODULES
    from keras.src.ops.ops_test import op_functions_and_classes

    # 1. Backend signature & op consistency across all 6 Keras ops modules.
    for mod_name in OPS_MODULES:
        ops_mod = getattr(src_ops, mod_name)
        b_mod = getattr(backend.ops, mod_name)
        for op_fn, _ in op_functions_and_classes(ops_mod):
            name = op_fn.__name__
            if hasattr(ops_mod, f"_{name}") or name in (
                "view_as_complex",
                "view_as_real",
                "get_item",
            ):
                continue
            b_fn = getattr(b_mod, name, None)
            assert b_fn is not None, f"Missing op `{mod_name}.{name}`"
            if name != "multi_hot":
                assert inspect.signature(b_fn) == inspect.signature(op_fn), (
                    f"Signature mismatch on `{mod_name}.{name}`"
                )

    # 2. Eager vs traced ONNX parity across newly added numpy ops & bug fixes.
    f_a = np.array([[1.5, -2.0, 3.0], [0.5, 4.0, -1.5]], "float32")
    f_b = np.array([[0.5, 2.0, -1.0], [-1.5, 1.0, 2.5]], "float32")
    v3_a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], "float32")
    v3_b = np.array([[0.5, -1.0, 2.0], [1.5, 0.0, -2.0]], "float32")
    i_a = np.array([[12, 18, 0], [7, 15, 21]], "int32")
    i_b = np.array([[8, 24, 5], [14, 10, 6]], "int32")

    cases = [
        (lambda x, y: ops.hstack([x, y]), (f_a, f_b)),
        (lambda x: ops.nan_to_num(x), (np.array([True, False, True], "bool"),)),
        (
            lambda x: ops.bitwise_left_shift(x, 2),
            (np.array([1, 3, 5], "int8"),),
        ),
        (
            lambda x: ops.bitwise_right_shift(x, 1),
            (np.array([4, 8, 16], "uint16"),),
        ),
        (lambda x, y: ops.append(x, y, axis=1), (f_a, f_b)),
        (
            lambda x, w: ops.average(x, axis=1, weights=w),
            (f_a, np.array([1.0, 2.0, 3.0], "float32")),
        ),
        (
            ops.heaviside,
            (
                np.array([-1.5, 0.0, 2.0], "float32"),
                np.array([0.25, 0.5, 0.75], "float32"),
            ),
        ),
        (ops.logaddexp, (f_a, f_b)),
        (ops.logaddexp2, (f_a, f_b)),
        (ops.cross, (v3_a, v3_b)),
        (
            ops.kron,
            (
                np.array([[1.0, 2.0], [3.0, 4.0]], "float32"),
                np.array([[0.5, -1.0]], "float32"),
            ),
        ),
        (ops.lcm, (i_a, i_b)),
        (
            lambda x, y: ops.isin(x, y),
            (
                np.array([[1, 2, 3], [4, 5, 6]], "int32"),
                np.array([2, 6, 9], "int32"),
            ),
        ),
        (
            lambda x, y: ops.isin(x, y, invert=True),
            (np.array([1.0, 2.0, 3.0], "float32"), np.array([2.0], "float32")),
        ),
        (
            ops.ldexp,
            (
                np.array([1.5, -0.75, 0.0, 1e30], "float32"),
                np.array([3, -2, 10, -200], "int32"),
            ),
        ),
        (
            ops.nextafter,
            (
                np.array(
                    [
                        0.0,
                        -0.0,
                        1.0,
                        np.finfo("float32").tiny,
                        np.inf,
                        -np.inf,
                        np.nan,
                    ],
                    "float32",
                ),
                np.array(
                    [1.0, -1.0, 2.0, 0.0, -np.inf, np.inf, 1.0], "float32"
                ),
            ),
        ),
        (
            ops.nextafter,
            (
                np.array(
                    [0.0, 1.0, np.finfo("float16").tiny, np.inf, -np.inf],
                    "float16",
                ),
                np.array([1.0, 0.0, 0.0, -np.inf, np.inf], "float16"),
            ),
        ),
        (lambda x: ops.rot90(x, k=1), (f_a,)),
        (lambda x: ops.rot90(x, k=3), (f_a,)),
        (lambda x: ops.ptp(x, axis=1), (f_a,)),
        (
            lambda x: ops.diff(x, n=2, axis=1),
            (np.array([[1.0, 4.0, 9.0, 16.0]], "float32"),),
        ),
        (ops.sinc, (np.array([-1.0, -0.5, 0.0, 0.5, 2.0], "float32"),)),
        (ops.i0, (np.array([0.0, 1.0, 3.75, 6.0], "float32"),)),
        (lambda y: ops.trapezoid(y, dx=0.5, axis=1), (f_a,)),
        (
            lambda x: ops.vander(x, N=4, increasing=True),
            (np.array([1.0, 2.0, 3.0], "float32"),),
        ),
        (
            lambda x: ops.tri(ops.shape(x)[0], M=4, k=1, dtype="float32"),
            (np.zeros((3,), "float32"),),
        ),
        (
            lambda s, v: ops.searchsorted(s, v, side="right"),
            (
                np.array([1.0, 3.0, 5.0, 7.0], "float32"),
                np.array([[0.0, 3.0, 8.0]], "float32"),
            ),
        ),
        (
            ops.digitize,
            (
                np.array([0.2, 6.4, 3.0, 1.6], "float32"),
                np.array([0.0, 1.0, 2.5, 4.0, 10.0], "float32"),
            ),
        ),
        (
            lambda a, b: ops.select(
                [a > 1.0, a < 0.0], [a * 2.0, b], default=-1.0
            ),
            (f_a, f_b),
        ),
        (
            lambda idx: ops.unravel_index(idx, (3, 4)),
            (np.array([0, 5, 11], "int32"),),
        ),
        (
            lambda x, w: ops.bincount(x, weights=w, minlength=6),
            (
                np.array([0, 1, 1, 3, 2], "int32"),
                np.array([0.5, 1.0, 2.0, 1.5, 0.25], "float32"),
            ),
        ),
        (
            lambda x: ops.bincount(x, minlength=6),
            (np.array([0, 1, 1, 3, 2], "int32"),),
        ),
        (
            lambda idx, v: ops.scatter(idx, v, (5,)),
            (np.array([[1], [3], [1]], "int32"), np.array([2, 4, 5], "int32")),
        ),
        (
            lambda x: ops.histogram(x, bins=4, range=(0.0, 4.0)),
            (np.array([-1.0, 0.5, 1.5, 4.0, 9.0], "float32"),),
        ),
        (
            lambda x: ops.quantile(
                x, np.array([0.25, 0.75], "float32"), axis=1, keepdims=True
            ),
            (np.arange(12, dtype="float32").reshape(3, 4),),
        ),
        (
            lambda x: ops.percentile(
                x, np.array([25.0, 50.0], "float32"), axis=1, method="midpoint"
            ),
            (np.arange(12, dtype="float32").reshape(3, 4),),
        ),
        (
            lambda x: ops.median(x, axis=1),
            (np.arange(12, dtype="float32").reshape(3, 4),),
        ),
        (
            lambda x: ops.unique(
                x, return_index=True, return_inverse=True, return_counts=True
            ),
            (np.array([3, 1, 2, 1, 3, 2], "int32"),),
        ),
        (
            lambda x: ops.unique(x, size=5, fill_value=-1, return_counts=True),
            (np.array([3, 1, 2, 1], "int32"),),
        ),
        (
            lambda x: ops.unique(x),
            (np.array([True, False, True], "bool"),),
        ),
        (
            lambda x: ops.view(x, "int32"),
            (
                np.array(
                    [
                        [
                            1.0,
                            -2.5,
                            0.0,
                            -0.0,
                            np.finfo("float32").smallest_subnormal,
                        ]
                    ],
                    "float32",
                ),
            ),
        ),
        (
            lambda x: ops.view(x, "uint8"),
            (np.array([[0x0102, 0x0304]], "uint16"),),
        ),
        (
            lambda x: ops.view(x, "float32"),
            (np.array([[0, 0, 128, 63, 0, 0, 0, 192]], "uint8"),),
        ),
    ]

    for fn, args in cases:
        eager = fn(*args)
        traced, _ = run_traced(fn, *args)
        eager_list = (
            list(eager) if isinstance(eager, (list, tuple)) else [eager]
        )
        assert len(traced) == len(eager_list)
        for got, exp_raw in zip(traced, eager_list):
            exp = np.asarray(exp_raw)
            assert got.dtype == exp.dtype, f"dtype {got.dtype} != {exp.dtype}"
            assert got.shape == exp.shape, f"shape {got.shape} != {exp.shape}"
            if np.issubdtype(exp.dtype, np.floating):
                np.testing.assert_allclose(
                    got, exp, rtol=1e-4, atol=1e-4, equal_nan=True
                )
            else:
                np.testing.assert_array_equal(got, exp)

    # Window functions & vectorize eager checks + Unique guardrail check.
    np.testing.assert_allclose(
        ops.bartlett(6), np.bartlett(6).astype("float32"), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        ops.kaiser(6, 5.0),
        np.kaiser(6, 5.0).astype("float32"),
        rtol=1e-5,
        atol=1e-5,
    )
    vfn = ops.vectorize(lambda z: z + 1)
    np.testing.assert_array_equal(vfn(np.array([1, 2, 3])), np.array([2, 3, 4]))
    with pytest.raises(NotImplementedError, match="Unique"):
        numpy_ops.unique(placeholder((4,), "uint64"))


def test_pr_d_nn_core_and_random_ops_eager_and_traced():
    # 1. NN ops: sparsemax, multi_hot, psnr, depth_to_space, space_to_depth,
    # fold, adaptive_average_pool, adaptive_max_pool, ctc_loss, ctc_decode.
    logits = np.array(
        [[1.2, -0.5, 0.3, 2.1], [-0.2, 0.8, 0.8, -1.0]], "float32"
    )
    img1 = np.arange(32, dtype="float32").reshape(1, 4, 4, 2) / 32.0
    img2 = img1 + 0.05
    d2s_in = np.arange(32, dtype="float32").reshape(1, 2, 2, 8)
    patches = np.arange(36, dtype="float32").reshape(1, 4, 9)
    ctc_logits = np.array(
        [
            [
                [0.1, 2.0, 0.2, -1.0],
                [2.5, 0.1, 0.0, -0.5],
                [0.2, 0.1, 2.2, -0.3],
                [0.1, 0.2, 2.1, -0.4],
            ],
            [
                [2.0, 0.1, 0.2, -0.5],
                [0.1, 0.2, 0.3, 2.4],
                [1.8, 0.2, 0.1, -0.2],
                [0.0, 1.9, 0.2, -0.1],
            ],
        ],
        dtype="float32",
    )
    ctc_targets = np.array([[1, 2], [3, 1]], dtype="int32")
    ctc_tlen = np.array([2, 2], dtype="int32")
    ctc_olen = np.array([4, 4], dtype="int32")

    nn_cases = [
        (ops.sparsemax, (logits,)),
        (
            lambda x: ops.multi_hot(x, num_classes=5),
            (np.array([[1, 3], [0, 4]], "int32"),),
        ),
        (lambda a, b: ops.psnr(a, b, max_val=1.0), (img1, img2)),
        (
            lambda x: ops.depth_to_space(x, 2, data_format="channels_last"),
            (d2s_in,),
        ),
        (
            lambda x: ops.space_to_depth(x, 2, data_format="channels_last"),
            (np.arange(32, dtype="float32").reshape(1, 4, 4, 2),),
        ),
        (
            lambda x: nn_ops.fold(
                x, output_size=(4, 4), kernel_size=(2, 2), stride=1
            ),
            (patches,),
        ),
        (
            lambda x: nn_ops.unfold(
                x, kernel_size=(2, 3), dilation=(1, 2), padding=1, stride=(2, 1)
            ),
            (np.arange(120, dtype="float32").reshape(1, 2, 6, 10),),
        ),
        (
            lambda x: nn_ops.adaptive_average_pool(x, output_size=(2, 2)),
            (np.arange(72, dtype="float32").reshape(1, 6, 6, 2),),
        ),
        (
            lambda x: nn_ops.adaptive_max_pool(x, output_size=(2, 3)),
            (np.arange(72, dtype="float32").reshape(1, 6, 6, 2),),
        ),
        (ops.ctc_loss, (ctc_targets, ctc_logits, ctc_tlen, ctc_olen)),
        (
            lambda x, seq_len: ops.ctc_decode(x, seq_len, strategy="greedy"),
            (ctc_logits, ctc_olen),
        ),
    ]
    for fn, args in nn_cases:
        eager = fn(*args)
        traced, _ = run_traced(fn, *args)
        eager_list = (
            list(eager) if isinstance(eager, (list, tuple)) else [eager]
        )
        for got, exp_raw in zip(traced, eager_list):
            exp = np.asarray(exp_raw)
            assert got.dtype == exp.dtype and got.shape == exp.shape
            np.testing.assert_allclose(got, exp, rtol=1e-4, atol=1e-4)

    beam_dec, beam_sc = ops.ctc_decode(
        ctc_logits, ctc_olen, strategy="beam_search", beam_width=4, top_paths=2
    )
    assert np.asarray(beam_dec).shape == (2, 2, 4)
    assert np.asarray(beam_sc).shape == (2, 2)

    # 2. Core higher-order ops: scan, map, vectorized_map, associative_scan.
    xs_seq = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], "float32")
    init_c = np.array([0.5, -0.5], "float32")

    def scan_fn(c, xs):
        return ops.scan(lambda acc, el: (acc + el, acc * el), c, xs)

    def scan_rev_fn(c, xs):
        return ops.scan(
            lambda acc, el: (acc + el, acc + el), c, xs, reverse=True
        )

    for s_fn in (scan_fn, scan_rev_fn):
        e_c, e_y = s_fn(init_c, xs_seq)
        (t_c, t_y), _ = run_traced(s_fn, init_c, xs_seq)
        np.testing.assert_allclose(t_c, np.asarray(e_c), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(t_y, np.asarray(e_y), rtol=1e-5, atol=1e-5)

    for ho_fn in (
        lambda xs: ops.map(lambda row: row * 2.0 + 1.0, xs),
        lambda xs: ops.vectorized_map(
            lambda row: ops.sum(row, keepdims=True), xs
        ),
        lambda xs: ops.associative_scan(ops.add, xs, axis=0),
        lambda xs: ops.associative_scan(ops.add, xs, reverse=True, axis=0),
    ):
        e_out = np.asarray(ho_fn(xs_seq))
        (t_out,), _ = run_traced(ho_fn, xs_seq)
        np.testing.assert_allclose(t_out, e_out, rtol=1e-5, atol=1e-5)

    # 3. Random ops: shuffle, gamma, beta, binomial (eager & traced
    # shapes/bounds/dtypes).
    arr_shuf = np.arange(12, dtype="float32").reshape(4, 3)
    e_shuf = np.asarray(keras.random.shuffle(arr_shuf, axis=0, seed=7))
    (t_shuf,), _ = run_traced(
        lambda z: keras.random.shuffle(z, axis=0, seed=7), arr_shuf
    )
    assert e_shuf.shape == (4, 3) and t_shuf.shape == (4, 3)
    np.testing.assert_array_equal(np.sort(t_shuf, axis=0), arr_shuf)

    for r_fn, arg, check_fn in [
        (
            lambda a: keras.random.gamma((32, 4), a, dtype="float32", seed=13),
            np.array([0.5, 1.5, 2.5, 0.8], "float32"),
            lambda out: np.all(out > 0.0),
        ),
        (
            lambda a: keras.random.beta(
                (32, 4), a, 2.0, dtype="float32", seed=17
            ),
            np.array([0.5, 1.5, 2.5, 0.8], "float32"),
            lambda out: np.all((out >= 0.0) & (out <= 1.0)),
        ),
        (
            lambda p: keras.random.binomial(
                (32, 4), 10, p, dtype="float32", seed=19
            ),
            np.array([0.2, 0.5, 0.8, 1.0], "float32"),
            lambda out: np.all((out >= 0.0) & (out <= 10.0)),
        ),
    ]:
        e_r = np.asarray(r_fn(arg))
        (t_r,), _ = run_traced(r_fn, arg)
        assert e_r.shape == (32, 4) and t_r.shape == (32, 4)
        assert e_r.dtype == np.float32 and t_r.dtype == np.float32
        assert check_fn(e_r) and check_fn(t_r)


def test_pr_d_review_regressions(monkeypatch):
    from keras_onnxruntime.src.compiler import tracing as compiler_tensor

    assert {"associative_scan", "map", "scan", "vectorized_map"}.issubset(
        set(backend_ops.__all__)
    )

    # 1. Dynamic-length associative_scan with axis != 0 and axis-aware f.
    x_ax1 = placeholder((None, None, 2), "float32")
    row_mask = np.array([[[1.0]], [[1.0]], [[0.0]]], dtype="float32")

    def scan_ax1_fn(a, b):
        return ops.where(row_mask > 0.0, a + b, ops.maximum(a, b))

    out_ax1 = ops.associative_scan(scan_ax1_fn, x_ax1, axis=1)
    sess1, in1 = build_session([x_ax1], [out_ax1])
    for arr in (
        np.arange(24, dtype="float32").reshape(3, 4, 2) * 0.1 + 0.5,
        np.arange(6, dtype="float32").reshape(3, 1, 2),
        np.empty((3, 0, 2), dtype="float32"),
    ):
        (got1,) = run_session(sess1, in1, [arr])
        exp1 = np.asarray(ops.associative_scan(scan_ax1_fn, arr, axis=1))
        np.testing.assert_allclose(got1, exp1, rtol=1e-5, atol=1e-5)

    x_ax_neg = placeholder((None, 3, None), "float32")
    mid_mask = np.array([[[1.0], [0.0], [1.0]]], dtype="float32")

    def scan_neg_fn(a, b):
        return ops.where(mid_mask > 0.0, a + b, ops.minimum(a, b))

    out_neg = ops.associative_scan(scan_neg_fn, x_ax_neg, axis=-1, reverse=True)
    sess_neg, in_neg = build_session([x_ax_neg], [out_neg])
    arr_neg = np.arange(24, dtype="float32").reshape(2, 3, 4) * 0.25
    (got_neg,) = run_session(sess_neg, in_neg, [arr_neg])
    exp_neg = np.asarray(
        ops.associative_scan(scan_neg_fn, arr_neg, axis=-1, reverse=True)
    )
    np.testing.assert_allclose(got_neg, exp_neg, rtol=1e-5, atol=1e-5)

    # 2. Eager & traced length-0 scan on bfloat16.
    bf_init = np.zeros((2,), dtype=ml_dtypes.bfloat16)
    bf_xs0 = np.empty((0, 2), dtype=ml_dtypes.bfloat16)
    e_c0, e_y0 = ops.scan(lambda c, el: (c + el, el * 2.0), bf_init, bf_xs0)
    assert e_c0.dtype == ml_dtypes.bfloat16 and np.asarray(e_y0).shape == (0, 2)
    assert np.asarray(e_y0).dtype == ml_dtypes.bfloat16
    c_ph = placeholder((2,), "bfloat16")
    xs_ph = placeholder((None, 2), "bfloat16")
    sess_bf0, in_bf0 = build_session(
        [c_ph, xs_ph], ops.scan(lambda c, el: (c + el, el * 2.0), c_ph, xs_ph)
    )
    t_c0, t_y0 = run_session(sess_bf0, in_bf0, [bf_init, bf_xs0])
    assert t_c0.dtype == ml_dtypes.bfloat16 and t_y0.shape == (0, 2)
    assert t_y0.dtype == ml_dtypes.bfloat16

    # 3. Dynamic empty (None,) -> (0,) bincount, histogram, segment_min.
    bc_ph = placeholder((None,), "int32")
    sess_bc, in_bc = build_session([bc_ph], [ops.bincount(bc_ph, minlength=4)])
    np.testing.assert_array_equal(
        run_session(sess_bc, in_bc, [np.empty((0,), "int32")])[0],
        np.zeros((4,), "int32"),
    )
    np.testing.assert_array_equal(
        run_session(sess_bc, in_bc, [np.array([1, 3, 1], "int32")])[0],
        np.array([0, 2, 0, 1], "int32"),
    )

    h_ph = placeholder((None,), "float32")
    sess_h, in_h = build_session([h_ph], list(ops.histogram(h_ph, bins=4)))
    hc0, he0 = run_session(sess_h, in_h, [np.empty((0,), "float32")])
    exp_hc0, exp_he0 = np.histogram(np.empty((0,), "float32"), bins=4)
    np.testing.assert_array_equal(hc0, exp_hc0)
    np.testing.assert_allclose(he0, exp_he0, rtol=1e-5, atol=1e-5)

    # 4. Symbolic ops.view rejects unsupported float64 cleanly instead of
    # mis-encoding.
    with pytest.raises(NotImplementedError, match="float64"):
        numpy_ops.view(placeholder((4,), "float64"), "uint64")
    with monkeypatch.context() as mp:
        mp.setattr(keras.src.backend.config, "x64_mode", lambda: "explicit_x64")
        with pytest.raises(NotImplementedError, match="float64"):
            numpy_ops.view(placeholder((4,), "uint64"), "float64")
    (v_i32,), _ = run_traced(
        lambda z: ops.view(z, "uint8"), np.array([[1, 2]], "int32")
    )
    assert v_i32.shape == (1, 8) and v_i32.dtype == np.uint8
    np.testing.assert_array_equal(
        v_i32, np.array([[1, 2]], "int32").view("uint8")
    )
    sess_i64, in_i64 = build_session(
        [ph := placeholder((None, 2), "int64")], [ops.view(ph, "uint8")]
    )
    (v_i64,) = run_session(sess_i64, in_i64, [np.array([[1, 2]], "int64")])
    np.testing.assert_array_equal(
        v_i64, np.array([[1, 2]], "int64").view("uint8")
    )

    sd_ph = placeholder((None,), "float32")
    ss_ph = placeholder((None,), "int32")
    sess_sm0, in_sm0 = build_session(
        [sd_ph, ss_ph], [ops.segment_min(sd_ph, ss_ph)]
    )
    (sm0_out,) = run_session(
        sess_sm0,
        in_sm0,
        [np.empty((0,), "float32"), np.empty((0,), "int32")],
    )
    assert sm0_out.shape == (0,) and sm0_out.dtype == np.float32

    # 5. CUDA ScatterElements lowering preserves INT_MAX & >2**24 int32
    # precision.
    monkeypatch.setattr(compiler_tensor, "_uses_cuda_ep", lambda: True)
    seg_d = np.array([2147483647, 50000003, 50000001], "int32")
    seg_ids = np.array([1, 2, 2], "int32")
    (seg_out,), _ = run_traced(
        lambda d, s: ops.segment_min(d, s, num_segments=4), seg_d, seg_ids
    )
    assert seg_out.dtype == np.int32
    np.testing.assert_array_equal(
        seg_out,
        np.array([2147483647, 2147483647, 50000001, 2147483647], "int32"),
    )

    seg_2d = np.array([[2147483647, 5], [50000003, 9], [50000001, 2]], "int32")
    (seg2_out,), _ = run_traced(
        lambda d, s: ops.segment_min(d, s, num_segments=4), seg_2d, seg_ids
    )
    np.testing.assert_array_equal(
        seg2_out,
        np.array(
            [
                [2147483647, 2147483647],
                [2147483647, 5],
                [50000001, 2],
                [2147483647, 2147483647],
            ],
            "int32",
        ),
    )

    (sc_out,), _ = run_traced(
        lambda i, v: ops.scatter(i, v, (2, 3)),
        np.array([[0, -1], [1, 1], [0, 2]], "int32"),
        np.array([100000003, 7, 2], "int32"),
    )
    np.testing.assert_array_equal(
        sc_out, np.array([[0, 0, 100000005], [0, 7, 0]], "int32")
    )


def test_traced_passthrough_ops_preserve_64bit_onnx_dtype():
    """Shape/layout/index ops keep `int64` ONNX dtype under `x64_mode='off'`."""
    x_np = np.arange(1, 7, dtype="int64").reshape(2, 3)
    idx_np = np.array([[2, 0, 1], [1, 2, 0]], dtype="int64")
    cases = [
        ("getitem_newaxis", lambda a, _: a[:, None]),
        ("slice", lambda a, _: ops.slice(a, [0, 0], [2, 2])),
        ("reshape", lambda a, _: ops.reshape(a, (3, 2))),
        ("transpose", lambda a, _: ops.transpose(a, (1, 0))),
        ("expand_dims", lambda a, _: ops.expand_dims(a, -1)),
        ("squeeze", lambda a, _: ops.squeeze(ops.expand_dims(a, -1), axis=-1)),
        ("split", lambda a, _: ops.split(a, 2, axis=0)[0]),
        ("repeat", lambda a, _: ops.repeat(a, 2, axis=1)),
        ("triu", lambda a, _: ops.triu(a)),
        ("tril", lambda a, _: ops.tril(a)),
        ("take_along_axis", lambda a, idx: ops.take_along_axis(a, idx, axis=1)),
        ("diagonal", lambda a, _: ops.diagonal(a)),
    ]
    for name, fn in cases:
        x_ph = placeholder((2, 3), "int64")
        idx_ph = placeholder((2, 3), "int64")
        out = fn(x_ph, idx_ph)
        assert out.dtype == "int64", (
            f"{name} changed traced dtype to {out.dtype}"
        )
        plus_one = ops.add(out, 1)
        sess, in_names = build_session([x_ph, idx_ph], [plus_one])
        (got,) = run_session(sess, in_names, [x_np, idx_np])
        assert got.dtype == np.int64, f"{name} executed with dtype {got.dtype}"


def test_binary_ops_preserve_narrow_dtype_with_python_scalars():
    """Python scalars stay weakly typed across binary ops (eager and traced)."""
    for dtype, scalar in [
        ("int8", 3),
        ("uint32", 3),
        ("float16", 1.5),
        ("bfloat16", 1.5),
    ]:
        np_dt = ml_dtypes.bfloat16 if dtype == "bfloat16" else np.dtype(dtype)
        arr = np.array([1, 2], dtype=np_dt)
        ph = placeholder((2,), dtype)
        for op_fn in (ops.kron, ops.dot):
            for left, right in ((arr, scalar), (scalar, arr)):
                eager = op_fn(left, right)
                assert keras.backend.standardize_dtype(eager.dtype) == dtype
            for left, right in ((ph, scalar), (scalar, ph)):
                traced_out = op_fn(left, right)
                assert traced_out.dtype == dtype
                sess, in_names = build_session([ph], [traced_out])
                (got,) = run_session(sess, in_names, [arr])
                assert got.dtype == np_dt

    for dtype in ("int8", "uint16"):
        arr = np.array([4, 6], dtype=dtype)
        ph = placeholder((2,), dtype)
        for left, right in ((arr, 3), (3, arr)):
            eager = ops.lcm(left, right)
            assert keras.backend.standardize_dtype(eager.dtype) == dtype
        for left, right in ((ph, 3), (3, ph)):
            traced_out = ops.lcm(left, right)
            assert traced_out.dtype == dtype
            sess, in_names = build_session([ph], [traced_out])
            (got,) = run_session(sess, in_names, [arr])
            assert got.dtype == np.dtype(dtype)

    for dtype in ("float16", "bfloat16"):
        np_dt = ml_dtypes.bfloat16 if dtype == "bfloat16" else np.dtype(dtype)
        arr = np.array([1.0, 2.0], dtype=np_dt)
        ph = placeholder((2,), dtype)
        for op_fn in (ops.divide_no_nan, ops.arctan2):
            for left, right in ((arr, 2.0), (2.0, arr)):
                eager = op_fn(left, right)
                assert keras.backend.standardize_dtype(eager.dtype) == dtype
            for left, right in ((ph, 2.0), (2.0, ph)):
                traced_out = op_fn(left, right)
                assert traced_out.dtype == dtype
                sess, in_names = build_session([ph], [traced_out])
                (got,) = run_session(sess, in_names, [arr])
                assert got.dtype == np_dt
        assert (
            keras.backend.standardize_dtype(ops.gammainc(arr, 2.0).dtype)
            == dtype
        )

    arr_i8 = np.array([1, 2], dtype="int8")
    assert (
        keras.backend.standardize_dtype(ops.tensordot(arr_i8, 3, axes=0).dtype)
        == "int8"
    )
    assert (
        keras.backend.standardize_dtype(ops.einsum("i,->i", arr_i8, 3).dtype)
        == "int8"
    )


_INTX_ROWS = [[1, 0, 2], [0, 3, 1]]
_INTX_BOTH = ("traced", "eager")
# name: (fn, input dtype, placeholder shapes, feeds, paths, result dtype at
# intx="int32", result dtype at intx="int64"). A `None` result dtype means
# tracing must refuse the input.
INTX_CASES = {
    "sum_int8": (
        lambda x: [ops.sum(x), ops.sum(x, axis=1)],
        "int8",
        [(2, 3)],
        [_INTX_ROWS],
        _INTX_BOTH,
        "int32",
        "int64",
    ),
    "prod_int16": (
        lambda x: ops.prod(x, axis=1),
        "int16",
        [(2, 3)],
        [_INTX_ROWS],
        _INTX_BOTH,
        "int32",
        "int64",
    ),
    "sum_uint8_static_and_dynamic": (
        lambda a, b: [ops.sum(a, axis=1), ops.sum(b)],
        "uint8",
        [(2, 3), (None, 3)],
        [_INTX_ROWS, _INTX_ROWS],
        _INTX_BOTH,
        "uint32",
        "uint64",
    ),
    "sum_uint64_refused": (
        lambda x: ops.sum(x, axis=1),
        "uint64",
        [(2, 3)],
        [_INTX_ROWS],
        ("traced",),
        None,
        None,
    ),
    "argmax_0d_traced": (
        ops.argmax,
        "float32",
        [()],
        [3.0],
        ("traced",),
        "int32",
        "int64",
    ),
    "argmax_flat_traced": (
        ops.argmax,
        "int8",
        [(2, 3)],
        [_INTX_ROWS],
        ("traced",),
        "int32",
        "int64",
    ),
    "argmax_axis1_traced": (
        lambda x: ops.argmax(x, axis=1),
        "int32",
        [(2, 3)],
        [_INTX_ROWS],
        ("traced",),
        "int32",
        "int64",
    ),
    "argmax_eager": (
        lambda x: ops.argmax(x, axis=1),
        "float32",
        [(2, 3)],
        [_INTX_ROWS],
        ("eager",),
        "int32",
        "int64",
    ),
    "argmin_axis1": (
        lambda x: ops.argmin(x, axis=1),
        "float32",
        [(2, 3)],
        [_INTX_ROWS],
        _INTX_BOTH,
        "int32",
        "int64",
    ),
    "argsort_traced": (
        ops.argsort,
        "int32",
        [(2, 3)],
        [_INTX_ROWS],
        ("traced",),
        "int32",
        "int64",
    ),
    "argsort_eager": (
        ops.argsort,
        "int8",
        [(2, 3)],
        [_INTX_ROWS],
        ("eager",),
        "int32",
        "int64",
    ),
    "count_nonzero_eager": (
        lambda x: ops.count_nonzero(x, axis=1),
        "int8",
        [(2, 3)],
        [_INTX_ROWS],
        ("eager",),
        "int32",
        "int64",
    ),
    "count_nonzero_traced": (
        lambda x: ops.count_nonzero(x, axis=1),
        "int8",
        [(2, 3)],
        [_INTX_ROWS],
        ("traced",),
        "int32",
        "int64",
    ),
    "trace": (
        ops.trace,
        "int8",
        [(3, 3)],
        [_INTX_ROWS + [[2, 1, 0]]],
        _INTX_BOTH,
        "int32",
        "int64",
    ),
    # The ops below do not follow `intx` on the Keras reference backends.
    "size_dynamic_traced": (
        ops.size,
        "float32",
        [(None, 3)],
        [_INTX_ROWS],
        ("traced",),
        "int32",
        "int32",
    ),
    "searchsorted": (
        ops.searchsorted,
        "int32",
        [(4,), (3,)],
        [[0, 1, 1, 2], [1, 0, 2]],
        _INTX_BOTH,
        "int32",
        "int32",
    ),
    "digitize_two_bins_and_one_bin": (
        lambda x: [ops.digitize(x, [1, 2]), ops.digitize(x, [1])],
        "int32",
        [(2, 3)],
        [_INTX_ROWS],
        _INTX_BOTH,
        "int32",
        "int32",
    ),
    "ctc_decode_greedy_indices": (
        lambda x: ops.ctc_decode(x, [4], strategy="greedy")[0],
        "float32",
        [(1, 4, 3)],
        [[[[1, 7, 2], [6, 3, 1], [2, 2, 6], [1, 8, 1]]]],
        _INTX_BOTH,
        "int32",
        "int32",
    ),
}


@pytest.mark.parametrize("name", INTX_CASES)
def test_integer_results_follow_intx_eager_and_traced(name):
    fn, dtype, shapes, feeds, paths, narrow_dt, wide_dt = INTX_CASES[name]
    arrays = [np.array(feed, dtype) for feed in feeds]

    def check(expected):
        phs = [placeholder(shape, dtype) for shape in shapes]
        if expected is None:
            with pytest.raises(NotImplementedError, match="ReduceSum"):
                fn(*phs)
            return
        traced = eager = None
        if "traced" in paths:
            outs = keras.tree.flatten(fn(*phs))
            traced, _ = run_graph(phs, outs, arrays)
            for out, got in zip(outs, traced):
                assert keras.backend.standardize_dtype(out.dtype) == expected
                assert keras.backend.standardize_dtype(got.dtype) == expected
        if "eager" in paths:
            eager = [np.asarray(e) for e in keras.tree.flatten(fn(*arrays))]
            for exp in eager:
                assert keras.backend.standardize_dtype(exp.dtype) == expected
        if traced is not None and eager is not None:
            for got, exp in zip(traced, eager):
                np.testing.assert_array_equal(got, exp)

    original = keras.config.intx()
    try:
        for intx, expected in (("int32", narrow_dt), ("int64", wide_dt)):
            keras.config.set_intx(intx)
            check(expected)
    finally:
        keras.config.set_intx(original)


def test_intx_result_narrows_downstream_in_eager_but_not_traced():
    """Characterizes today's behavior, tracked in a follow-up to issue #37.

    With `intx="int64"` an eager int64 result is capped back to int32 by the
    next op (`x64_mode="off"`), while a traced graph keeps int64.
    """
    x_np = np.array(_INTX_ROWS, "int32")
    original = keras.config.intx()
    keras.config.set_intx("int64")
    try:
        x = placeholder((2, 3), "int32")
        out = ops.add(ops.argmax(x, axis=1), 1)
        (got,), _ = run_graph([x], [out], [x_np])
        eager = np.asarray(ops.add(ops.argmax(x_np, axis=1), 1))
    finally:
        keras.config.set_intx(original)
    assert out.dtype == "int64" and got.dtype == np.int64
    assert eager.dtype == np.int32
    np.testing.assert_array_equal(got, eager)
