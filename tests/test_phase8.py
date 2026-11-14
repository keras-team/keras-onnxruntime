"""Phase 8: contractions, math, comparisons, conditionals, creation & indexing."""

import keras
import numpy as np
import onnx
import pytest
import scipy.special
from keras import ops

from keras_onnxruntime.src.compiler import placeholder

from .test_tracing import INTS
from .test_tracing import POSITIVE
from .test_tracing import SIGNED
from .test_tracing import X
from .test_tracing import Y
from .test_tracing import assert_same
from .tracing import run_graph

BOOLS_A = (INTS % 2 == 0)
BOOLS_B = (INTS % 3 == 0)
MAT_A = np.arange(12, dtype="float32").reshape(3, 4) * 0.25 - 1.0
MAT_B = np.arange(20, dtype="float32").reshape(4, 5) * 0.2 + 0.5


# name: (keras_fn, numpy_fn, inputs, expected_onnx_op)
PHASE_8_CASES = {
    # Contractions
    "einsum_batched_matmul": (
        lambda a, b: ops.einsum("bij,bjk->bik", a, b),
        lambda a, b: np.einsum("bij,bjk->bik", a, b),
        (X, np.transpose(Y, (0, 2, 1)).copy()),
        "Einsum",
    ),
    "einsum_ellipsis_heads": (
        lambda a, b: ops.einsum("...ij,...kj->...ik", a, b),
        lambda a, b: np.einsum("...ij,...kj->...ik", a, b),
        (X, Y),
        "Einsum",
    ),
    "einsum_three_operands": (
        lambda a, b, c: ops.einsum("bi,ij,jk->bk", a, b, c),
        lambda a, b, c: np.einsum("bi,ij,jk->bk", a, b, c),
        (X[:, :, 0], MAT_A, MAT_B),
        "Einsum",
    ),
    "einsum_diagonal": (
        lambda a: ops.einsum("bii->bi", a),
        lambda a: np.einsum("bii->bi", a),
        (np.arange(18, dtype="float32").reshape(2, 3, 3),),
        "Einsum",
    ),
    "einsum_explicit_dtype": (
        lambda a, b: ops.einsum("bij,bjk->bik", a, b, dtype="float64"),
        lambda a, b: np.einsum("bij,bjk->bik", a, b, dtype="float64"),
        (X, np.transpose(Y, (0, 2, 1)).copy()),
        "Einsum",
    ),
    "tensordot_int_axes": (
        lambda a, b: ops.tensordot(a, b, axes=2),
        lambda a, b: np.tensordot(a, b, axes=2),
        (X, np.ones((3, 4, 2), dtype="float32")),
        "Einsum",
    ),
    "tensordot_tuple_axes": (
        lambda a, b: ops.tensordot(a, b, axes=([2], [1])),
        lambda a, b: np.tensordot(a, b, axes=([2], [1])),
        (X, np.ones((5, 4, 2), dtype="float32")),
        "Einsum",
    ),
    "tensordot_list_negative_axes": (
        lambda a, b: ops.tensordot(a, b, axes=[[-1, -2], [1, 0]]),
        lambda a, b: np.tensordot(a, b, axes=((-1, -2), (1, 0))),
        (X, np.ones((3, 4, 2), dtype="float32")),
        "Einsum",
    ),
    "tensordot_outer_zero_axes": (
        lambda a, b: ops.tensordot(a, b, axes=0),
        lambda a, b: np.tensordot(a, b, axes=0),
        (X[:, 0, :2], Y[:, 0, :2]),
        "Einsum",
    ),
    "dot_2d": (
        ops.dot,
        np.dot,
        (MAT_A, MAT_B),
        "MatMul",
    ),
    "dot_3d_by_1d": (
        ops.dot,
        np.dot,
        (X, np.array([1.0, -0.5, 2.0, 0.25], dtype="float32")),
        "Einsum",
    ),
    "dot_3d_by_2d": (
        ops.dot,
        np.dot,
        (X, MAT_B),
        "Einsum",
    ),
    # Elementwise math
    "clip_both_bounds": (
        lambda a: ops.clip(a, -1.0, 1.5),
        lambda a: np.clip(a, -1.0, 1.5),
        (SIGNED,),
        "Clip",
    ),
    "clip_min_only": (
        lambda a: ops.clip(a, -0.5, None),
        lambda a: np.clip(a, -0.5, None),
        (SIGNED,),
        "Clip",
    ),
    "clip_max_only": (
        lambda a: ops.clip(a, None, 0.5),
        lambda a: np.clip(a, None, 0.5),
        (SIGNED,),
        "Clip",
    ),
    "clip_vector_bounds": (
        lambda a, lo, hi: ops.clip(a, lo, hi),
        lambda a, lo, hi: np.clip(a, lo, hi),
        (SIGNED, np.array([-2.0, -1.0, 0.0, 1.0], "float32"), np.array([0.0, 1.0, 2.0, 3.0], "float32")),
        "Max",
    ),
    "abs_float": (ops.abs, np.abs, (SIGNED,), "Abs"),
    "absolute_int": (ops.absolute, np.abs, (INTS - 10,), "Abs"),
    "sign_float": (ops.sign, np.sign, (SIGNED,), "Sign"),
    "sqrt": (ops.sqrt, np.sqrt, (POSITIVE,), "Sqrt"),
    "sqrt_int_promotes_to_float32": (
        ops.sqrt,
        lambda a: np.sqrt(a.astype("float32")),
        (INTS,),
        "Sqrt",
    ),
    "square": (ops.square, np.square, (SIGNED,), "Mul"),
    "square_bool_promotes_to_int32": (
        ops.square,
        lambda a: np.square(a.astype("int32")),
        (BOOLS_A,),
        "Mul",
    ),
    "power": (
        lambda a: ops.power(a, 2.5),
        lambda a: np.power(a, np.float32(2.5)),
        (POSITIVE,),
        "Pow",
    ),
    "dunder_pow_and_rpow": (
        lambda a: (a ** 2.0) + (2.0 ** a),
        lambda a: (a ** np.float32(2.0)) + (np.float32(2.0) ** a),
        (POSITIVE * 0.1,),
        "Pow",
    ),
    "reciprocal": (ops.reciprocal, np.reciprocal, (POSITIVE,), "Reciprocal"),
    "sin": (ops.sin, np.sin, (SIGNED,), "Sin"),
    "cos": (ops.cos, np.cos, (SIGNED,), "Cos"),
    "tanh": (ops.tanh, np.tanh, (SIGNED,), "Tanh"),
    "maximum": (ops.maximum, np.maximum, (SIGNED, X * 0.1), "Max"),
    "minimum": (ops.minimum, np.minimum, (SIGNED, X * 0.1), "Min"),
    "maximum_bool": (ops.maximum, np.maximum, (BOOLS_A, BOOLS_B), "Or"),
    "minimum_bool": (ops.minimum, np.minimum, (BOOLS_A, BOOLS_B), "And"),
    # Comparisons, logical, and where
    "equal": (ops.equal, np.equal, (INTS, INTS[::-1].copy()), "Equal"),
    "not_equal": (ops.not_equal, np.not_equal, (INTS, INTS[::-1].copy()), "Not"),
    "greater": (ops.greater, np.greater, (SIGNED, X * 0.1 - 1.0), "Greater"),
    "greater_equal": (ops.greater_equal, np.greater_equal, (INTS, INTS[::-1].copy()), "GreaterOrEqual"),
    "less": (ops.less, np.less, (SIGNED, X * 0.1 - 1.0), "Less"),
    "less_equal": (ops.less_equal, np.less_equal, (INTS, INTS[::-1].copy()), "LessOrEqual"),
    "greater_on_bools": (ops.greater, np.greater, (BOOLS_A, BOOLS_B), "Greater"),
    "logical_and": (ops.logical_and, np.logical_and, (BOOLS_A, BOOLS_B), "And"),
    "logical_or": (ops.logical_or, np.logical_or, (BOOLS_A, BOOLS_B), "Or"),
    "logical_not": (ops.logical_not, np.logical_not, (BOOLS_A,), "Not"),
    "logical_ops_on_ints": (
        lambda a, b: ops.logical_and(a, ops.logical_not(b)),
        lambda a, b: np.logical_and(a, np.logical_not(b)),
        (INTS % 2, INTS % 3),
        "And",
    ),
    "where_float": (
        ops.where,
        np.where,
        (BOOLS_A, X, -Y),
        "Where",
    ),
    "where_bool_values": (
        ops.where,
        np.where,
        (BOOLS_A, BOOLS_B, ~BOOLS_B),
        "Where",
    ),
    # Shape, broadcast, triangular, and like-constructors
    "broadcast_to_higher_rank": (
        lambda a: ops.broadcast_to(a, (2, 2, 3, 4)),
        lambda a: np.broadcast_to(a, (2, 2, 3, 4)),
        (X,),
        "Expand",
    ),
    "moveaxis_int": (
        lambda a: ops.moveaxis(a, 2, 1),
        lambda a: np.moveaxis(a, 2, 1),
        (X,),
        "Transpose",
    ),
    "moveaxis_tuple": (
        lambda a: ops.moveaxis(a, (0, 2), (2, 0)),
        lambda a: np.moveaxis(a, (0, 2), (2, 0)),
        (X,),
        "Transpose",
    ),
    "triu_default": (ops.triu, np.triu, (X,), "Trilu"),
    "triu_offset": (lambda a: ops.triu(a, k=1), lambda a: np.triu(a, k=1), (X,), "Trilu"),
    "tril_negative_offset": (lambda a: ops.tril(a, k=-1), lambda a: np.tril(a, k=-1), (X,), "Trilu"),
    "full_like": (
        lambda a: ops.full_like(a, 3.5),
        lambda a: np.full_like(a, 3.5),
        (X,),
        "Expand",
    ),
    "zeros_like": (ops.zeros_like, np.zeros_like, (INTS,), "Expand"),
    "ones_like": (
        lambda a: ops.ones_like(a, dtype="float32"),
        lambda a: np.ones_like(a, dtype="float32"),
        (INTS,),
        "Expand",
    ),
    # Math module ops
    "rsqrt": (
        ops.rsqrt,
        lambda a: 1.0 / np.sqrt(a),
        (POSITIVE,),
        "Reciprocal",
    ),
    "erf": (
        ops.erf,
        lambda a: scipy.special.erf(a).astype("float32"),
        (SIGNED,),
        "Erf",
    ),
    "logsumexp_axis": (
        lambda a: ops.logsumexp(a, axis=-1, keepdims=True),
        lambda a: scipy.special.logsumexp(a, axis=-1, keepdims=True).astype("float32"),
        (SIGNED,),
        "ReduceLogSumExp",
    ),
    "logsumexp_all_axes": (
        ops.logsumexp,
        lambda a: np.asarray(scipy.special.logsumexp(a), dtype="float32"),
        (SIGNED,),
        "ReduceLogSumExp",
    ),
}


@pytest.mark.parametrize(
    "keras_fn, numpy_fn, arrays, onnx_op",
    PHASE_8_CASES.values(),
    ids=PHASE_8_CASES.keys(),
)
def test_phase_8_op_eager_traced_and_onnx_valid(keras_fn, numpy_fn, arrays, onnx_op):
    expected = numpy_fn(*arrays)
    assert_same(keras_fn(*arrays), expected)

    inputs = [placeholder((None,) + a.shape[1:], a.dtype) for a in arrays]
    results, model = run_graph(inputs, keras_fn(*inputs), arrays)
    onnx.checker.check_model(model, full_check=True)
    assert_same(results, expected)
    assert onnx_op in {node.op_type for node in model.graph.node}


def test_top_k_eager_traced_tie_breaking_and_symbolic_k():
    ties = np.array([[5.0, 2.0, 5.0, 1.0, 5.0], [3.0, 3.0, 4.0, 3.0, 0.0]], "float32")
    eager_vals, eager_idx = ops.top_k(ties, k=3, sorted=True, is_stable=True)
    assert eager_idx.dtype == np.int32
    np.testing.assert_array_equal(eager_idx, np.array([[0, 2, 4], [2, 0, 1]], dtype="int32"))
    np.testing.assert_allclose(eager_vals, np.take_along_axis(ties, eager_idx, axis=-1))

    x = placeholder((None, 5), "float32")
    (traced_vals, traced_idx), model = run_graph([x], ops.top_k(x, k=3), [ties])
    onnx.checker.check_model(model, full_check=True)
    assert_same([traced_vals, traced_idx], [eager_vals, eager_idx])
    assert any(n.op_type == "TopK" for n in model.graph.node)

    # Symbolic `k` and k=0 edge case.
    k_sym = placeholder((), "int32")
    (dyn_vals, dyn_idx), dyn_model = run_graph(
        [x, k_sym], ops.top_k(x, k=k_sym), [ties, np.array(2, "int32")]
    )
    onnx.checker.check_model(dyn_model, full_check=True)
    assert_same([dyn_vals, dyn_idx], [eager_vals[:, :2], eager_idx[:, :2]])

    empty_v, empty_i = ops.top_k(ties, k=0)
    assert empty_v.shape == (2, 0) and empty_i.shape == (2, 0) and empty_i.dtype == np.int32


def test_symbolic_indexing_slices_gathers_and_unsqueezes():
    cases = [
        lambda t: t[:, 0, :],
        lambda t: t[..., -1],
        lambda t: t[:, None, :, None, :],
        lambda t: t[:, ::-1, 3:0:-2],
        lambda t: t[0, 1:3, -1],
    ]
    for fn in cases:
        x = placeholder((None, 3, 4), "float32")
        out = fn(x)
        results, model = run_graph([x], out, [X])
        onnx.checker.check_model(model, full_check=True)
        assert_same(results, [fn(X)])

    # Indexing with an integer tensor and with a 0-D symbolic scalar in a tuple.
    table = placeholder((5, 4), "float32")
    token_ids = placeholder((None, 3), "int32")
    gathered, model = run_graph(
        [table, token_ids],
        table[token_ids],
        [ np.arange(20, dtype="float32").reshape(5, 4), np.array([[0, 4, 2], [1, 3, 0]], "int32") ],
    )
    onnx.checker.check_model(model, full_check=True)
    assert gathered[0].shape == (2, 3, 4)

    scalar_idx = placeholder((), "int32")
    picked, model2 = run_graph(
        [table, scalar_idx],
        table[:, scalar_idx],
        [np.arange(20, dtype="float32").reshape(5, 4), np.array(2, "int32")],
    )
    onnx.checker.check_model(model2, full_check=True)
    np.testing.assert_array_equal(picked[0], np.arange(20, dtype="float32").reshape(5, 4)[:, 2])


def test_dynamic_slice_broadcast_to_arange_and_full():
    # Mirrors PositionEmbedding + causal mask construction on dynamic batch & seq_len.
    tokens = placeholder((None, None), "int32")
    pos_table = np.arange(60, dtype="float32").reshape(15, 4)

    batch, seq_len = ops.shape(tokens)
    pos_slice = ops.slice(pos_table, (2, 1), (seq_len, 3))
    pos_bcast = ops.broadcast_to(pos_slice, (batch, seq_len, 3))

    idx = ops.arange(seq_len, dtype="int32")
    causal = idx[:, None] >= idx[None, :]
    zeros_dyn = ops.zeros((batch, seq_len), dtype="float32")
    ones_dyn = ops.ones((batch, seq_len), dtype="int32")
    full_dyn = ops.full((batch, seq_len), 7.0)

    for b, s in ((2, 5), (1, 9), (0, 4)):
        feed = np.zeros((b, s), dtype="int32")
        results, model = run_graph(
            [tokens], [pos_bcast, causal, zeros_dyn, ones_dyn, full_dyn], [feed]
        )
        onnx.checker.check_model(model, full_check=True)
        assert_same(results[0], np.broadcast_to(pos_table[2 : 2 + s, 1:4], (b, s, 3)))
        i_np = np.arange(s, dtype="int32")
        assert_same(results[1], i_np[:, None] >= i_np[None, :])
        assert_same(results[2], np.zeros((b, s), dtype="float32"))
        assert_same(results[3], np.ones((b, s), dtype="int32"))
        assert_same(results[4], np.full((b, s), 7.0, dtype="float32"))


def test_reshape_with_zero_and_broadcast_to_validation():
    x = placeholder((None, 0), "float32")
    empty = np.zeros((2, 0), "float32")
    results, model = run_graph([x], ops.reshape(x, (0, 3)), [empty])
    onnx.checker.check_model(model, full_check=True)
    assert results[0].shape == (0, 3)

    y = placeholder((3, 4), "float32")
    with pytest.raises(ValueError, match="Cannot broadcast"):
        ops.broadcast_to(y, (3, 1))
    with pytest.raises(ValueError, match="smaller rank"):
        ops.broadcast_to(y, (4,))


def test_dunder_comparisons_and_logical_operators_on_symbolic_tensors():
    a = placeholder((None, 3), "float32")
    b = placeholder((None, 3), "float32")
    expr = ((a < b) | (a <= 0.0)) & (~(a > 2.0)) & (a >= -2.0) & (abs(a) < 2.5)
    va = np.array([[-1.0, 0.5, 3.0], [0.0, -2.5, 1.0]], "float32")
    vb = np.array([[0.0, 0.2, 4.0], [-1.0, 0.0, 2.0]], "float32")
    results, model = run_graph([a, b], expr, [va, vb])
    onnx.checker.check_model(model, full_check=True)
    expected = ((va < vb) | (va <= 0.0)) & (~(va > 2.0)) & (va >= -2.0) & (np.abs(va) < 2.5)
    assert_same(results, [expected])


def test_einsum_uppercase_and_implicit_equations_and_tensordot_validation():
    pa = placeholder((None, 3), "float32")
    pb = placeholder((3, 4), "float32")
    a = np.arange(6, dtype="float32").reshape(2, 3)
    b = np.arange(12, dtype="float32").reshape(3, 4)

    for eq in ("AB,BC->AC", "ij,jk", "...ij,...jk"):
        results, model = run_graph([pa, pb], ops.einsum(eq, pa, pb), [a, b])
        onnx.checker.check_model(model, full_check=True)
        assert_same(results, [np.einsum(eq, a, b)])

    with pytest.raises(ValueError, match="out of bounds"):
        ops.tensordot(pa, pb, axes=([5], [0]))
    with pytest.raises(ValueError, match="out of bounds"):
        ops.tensordot(pa, pb, axes=([-4], [0]))
    with pytest.raises(ValueError, match="Duplicate axes"):
        ops.tensordot(pa, pb, axes=([0, 0], [1, 1]))


def test_empty_batch_negative_axis_reductions_and_opset18_split():
    ph = placeholder((None, 3, 4), "float32")
    empty = np.zeros((0, 3, 4), "float32")
    outs = [
        ops.sum(ph, axis=-1, keepdims=False),
        ops.mean(ph, axis=-1, keepdims=True),
        ops.max(ph, axis=-1, keepdims=True),
        ops.min(ph, axis=-1, keepdims=True),
        ops.logsumexp(ph, axis=-1, keepdims=False),
        ops.logsumexp(ph, axis=-1, keepdims=True),
        *ops.split(ph, 2, axis=0),
    ]
    results, model = run_graph([ph], outs, [empty])
    onnx.checker.check_model(model, full_check=True)
    assert [r.shape for r in results] == [
        (0, 3),
        (0, 3, 1),
        (0, 3, 1),
        (0, 3, 1),
        (0, 3),
        (0, 3, 1),
        (0, 3, 4),
        (0, 3, 4),
    ]


def test_dynamic_slice_1d_starts_neg1_size_and_rank_validation():
    data = np.arange(20, dtype="float32").reshape(4, 5)
    pd = placeholder((None, 5), "float32")
    ps = placeholder((), "int32")
    pk = placeholder((), "int32")
    starts_vec = ops.stack([ps, ps])
    sliced = ops.slice(pd, starts_vec, [pk, -1])

    results, model = run_graph(
        [pd, ps, pk], sliced, [data, np.array(1, "int32"), np.array(2, "int32")]
    )
    onnx.checker.check_model(model, full_check=True)
    assert_same(results, [data[1:3, 1:]])

    with pytest.raises(ValueError, match="number of dimensions"):
        ops.slice(pd, [ps, ps], [2])
    with pytest.raises(ValueError, match="number of dimensions"):
        ops.slice(pd, [ps], [2, -1])


def test_symbolic_shape_tensor_functional_broadcast_and_4d_moveaxis():
    x = placeholder((None, 3, 4), "float32")
    shape_vec = ops.stack([ops.shape(x)[0], 12])
    reshaped, m1 = run_graph([x], ops.reshape(x, shape_vec), [X])
    onnx.checker.check_model(m1, full_check=True)
    assert_same(reshaped, [X.reshape(2, 12)])

    bcast_vec = ops.stack([ops.shape(x)[0], 2, 3, 4])
    bcasted, m2 = run_graph([x], ops.broadcast_to(ops.expand_dims(x, 1), bcast_vec), [X])
    onnx.checker.check_model(m2, full_check=True)
    assert_same(bcasted, [np.broadcast_to(X[:, None], (2, 2, 3, 4))])

    inp = keras.Input((1, 4))
    fm = keras.Model(inp, ops.broadcast_to(inp, (ops.shape(inp)[0], 3, 4)))
    for b in (2, 0):
        arr = np.ones((b, 1, 4), "float32")
        assert_same(fm.predict(arr, verbose=0), np.broadcast_to(arr, (b, 3, 4)))

    x4d = np.arange(120, dtype="float32").reshape(2, 3, 4, 5)
    p4d = placeholder((None, 3, 4, 5), "float32")
    moved, m3 = run_graph([p4d], ops.moveaxis(p4d, (0, 1), (2, 1)), [x4d])
    onnx.checker.check_model(m3, full_check=True)
    assert_same(moved, [np.moveaxis(x4d, (0, 1), (2, 1))])


def test_1d_and_0d_trilu_variable_indexing_arange_step_and_64bit_parity():
    v1d = np.array([1.0, 2.0, 3.0, 4.0], "float32")
    p1d = placeholder((None,), "float32")
    (tu, tl), m_tri = run_graph([p1d], [ops.triu(p1d), ops.tril(p1d, k=-1)], [v1d])
    onnx.checker.check_model(m_tri, full_check=True)
    assert_same([tu, tl], [np.triu(v1d), np.tril(v1d, k=-1)])

    with pytest.raises(ValueError, match="rank >= 1"):
        ops.triu(placeholder((), "float32"))
    with pytest.raises(ValueError, match="rank >= 1"):
        ops.tril(np.array(1.0, "float32"))

    v_idx = keras.Variable(1, dtype="int32")
    p2d = placeholder((None, 3), "float32")
    picked, _ = run_graph([p2d], p2d[:, v_idx], [MAT_A[:, :3]])
    assert_same(picked, [MAT_A[:, 1]])

    with pytest.raises(ValueError, match="cannot be zero"):
        ops.arange(0, placeholder((), "int32"), 0)

    lo = placeholder((), "float32")
    clipped_list, _ = run_graph([lo], ops.clip([0, 1, 2], lo, 2.0), [np.float32(0.8)])
    assert_same(clipped_list, [ops.clip([0, 1, 2], 0.8, 2.0)])

    inp_i32 = keras.Input((1,), dtype="int32")
    full_model = keras.Model(inp_i32, ops.full((2, 3), inp_i32[0, 0]))
    pred_full = full_model.predict(np.array([[5]], "int32"), verbose=0)
    assert pred_full.dtype == np.float32
    assert_same(pred_full, np.full((2, 3), 5.0, dtype="float32"))

    f16 = np.array([[1.0, 2.0, 4.0]], "float16")
    pf16 = placeholder((None, 3), "float16")
    rec_res, _ = run_graph([pf16], ops.reciprocal(pf16), [f16])
    assert_same(rec_res, [ops.reciprocal(f16)])
    assert rec_res[0].dtype == np.float16

    for val in (ops.sin(1.0), ops.sqrt(4.0), ops.rsqrt(4.0), ops.erf(0.5), ops.logsumexp([1.0, 2.0])):
        assert val.dtype == np.float32

    big = np.array([[2**40 + 7, 10]], dtype="int64")
    pbig = placeholder((None, 2), "int64")
    (r_add, r_max, r_pow), _ = run_graph(
        [pbig], [ops.add(pbig, 1), ops.maximum(pbig, 0), ops.power(pbig, 1)], [big]
    )
    assert_same([r_add, r_max, r_pow], [ops.add(big, 1), ops.maximum(big, 0), ops.power(big, 1)])
    assert r_add[0, 0] == 2**40 + 8
