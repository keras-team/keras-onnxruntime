"""Symbolic tensors for op-level ONNX tracing.

Every backend op has two paths. With NumPy inputs it computes eagerly. With
an `ONNXKerasTensor` input it records an ONNX node instead and returns a new
`ONNXKerasTensor`. Calling a Keras model on placeholders therefore leaves
behind the full graph of the ops it ran, whatever kind of model it is.
"""

import contextlib
import importlib

import numpy as np
from onnx import helper

from keras.src.backend.common import KerasVariable
from keras.src.backend.common import standardize_dtype
from keras.src.backend.common.stateless_scope import get_stateless_scope
from keras.src.backend.common.stateless_scope import in_stateless_scope
from keras_onnxruntime.src.tensor import _TensorOpsMixin
from keras_onnxruntime.src.tensor import to_numpy_dtype

_NEXT_NODE_UID = 0
_TRACING_DEPTH = 0
_TRACING_PAUSED = 0


def current_node_uid():
    return _NEXT_NODE_UID


@contextlib.contextmanager
def tracing_scope():
    global _TRACING_DEPTH
    _TRACING_DEPTH += 1
    try:
        yield
    finally:
        _TRACING_DEPTH -= 1


@contextlib.contextmanager
def pause_tracing_scope():
    global _TRACING_PAUSED
    _TRACING_PAUSED += 1
    try:
        yield
    finally:
        _TRACING_PAUSED -= 1


def in_tracing_scope():
    if _TRACING_PAUSED > 0:
        return False
    if _TRACING_DEPTH > 0:
        return True
    from keras.src.backend.common.symbolic_scope import in_symbolic_scope

    return in_symbolic_scope()


class SubgraphSpec:
    """Traced ONNX subgraph (`If` branch or `Loop` body) built by `builder`."""

    def __init__(self, name, inputs, outputs, start_uid):
        self.name = name
        self.inputs = list(inputs)
        self.outputs = list(outputs)
        self.start_uid = start_uid


def collect_subgraph_outer_deps(*subgraphs):
    """Returns enclosing-scope symbolic tensors referenced by `subgraphs`."""
    deps = []
    seen_dep_ids = set()
    for sg in subgraphs:
        local_in_ids = {id(t) for t in sg.inputs}
        visited_nodes = set()
        stack = [t for t in sg.outputs if is_symbolic(t)]
        while stack:
            t = stack.pop()
            if t.node is None:
                if id(t) not in local_in_ids and id(t) not in seen_dep_ids:
                    seen_dep_ids.add(id(t))
                    deps.append(t)
                continue
            if t.node.uid < sg.start_uid:
                if id(t) not in seen_dep_ids:
                    seen_dep_ids.add(id(t))
                    deps.append(t)
                continue
            if id(t.node) in visited_nodes:
                continue
            visited_nodes.add(id(t.node))
            for inp in t.node.inputs:
                if inp is not None and is_symbolic(inp):
                    stack.append(inp)
            for ext in t.node.outer_deps:
                if is_symbolic(ext):
                    stack.append(ext)
    return deps


class Node:
    """One recorded ONNX node.

    `inputs` holds `ONNXKerasTensor`s (edges) and `np.ndarray`s (constants,
    which become initializers when the graph is built).
    """

    def __init__(self, op_type, inputs, attrs, outer_deps=()):
        global _NEXT_NODE_UID
        self.uid = _NEXT_NODE_UID
        _NEXT_NODE_UID += 1
        self.op_type = op_type
        self.inputs = list(inputs)
        self.attrs = attrs
        self.outer_deps = list(outer_deps)
        self.outputs = []


class ONNXKerasTensor(_TensorOpsMixin):
    """A tensor that is not computed yet.

    It is either a graph input (`node is None`) or output `index` of `node`.
    `shape` uses `None` for dimensions only known at run time.
    """

    sparse = False
    ragged = False

    def __init__(self, shape, dtype, node=None, index=0):
        self.shape = tuple(shape)
        self.dtype = standardize_dtype(dtype)
        self.node = node
        self.index = index

    @property
    def ndim(self):
        return len(self.shape)

    def __repr__(self):
        return f"<ONNXKerasTensor shape={self.shape}, dtype={self.dtype}>"

    def __array__(self, *args, **kwargs):
        raise ValueError(
            "A symbolic ONNXKerasTensor has no value and cannot be converted "
            "to a NumPy array."
        )

    def __bool__(self):
        raise TypeError(
            "A symbolic ONNXKerasTensor cannot be used as a Python bool."
        )

    __hash__ = object.__hash__

    # Without this, `ndarray + tensor` would be broadcast by NumPy element by
    # element instead of reaching `__radd__`.
    __array_ufunc__ = None

    def __and__(self, other):
        return self._numpy_ops().logical_and(self, other)

    def __rand__(self, other):
        return self._numpy_ops().logical_and(other, self)

    def __or__(self, other):
        return self._numpy_ops().logical_or(self, other)

    def __ror__(self, other):
        return self._numpy_ops().logical_or(other, self)

    def __invert__(self):
        return self._numpy_ops().logical_not(self)

    def __getitem__(self, key):
        return _getitem_symbolic(self, key)


def _static_broadcast_shape(shapes):
    if not shapes:
        return ()
    max_ndim = max(len(s) for s in shapes)
    padded = [(1,) * (max_ndim - len(s)) + tuple(s) for s in shapes]
    out = []
    for dims in zip(*padded):
        known = [d for d in dims if d is not None]
        non_unit = {d for d in known if d != 1}
        if len(non_unit) > 1:
            raise ValueError(
                f"Index shapes {shapes} could not be broadcast together."
            )
        if len(non_unit) == 1:
            out.append(next(iter(non_unit)))
        elif any(d is None for d in dims):
            out.append(None)
        else:
            out.append(1)
    return tuple(out)


def _broadcast_int64_indices(idx_items):
    tensors = [as_input(idx, "int64") for idx in idx_items]
    b_shape = _static_broadcast_shape([t.shape for t in tensors])
    if not any(is_symbolic(t) for t in tensors):
        b_arrs = np.broadcast_arrays(*tensors)
        return [np.asarray(a, dtype="int64") for a in b_arrs], b_shape
    if len(b_shape) == 0:
        return tensors, ()
    zero_scalar = constant(0, "int64")
    zero_bcast = emit(
        "Mul",
        [tensors[0], zero_scalar],
        ONNXKerasTensor(tensors[0].shape, "int64"),
    )
    for t in tensors[1:]:
        cur_sh = _static_broadcast_shape([zero_bcast.shape, t.shape])
        t_zero = emit(
            "Mul", [t, zero_scalar], ONNXKerasTensor(t.shape, "int64")
        )
        zero_bcast = emit(
            "Add", [zero_bcast, t_zero], ONNXKerasTensor(cur_sh, "int64")
        )
    out_tensors = []
    for t in tensors:
        if t.shape == b_shape and None not in b_shape:
            out_tensors.append(t)
        else:
            out_tensors.append(
                emit("Add", [t, zero_bcast], ONNXKerasTensor(b_shape, "int64"))
            )
    return out_tensors, b_shape


class _SymBoolMask2DPlus:
    __slots__ = ("nz", "rank")

    def __init__(self, nz, rank):
        self.nz = nz
        self.rank = rank


def _getitem_symbolic(x, key):
    """Lowers Python indexing to ONNX ops.

    Covers `int`, `slice`, `...`, `None`, fancy and bool indexing.
    """
    import builtins

    if not is_symbolic(key) and hasattr(key, "numpy"):
        key = np.asarray(key)
    if isinstance(key, tuple) or (
        isinstance(key, list)
        and builtins.any(
            isinstance(item, (slice, type(Ellipsis), type(None)))
            for item in key
        )
    ):
        raw_items = list(key)
    else:
        raw_items = [key]
    if not raw_items:
        return x

    # Pre-classify raw items so Ellipsis and 0-D boolean masks expand cleanly.
    parsed = []
    has_fancy_or_bool = False
    has_symbolic_scalar = False
    has_0d_bool = False
    for sub in raw_items:
        if not is_symbolic(sub) and hasattr(sub, "numpy"):
            sub = np.asarray(sub)
        if sub is Ellipsis or sub is None:
            parsed.append(("meta", sub))
        elif isinstance(sub, (bool, np.bool_)):
            has_fancy_or_bool = True
            has_0d_bool = True
            parsed.append(("bool0d", bool(sub)))
        elif isinstance(sub, np.integer):
            parsed.append(("int_scalar", int(sub)))
        elif isinstance(sub, int):
            parsed.append(("int_scalar", sub))
        elif isinstance(sub, (list, tuple, np.ndarray)):
            arr = (
                np.empty((0,), dtype="int64")
                if isinstance(sub, (list, tuple)) and len(sub) == 0
                else np.asarray(sub)
            )
            if arr.dtype == np.bool_:
                has_fancy_or_bool = True
                if arr.ndim == 0:
                    has_0d_bool = True
                    parsed.append(("bool0d", bool(arr)))
                else:
                    parsed.append(("bool_nd", arr))
            elif np.issubdtype(arr.dtype, np.integer):
                if arr.ndim == 0:
                    parsed.append(("int_scalar", int(arr)))
                else:
                    has_fancy_or_bool = True
                    parsed.append(("int_nd", arr.astype("int64", copy=False)))
            else:
                raise ValueError(
                    "Index sequence/array must have an integer or boolean "
                    f"dtype, got {arr.dtype}."
                )
        elif is_symbolic(sub):
            if sub.dtype == "bool":
                has_fancy_or_bool = True
                if sub.ndim == 0:
                    has_0d_bool = True
                    parsed.append(("bool0d", sub))
                else:
                    parsed.append(("bool_nd", sub))
            elif "int" in sub.dtype:
                if sub.ndim == 0:
                    has_symbolic_scalar = True
                    parsed.append(("int_sym0d", sub))
                else:
                    has_fancy_or_bool = True
                    parsed.append(("int_nd", sub))
            else:
                raise ValueError(
                    "Index tensor must have an integer or boolean dtype, "
                    f"got {sub.dtype}."
                )
        elif isinstance(sub, builtins.slice):
            if is_symbolic(sub.step):
                raise NotImplementedError(
                    "Symbolic slice step in `[]` indexing is not implemented "
                    "yet for the onnxruntime backend."
                )
            step = 1 if sub.step is None else int(sub.step)
            if step == 0:
                raise ValueError("slice step cannot be zero")
            if is_symbolic(sub.start):
                if sub.start.ndim != 0 or "int" not in sub.start.dtype:
                    raise ValueError(
                        "Symbolic slice start must be a 0-D integer tensor, "
                        f"got {sub.start}."
                    )
                start = sub.start
                has_symbolic_scalar = True
            else:
                start = None if sub.start is None else int(sub.start)
            if is_symbolic(sub.stop):
                if sub.stop.ndim != 0 or "int" not in sub.stop.dtype:
                    raise ValueError(
                        "Symbolic slice stop must be a 0-D integer tensor, "
                        f"got {sub.stop}."
                    )
                stop = sub.stop
                has_symbolic_scalar = True
            else:
                stop = None if sub.stop is None else int(sub.stop)
            parsed.append(("slice", builtins.slice(start, stop, step)))
        else:
            raise ValueError(f"Unsupported key type for array slice: `{key}`")

    num_ellipses = sum(
        1 for kind, val in parsed if kind == "meta" and val is Ellipsis
    )
    if num_ellipses > 1:
        raise ValueError(
            f"Slice should only have one ellipsis. Received: `{key}`"
        )

    def _axes_consumed(kind, val):
        if kind == "meta" or kind == "bool0d":
            return 0
        if kind == "bool_nd":
            return val.ndim
        return 1

    consumed = sum(_axes_consumed(k, v) for k, v in parsed)
    if consumed > x.ndim:
        if x.ndim == 0:
            raise ValueError("Cannot index a 0-D tensor.")
        raise ValueError(
            f"Array has shape {x.shape} but slice has too many indices: `{key}`"
        )

    full_slice = ("slice", builtins.slice(None, None, 1))
    if num_ellipses == 1:
        pos = next(
            i
            for i, (k, v) in enumerate(parsed)
            if k == "meta" and v is Ellipsis
        )
        parsed = (
            parsed[:pos]
            + [full_slice] * (x.ndim - consumed)
            + parsed[pos + 1 :]
        )
    else:
        parsed = parsed + [full_slice] * (x.ndim - consumed)

    # Fast path: basic slicing + 0-D scalar gathers + newaxis (zero extra
    # nodes).
    if not has_fancy_or_bool:
        items = [v for _, v in parsed]
        if not has_symbolic_scalar:
            spec_items = [0 if is_symbolic(v) else v for v in items]
            spec = keras_spec("numpy", "GetItem", x, tuple(spec_items))
        else:
            spec = None

        slice_axes, slice_starts, slice_ends, slice_steps = [], [], [], []
        sliced_shape = list(x.shape)
        gather_axes = []
        in_ax = 0
        for item in items:
            if item is None:
                continue
            if isinstance(item, builtins.slice):
                dim = x.shape[in_ax]
                if not (
                    item.start is None and item.stop is None and item.step == 1
                ):
                    slice_axes.append(in_ax)
                    slice_starts.append(item.start)
                    slice_ends.append(item.stop)
                    slice_steps.append(item.step)
                    if is_symbolic(item.start) or is_symbolic(item.stop):
                        sliced_shape[in_ax] = None
                    elif dim is not None:
                        sliced_shape[in_ax] = len(range(*item.indices(dim)))
            else:
                gather_axes.append((in_ax, item))
            in_ax += 1

        cur = x
        if slice_axes:
            cur = emit_slice(
                cur,
                slice_starts,
                slice_ends,
                slice_axes,
                ONNXKerasTensor(sliced_shape, x.dtype),
                steps=slice_steps,
            )
        for ax, idx in reversed(gather_axes):
            next_shape = list(cur.shape)
            next_shape.pop(ax)
            cur = emit(
                "Gather",
                [cur, as_input(idx, "int64")],
                ONNXKerasTensor(next_shape, x.dtype),
                axis=ax,
            )
        unsqueeze_axes = []
        out_ax = 0
        for item in items:
            if item is None:
                unsqueeze_axes.append(out_ax)
                out_ax += 1
            elif isinstance(item, builtins.slice):
                out_ax += 1
        if unsqueeze_axes:
            out_shape = list(cur.shape)
            for ax in unsqueeze_axes:
                out_shape.insert(ax, 1)
            cur = emit(
                "Unsqueeze",
                [cur, constant(unsqueeze_axes, "int64")],
                with_dtype(spec, x.dtype)
                if spec is not None
                else ONNXKerasTensor(out_shape, x.dtype),
            )
        return cur

    # General path: N-D integer fancy indexing and/or 0-D / N-D boolean masks.
    cur = x
    if has_0d_bool:
        unsq_axes = []
        cur_in_ax = 0
        new_parsed = []
        for kind, val in parsed:
            if kind == "bool0d":
                unsq_axes.append(cur_in_ax + len(unsq_axes))
                if is_symbolic(val):
                    b_1d = emit(
                        "Reshape",
                        [as_input(val, "bool"), constant([1], "int64")],
                        ONNXKerasTensor((1,), "bool"),
                    )
                    nz = emit(
                        "NonZero", [b_1d], ONNXKerasTensor((1, None), "int64")
                    )
                    idx_1d = emit(
                        "Squeeze",
                        [nz, constant([0], "int64")],
                        ONNXKerasTensor((None,), "int64"),
                    )
                    new_parsed.append(("int_nd", idx_1d))
                elif val:
                    new_parsed.append(("int_nd", np.array([0], dtype="int64")))
                else:
                    new_parsed.append(("int_nd", np.empty((0,), dtype="int64")))
            else:
                new_parsed.append((kind, val))
                cur_in_ax += _axes_consumed(kind, val)
        new_shape = list(cur.shape)
        for ax in unsq_axes:
            new_shape.insert(ax, 1)
        cur = emit(
            "Unsqueeze",
            [cur, constant(unsq_axes, "int64")],
            ONNXKerasTensor(new_shape, x.dtype),
        )
        parsed = new_parsed

    # Expand N-D boolean masks into per-axis 1-D integer index tensors.
    num_adv_raw = sum(
        1
        for k, _ in parsed
        if k in ("int_scalar", "int_sym0d", "int_nd", "bool_nd")
    )
    expanded = []
    in_ax = 0
    for kind, val in parsed:
        if kind == "meta":
            expanded.append(("newaxis", None))
        elif kind == "slice":
            expanded.append(("slice", val))
            in_ax += 1
        elif kind == "bool_nd":
            k_ndim = val.ndim
            for j in range(k_ndim):
                m_d = val.shape[j]
                x_d = cur.shape[in_ax + j]
                if m_d is not None and x_d is not None and m_d != x_d:
                    raise IndexError(
                        f"Boolean index did not match indexed tensor along "
                        f"axis {in_ax + j}: tensor dimension is {x_d} but "
                        f"boolean dimension is {m_d}."
                    )
            if not is_symbolic(val):
                nz_tuple = np.nonzero(val)
                for c_arr in nz_tuple:
                    expanded.append(("adv", np.asarray(c_arr, dtype="int64")))
            else:
                nz = emit(
                    "NonZero",
                    [as_input(val, "bool")],
                    ONNXKerasTensor((k_ndim, None), "int64"),
                )
                if k_ndim == 1:
                    expanded.append(
                        (
                            "adv",
                            emit(
                                "Squeeze",
                                [nz, constant([0], "int64")],
                                ONNXKerasTensor((None,), "int64"),
                            ),
                        )
                    )
                elif num_adv_raw == 1:
                    expanded.append(
                        ("adv_bool_pack", _SymBoolMask2DPlus(nz, k_ndim))
                    )
                    for _ in range(k_ndim - 1):
                        expanded.append(("adv_bool_cont", None))
                else:
                    for r in range(k_ndim):
                        row_r = emit_slice(
                            nz,
                            [r],
                            [r + 1],
                            [0],
                            ONNXKerasTensor((1, None), "int64"),
                        )
                        expanded.append(
                            (
                                "adv",
                                emit(
                                    "Squeeze",
                                    [row_r, constant([0], "int64")],
                                    ONNXKerasTensor((None,), "int64"),
                                ),
                            )
                        )
            in_ax += k_ndim
        else:
            dim = cur.shape[in_ax]
            if dim is not None and not is_symbolic(val):
                arr_v = np.asarray(val)
                if arr_v.size > 0 and (
                    np.any(arr_v < -dim) or np.any(arr_v >= dim)
                ):
                    raise IndexError(
                        f"Index out of bounds for axis {in_ax} with size {dim}."
                    )
            expanded.append(("adv", val))
            in_ax += 1

    # 1) Apply all non-trivial slices first.
    slice_axes, slice_starts, slice_ends, slice_steps = [], [], [], []
    sliced_shape = list(cur.shape)
    in_ax = 0
    for kind, item in expanded:
        if kind == "newaxis":
            continue
        if kind == "slice":
            dim = cur.shape[in_ax]
            if not (
                item.start is None and item.stop is None and item.step == 1
            ):
                slice_axes.append(in_ax)
                slice_starts.append(item.start)
                slice_ends.append(item.stop)
                slice_steps.append(item.step)
                if is_symbolic(item.start) or is_symbolic(item.stop):
                    sliced_shape[in_ax] = None
                elif dim is not None:
                    sliced_shape[in_ax] = len(range(*item.indices(dim)))
        in_ax += 1

    if slice_axes:
        cur = emit_slice(
            cur,
            slice_starts,
            slice_ends,
            slice_axes,
            ONNXKerasTensor(sliced_shape, x.dtype),
            steps=slice_steps,
        )

    # 2) Gather advanced-index axes.
    adv_positions = [
        i
        for i, (k, _) in enumerate(expanded)
        if k in ("adv", "adv_bool_pack", "adv_bool_cont")
    ]
    first_pos, last_pos = adv_positions[0], adv_positions[-1]
    contiguous = all(
        expanded[p][0] in ("adv", "adv_bool_pack", "adv_bool_cont")
        for p in range(first_pos, last_pos + 1)
    )

    adv_axes = []
    adv_items = []
    bool_pack = None
    in_ax = 0
    for kind, item in expanded:
        if kind == "newaxis":
            continue
        if kind == "adv":
            adv_axes.append(in_ax)
            adv_items.append(item)
        elif kind == "adv_bool_pack":
            adv_axes.append(in_ax)
            bool_pack = item
        elif kind == "adv_bool_cont":
            adv_axes.append(in_ax)
        in_ax += 1

    if bool_pack is not None:
        b_shape = (None,)
        coords = emit(
            "Transpose",
            [bool_pack.nz],
            ONNXKerasTensor((None, bool_pack.rank), "int64"),
            perm=[1, 0],
        )
        m_axes = len(adv_axes)
        rem_axes = [a for a in range(cur.ndim) if a not in set(adv_axes)]
        perm_in = adv_axes + rem_axes
        cur_perm = (
            cur
            if perm_in == list(range(cur.ndim))
            else emit(
                "Transpose",
                [cur],
                ONNXKerasTensor([cur.shape[p] for p in perm_in], x.dtype),
                perm=perm_in,
            )
        )
        rem_shape = [cur.shape[a] for a in rem_axes]
        cur = emit(
            "GatherND",
            [cur_perm, coords],
            ONNXKerasTensor((*b_shape, *rem_shape), x.dtype),
        )
        if contiguous and adv_axes[0] > 0:
            n_pre = adv_axes[0]
            perm_out = (
                list(range(1, 1 + n_pre))
                + [0]
                + list(range(1 + n_pre, 1 + len(rem_axes)))
            )
            cur = emit(
                "Transpose",
                [cur],
                ONNXKerasTensor([cur.shape[p] for p in perm_out], x.dtype),
                perm=perm_out,
            )
        del m_axes
    elif len(adv_axes) == 1:
        ax = adv_axes[0]
        idx_t = as_input(adv_items[0], "int64")
        b_shape = tuple(idx_t.shape)
        out_sh = tuple(cur.shape[:ax]) + b_shape + tuple(cur.shape[ax + 1 :])
        cur = emit(
            "Gather", [cur, idx_t], ONNXKerasTensor(out_sh, x.dtype), axis=ax
        )
    else:
        bcast_idxs, b_shape = _broadcast_int64_indices(adv_items)
        u_spec = ONNXKerasTensor(b_shape + (1,), "int64")
        parts = [
            emit("Unsqueeze", [b, constant([-1], "int64")], u_spec)
            for b in bcast_idxs
        ]
        coords = emit(
            "Concat",
            parts,
            ONNXKerasTensor(b_shape + (len(parts),), "int64"),
            axis=-1,
        )
        adv_set = set(adv_axes)
        rem_axes = [a for a in range(cur.ndim) if a not in adv_set]
        perm_in = adv_axes + rem_axes
        cur_perm = (
            cur
            if perm_in == list(range(cur.ndim))
            else emit(
                "Transpose",
                [cur],
                ONNXKerasTensor([cur.shape[p] for p in perm_in], x.dtype),
                perm=perm_in,
            )
        )
        rem_shape = [cur.shape[a] for a in rem_axes]
        cur = emit(
            "GatherND",
            [cur_perm, coords],
            ONNXKerasTensor((*b_shape, *rem_shape), x.dtype),
        )
        r_ndim = len(b_shape)
        if contiguous and adv_axes[0] > 0 and r_ndim > 0:
            n_pre = adv_axes[0]
            perm_out = (
                list(range(r_ndim, r_ndim + n_pre))
                + list(range(r_ndim))
                + list(range(r_ndim + n_pre, r_ndim + len(rem_axes)))
            )
            cur = emit(
                "Transpose",
                [cur],
                ONNXKerasTensor([cur.shape[p] for p in perm_out], x.dtype),
                perm=perm_out,
            )

    # 3) Insert `None` (`newaxis`) dimensions in one `Unsqueeze` node.
    r_ndim = len(b_shape)
    unsqueeze_axes = []
    if contiguous:
        cursor = 0
        seen_adv = False
        for kind, _ in expanded:
            if kind == "newaxis":
                unsqueeze_axes.append(cursor)
                cursor += 1
            elif kind == "slice":
                cursor += 1
            elif not seen_adv:
                cursor += r_ndim
                seen_adv = True
    else:
        cursor = r_ndim
        for kind, _ in expanded:
            if kind == "newaxis":
                unsqueeze_axes.append(cursor)
                cursor += 1
            elif kind == "slice":
                cursor += 1

    if unsqueeze_axes:
        out_shape = list(cur.shape)
        for ax in unsqueeze_axes:
            out_shape.insert(ax, 1)
        cur = emit(
            "Unsqueeze",
            [cur, constant(unsqueeze_axes, "int64")],
            ONNXKerasTensor(out_shape, x.dtype),
        )
    return cur


def placeholder(shape, dtype):
    """Creates a graph input."""
    return ONNXKerasTensor(shape, dtype)


def is_symbolic(x):
    if isinstance(x, ONNXKerasTensor):
        return True
    if isinstance(x, KerasVariable) and in_stateless_scope():
        val = get_stateless_scope().get_current_value(x)
        return isinstance(val, ONNXKerasTensor)
    return False


def any_symbolic(*xs):
    """Whether any argument, or any item of a list argument, is symbolic."""
    for x in xs:
        if isinstance(x, (list, tuple)):
            if any_symbolic(*x):
                return True
        elif is_symbolic(x):
            return True
    return False


def to_onnx_dtype(dtype):
    dt = standardize_dtype(dtype)
    if dt == "bfloat16":
        from onnx import TensorProto

        return TensorProto.BFLOAT16
    return helper.np_dtype_to_tensor_dtype(np.dtype(dt))


def constant(value, dtype):
    """A NumPy constant, ready to be used as a node input."""
    return np.asarray(
        value, dtype=None if dtype is None else to_numpy_dtype(dtype)
    )


def as_input(x, dtype):
    """Prepares `x` as a node input of exactly `dtype`.

    ONNX ops do not promote types, so a symbolic tensor of another dtype gets
    a `Cast` node and anything else is converted to a constant of `dtype`.
    """
    if isinstance(x, KerasVariable):
        x = x.value
    dtype = standardize_dtype(dtype)
    if is_symbolic(x):
        if x.dtype == dtype:
            return x
        spec = ONNXKerasTensor(x.shape, dtype)
        return emit("Cast", [x], spec, to=to_onnx_dtype(dtype))
    return constant(x, dtype)


def as_int64_1d(x):
    t = as_input(x, "int64")
    if is_symbolic(t):
        if t.shape == (1,):
            return t
        return emit(
            "Reshape",
            [t, constant([1], "int64")],
            ONNXKerasTensor((1,), "int64"),
        )
    return np.asarray(t, dtype="int64").reshape((1,))


def as_int64_scalar(x):
    t = as_input(x, "int64")
    if is_symbolic(t):
        if t.shape == ():
            return t
        return emit(
            "Reshape",
            [t, constant(np.zeros((0,), dtype="int64"), "int64")],
            ONNXKerasTensor((), "int64"),
        )
    return np.asarray(t, dtype="int64").reshape(())


_FLOATS = {"float16", "float32", "float64"}
_ALL_INTS = {
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
}
_ALL_NUMERIC = _FLOATS | _ALL_INTS
_ARITHMETIC_32_64 = _FLOATS | {"int32", "int64", "uint32", "uint64"}
_REDUCIBLE = _FLOATS | {"int32", "int64"}

# Input dtypes each op accepts in ONNX Runtime CPU at opset 18. An unsupported
# dtype would otherwise only fail later inside ONNX Runtime.
_SUPPORTED_DTYPES = {
    "Relu": _FLOATS | {"int8", "int32", "int64"},
    "Sigmoid": _FLOATS,
    "Softmax": _FLOATS,
    "LogSoftmax": _FLOATS,
    "Elu": _FLOATS,
    "Selu": _FLOATS,
    "LeakyRelu": _FLOATS,
    "Softplus": _FLOATS,
    "HardSigmoid": _FLOATS,
    "HardSwish": _FLOATS,
    "Exp": _FLOATS,
    "Log": _FLOATS,
    "Sqrt": _FLOATS,
    "Reciprocal": _FLOATS,
    "Sin": _FLOATS,
    "Cos": _FLOATS,
    "Tanh": _FLOATS,
    "Atan": {"float32"},
    "Tan": {"float32"},
    "Sinh": {"float32"},
    "Cosh": {"float32"},
    "Asin": {"float32"},
    "Acos": {"float32"},
    "Asinh": {"float32"},
    "Acosh": {"float32"},
    "Atanh": {"float32"},
    "Erf": {"float16", "float32"},
    "Conv": {"float16", "float32"},
    "ConvTranspose": {"float16", "float32"},
    "MaxPool": {"int8", "uint8", "float16", "float32", "float64"},
    "AveragePool": {"float16", "float32"},
    "Pad": (_ALL_NUMERIC - {"int16", "uint16"}) | {"bool"},
    "Expand": _ALL_NUMERIC | {"bool"},
    "Tile": _ALL_NUMERIC | {"bool"},
    "Gather": _ALL_NUMERIC | {"bool", "bfloat16"},
    "GatherND": _ALL_NUMERIC | {"bool", "bfloat16"},
    "GatherElements": _ALL_NUMERIC | {"bool"},
    "ScatterND": _ALL_NUMERIC | {"bool"},
    "NonZero": _ALL_NUMERIC | {"bool"},
    "OneHot": {"int64", "float16", "float32"},
    "LayerNormalization": _FLOATS,
    "BatchNormalization": _FLOATS,
    "ArgMax": {"int8", "uint8", "int32", "int64"} | _FLOATS,
    "ArgMin": {"int8", "uint8", "int32", "int64"} | _FLOATS,
    "CumSum": {"int32", "int64"} | _FLOATS,
    "Add": _ALL_NUMERIC,
    "Sub": _ALL_NUMERIC,
    "Mul": _ALL_NUMERIC,
    "Div": _ALL_NUMERIC,
    "Abs": _ALL_NUMERIC,
    "Sign": _ALL_NUMERIC | {"bfloat16"},
    "Pow": _FLOATS | {"int32", "int64"},
    "Max": _ARITHMETIC_32_64 | {"int8", "uint8"},
    "Min": _ARITHMETIC_32_64 | {"int8", "uint8"},
    "Clip": _ARITHMETIC_32_64 | {"int8", "uint8"},
    "MatMul": _ARITHMETIC_32_64 - {"float16"},
    "Einsum": (_FLOATS - {"float16"}) | {"int32", "int64"},
    "TopK": _FLOATS | {"int8", "uint8", "int16", "int32", "int64"},
    "Where": _FLOATS | {"int8", "uint8", "int32", "uint32", "int64"},
    "Equal": _ALL_NUMERIC | {"bool"},
    "Greater": _ALL_NUMERIC,
    "GreaterOrEqual": _ALL_NUMERIC,
    "Less": _ALL_NUMERIC,
    "LessOrEqual": _ALL_NUMERIC,
    "And": {"bool"},
    "Or": {"bool"},
    "Xor": {"bool"},
    "Not": {"bool"},
    "BitwiseAnd": _ALL_INTS,
    "BitwiseOr": _ALL_INTS,
    "BitwiseXor": _ALL_INTS,
    "BitwiseNot": _ALL_INTS,
    "BitShift": {"uint8", "uint32", "uint64"},
    "Range": {"int16", "int32", "int64", "float32", "float64"},
    "Trilu": _FLOATS | {"bool", "int32", "int64"},
    "ReduceSum": _REDUCIBLE,
    "ReduceProd": _REDUCIBLE,
    "ReduceMean": _REDUCIBLE,
    "ReduceMax": _REDUCIBLE | {"int8", "uint8"},
    "ReduceMin": _REDUCIBLE | {"int8", "uint8"},
    "ReduceLogSumExp": _ARITHMETIC_32_64,
    "Floor": _FLOATS,
    "Ceil": _FLOATS,
    "Round": _FLOATS,
    "IsNaN": _FLOATS,
    "IsInf": {"float32", "float64"},
    "Resize": {"int8", "uint8", "int32", "float16", "float32"},
    "Det": {"float32"},
    "DFT": _FLOATS,
    "Multinomial": {"float16", "float32"},
    "RandomUniformLike": _FLOATS,
    "RandomNormalLike": _FLOATS,
    "Unique": {"int8", "int64", "float16", "float32", "float64"},
}


def _upcast_low_prec_input(inp, low_dt):
    if inp is None or standardize_dtype(inp.dtype) != low_dt:
        return inp
    if is_symbolic(inp):
        return as_input(inp, "float32")
    # Keep large constant arrays (>= 1 KB) in their original low-precision
    # buffer so `builder` binds them zero-copy without doubling host memory.
    if inp.nbytes >= 1024:
        return emit(
            "Cast",
            [inp],
            ONNXKerasTensor(inp.shape, "float32"),
            to=to_onnx_dtype("float32"),
        )
    return inp.astype(np.float32)


def emit_multi(op_type, inputs, specs, outer_deps=(), **attrs):
    """Records a node with one output per entry of `specs`.

    Each spec is anything with a `shape` and a `dtype`.
    """
    inputs = [v.value if isinstance(v, KerasVariable) else v for v in inputs]
    supported = _SUPPORTED_DTYPES.get(op_type)
    if supported is not None and inputs:
        if op_type == "Where":
            checked_input = inputs[1]
        elif op_type == "OneHot":
            checked_input = inputs[2]
        else:
            checked_input = inputs[0]
        dtype = standardize_dtype(checked_input.dtype)
        if dtype not in supported:
            if dtype in ("bfloat16", "float16") and "float32" in supported:
                cast_inputs = [_upcast_low_prec_input(x, dtype) for x in inputs]
                f32_specs = [
                    ONNXKerasTensor(s.shape, "float32")
                    if standardize_dtype(s.dtype) == dtype
                    else s
                    for s in specs
                ]
                f32_outs = emit_multi(
                    op_type,
                    cast_inputs,
                    f32_specs,
                    outer_deps=outer_deps,
                    **attrs,
                )
                return [
                    emit(
                        "Cast",
                        [out],
                        ONNXKerasTensor(orig.shape, dtype),
                        to=to_onnx_dtype(dtype),
                    )
                    if standardize_dtype(orig.dtype) == dtype
                    else out
                    for out, orig in zip(f32_outs, specs)
                ]
            raise NotImplementedError(
                f"The ONNX `{op_type}` op does not support {dtype} inputs, so "
                "this operation is not implemented yet for that dtype in the "
                "onnxruntime backend."
            )
    node = Node(op_type, inputs, attrs, outer_deps=outer_deps)
    node.outputs = [
        ONNXKerasTensor(spec.shape, spec.dtype, node=node, index=i)
        for i, spec in enumerate(specs)
    ]
    return node.outputs


def emit(op_type, inputs, spec, outer_deps=(), **attrs):
    """Records a single-output node and returns its output tensor."""
    return emit_multi(op_type, inputs, [spec], outer_deps=outer_deps, **attrs)[
        0
    ]


def emit_slice(x, starts, ends, axes, spec, steps=None):
    """Records `x[start:end:step]` along each of `axes`.

    A start or end of `None` means the natural boundary of that dimension in
    the direction of `step`.
    """
    int64_max = np.iinfo(np.int64).max
    int64_min = np.iinfo(np.int64).min
    if not any_symbolic(starts, ends):
        step_list = (
            [1] * len(starts) if steps is None else [int(s) for s in steps]
        )
        norm_starts, norm_ends = [], []
        for start, end, step in zip(starts, ends, step_list):
            if start is None:
                norm_starts.append(int64_max if step < 0 else 0)
            else:
                norm_starts.append(int(start))
            if end is None:
                norm_ends.append(int64_min if step < 0 else int64_max)
            else:
                norm_ends.append(int(end))
        starts_in = constant(norm_starts, "int64")
        ends_in = constant(norm_ends, "int64")
    elif isinstance(starts, (list, tuple)):
        step_list = (
            [1] * len(starts) if steps is None else [int(s) for s in steps]
        )
        one_1d = constant([1], "int64")
        start_parts, end_parts = [], []
        for start, end, step in zip(starts, ends, step_list):
            if start is None:
                start_parts.append(
                    constant([int64_max if step < 0 else 0], "int64")
                )
            elif is_symbolic(start):
                start_parts.append(
                    emit(
                        "Reshape",
                        [as_input(start, "int64"), one_1d],
                        ONNXKerasTensor((1,), "int64"),
                    )
                )
            else:
                start_parts.append(constant([int(start)], "int64"))
            if end is None:
                end_parts.append(
                    constant([int64_min if step < 0 else int64_max], "int64")
                )
            elif is_symbolic(end):
                end_parts.append(
                    emit(
                        "Reshape",
                        [as_input(end, "int64"), one_1d],
                        ONNXKerasTensor((1,), "int64"),
                    )
                )
            else:
                end_parts.append(constant([int(end)], "int64"))
        n = len(start_parts)
        starts_in = (
            start_parts[0]
            if n == 1
            else emit(
                "Concat", start_parts, ONNXKerasTensor((n,), "int64"), axis=0
            )
        )
        ends_in = (
            end_parts[0]
            if n == 1
            else emit(
                "Concat", end_parts, ONNXKerasTensor((n,), "int64"), axis=0
            )
        )
    else:
        starts_in = as_input(starts, "int64")
        ends_in = as_input(ends, "int64")
    axes_in = (
        as_input(axes, "int64")
        if is_symbolic(axes)
        else constant(axes, "int64")
    )
    inputs = [x, starts_in, ends_in, axes_in]
    if steps is not None:
        steps_in = (
            as_input(steps, "int64")
            if is_symbolic(steps)
            else constant(steps, "int64")
        )
        inputs.append(steps_in)
    return emit("Slice", inputs, spec)


def emit_shape(x):
    """Records the run-time shape of `x` as an int64 vector."""
    return emit("Shape", [x], ONNXKerasTensor((x.ndim,), "int64"))


def _uses_cuda_ep():
    from keras_onnxruntime.src.compiler import providers

    try:
        resolved = providers.resolve_providers()
    except ImportError:
        return False
    return any(
        providers._provider_name(e) == "CUDAExecutionProvider" for e in resolved
    )


def _emit_scatter_elements_nd(data, indices, updates, spec, reduction):
    """Lowers `ScatterND` to `ScatterElements(axis=0)` for CUDA EP dtypes.

    ONNX Runtime's CUDA `ScatterElements` supports integer (`int8`..`uint64`)
    and `float64` atomic reductions natively, avoiding `float32` precision
    loss and `INT_MAX` overflow.
    """
    dt = standardize_dtype(spec.dtype)
    data = as_input(data, dt)
    updates = as_input(updates, dt)
    indices = as_input(indices, "int64")

    data_sh = emit_shape(data)
    idx_sh = emit_shape(indices)
    r_ndim = len(data.shape)
    k_dims = int(indices.shape[-1])
    zero_i64 = constant(0, "int64")
    one_i64 = constant([1], "int64")

    if len(indices.shape) <= 1:
        p_1 = one_i64
    else:
        lead_len = len(indices.shape) - 1
        lead_sh = emit_slice(
            idx_sh,
            [0],
            [lead_len],
            [0],
            ONNXKerasTensor((lead_len,), "int64"),
        )
        p_1 = emit(
            "ReduceProd",
            [lead_sh, constant([0], "int64")],
            ONNXKerasTensor((1,), "int64"),
            keepdims=1,
        )

    pk_sh = emit(
        "Concat",
        [p_1, constant([k_dims], "int64")],
        ONNXKerasTensor((2,), "int64"),
        axis=0,
    )
    idx_rows = emit(
        "Reshape", [indices, pk_sh], ONNXKerasTensor((None, k_dims), "int64")
    )

    flat_row = None
    for j in range(k_dims):
        dim_j = emit(
            "Gather",
            [data_sh, constant(j, "int64")],
            ONNXKerasTensor((), "int64"),
            axis=0,
        )
        col_j = emit(
            "Gather",
            [idx_rows, constant(j, "int64")],
            ONNXKerasTensor((None,), "int64"),
            axis=1,
        )
        is_neg = emit(
            "Less", [col_j, zero_i64], ONNXKerasTensor((None,), "bool")
        )
        norm_col = emit(
            "Where",
            [
                is_neg,
                emit("Add", [col_j, dim_j], ONNXKerasTensor((None,), "int64")),
                col_j,
            ],
            ONNXKerasTensor((None,), "int64"),
        )
        flat_row = (
            norm_col
            if flat_row is None
            else emit(
                "Add",
                [
                    emit(
                        "Mul",
                        [flat_row, dim_j],
                        ONNXKerasTensor((None,), "int64"),
                    ),
                    norm_col,
                ],
                ONNXKerasTensor((None,), "int64"),
            )
        )

    if k_dims == r_ndim:
        if r_ndim == 1:
            data_flat, idx_flat, upd_flat = data, flat_row, updates
            if len(updates.shape) != 1:
                upd_flat = emit(
                    "Reshape",
                    [updates, constant([-1], "int64")],
                    ONNXKerasTensor((None,), dt),
                )
            sc = emit(
                "ScatterElements",
                [data_flat, idx_flat, upd_flat],
                ONNXKerasTensor(data.shape, dt),
                axis=0,
                reduction=reduction,
            )
            return sc
        neg1 = constant([-1], "int64")
        data_flat = emit("Reshape", [data, neg1], ONNXKerasTensor((None,), dt))
        upd_flat = emit(
            "Reshape", [updates, neg1], ONNXKerasTensor((None,), dt)
        )
        sc_flat = emit(
            "ScatterElements",
            [data_flat, flat_row, upd_flat],
            ONNXKerasTensor((None,), dt),
            axis=0,
            reduction=reduction,
        )
        return emit("Reshape", [sc_flat, data_sh], spec)

    k_slice = emit_slice(
        data_sh, [0], [k_dims], [0], ONNXKerasTensor((k_dims,), "int64")
    )
    tail_slice = emit_slice(
        data_sh,
        [k_dims],
        [r_ndim],
        [0],
        ONNXKerasTensor((r_ndim - k_dims,), "int64"),
    )
    ax0 = constant([0], "int64")
    d_outer_1 = emit(
        "ReduceProd", [k_slice, ax0], ONNXKerasTensor((1,), "int64"), keepdims=1
    )
    tail_1 = emit(
        "ReduceProd",
        [tail_slice, ax0],
        ONNXKerasTensor((1,), "int64"),
        keepdims=1,
    )
    d2_sh = emit(
        "Concat", [d_outer_1, tail_1], ONNXKerasTensor((2,), "int64"), axis=0
    )
    u2_sh = emit(
        "Concat", [p_1, tail_1], ONNXKerasTensor((2,), "int64"), axis=0
    )
    i2_sh = emit(
        "Concat", [p_1, one_i64], ONNXKerasTensor((2,), "int64"), axis=0
    )
    data_2d = emit("Reshape", [data, d2_sh], ONNXKerasTensor((None, None), dt))
    upd_2d = emit(
        "Reshape", [updates, u2_sh], ONNXKerasTensor((None, None), dt)
    )
    idx_col = emit(
        "Reshape", [flat_row, i2_sh], ONNXKerasTensor((None, 1), "int64")
    )
    idx_2d = emit(
        "Expand", [idx_col, u2_sh], ONNXKerasTensor((None, None), "int64")
    )
    sc_2d = emit(
        "ScatterElements",
        [data_2d, idx_2d, upd_2d],
        ONNXKerasTensor((None, None), dt),
        axis=0,
        reduction=reduction,
    )
    return emit("Reshape", [sc_2d, data_sh], spec)


def emit_scatter_nd(data, indices, updates, spec, reduction="none"):
    """Emits `ScatterND`, routing CUDA EP gaps cleanly without integer loss.

    ONNX Runtime's CUDA `ScatterND` kernel only implements atomic reductions
    (`add`/`max`/`min`/`mul`) for `float16` and `float32`. On CUDA EP:
    - Integer (`int8`..`uint64`) and `float64` reductions lower to native
      `ScatterElements(axis=0)` (zero `float32` precision loss or `INT_MAX`
      overflow).
    - `bfloat16` routes losslessly through `float32` `ScatterND`.
    """
    dt = standardize_dtype(spec.dtype)
    if (
        reduction != "none"
        and dt not in ("float16", "float32")
        and _uses_cuda_ep()
    ):
        if dt not in ("bfloat16", "bool") and indices.shape[-1] is not None:
            return _emit_scatter_elements_nd(
                data, indices, updates, spec, reduction
            )
        f32_out = emit(
            "ScatterND",
            [
                as_input(data, "float32"),
                as_input(indices, "int64"),
                as_input(updates, "float32"),
            ],
            ONNXKerasTensor(spec.shape, "float32"),
            reduction=reduction,
        )
        return emit(
            "Cast",
            [f32_out],
            ONNXKerasTensor(spec.shape, dt),
            to=to_onnx_dtype(dt),
        )
    return emit(
        "ScatterND",
        [data, indices, updates],
        spec,
        reduction=reduction,
    )


def keras_spec(module, op_name, *args, **init_kwargs):
    """Output shape and dtype of a Keras op, from Keras's own inference.

    Asking the Keras operation class keeps traced shapes and dtype promotion
    identical to what every other backend reports. `keras.src.ops` imports
    this backend, so it is imported lazily.
    """
    ops_module = importlib.import_module(f"keras.src.ops.{module}")
    operation = getattr(ops_module, op_name)(**init_kwargs)
    return operation.compute_output_spec(*args)


def with_dtype(spec, dtype):
    """Keeps `spec`'s inferred shape(s) while binding the actual ONNX `dtype`.

    Under `x64_mode="off"`, Keras's `compute_output_spec` canonicalizes 64-bit
    dtypes to 32-bit, whereas ONNX shape/layout/indexing nodes preserve their
    input tensor's element type without casting.
    """
    dtype = standardize_dtype(dtype)
    if isinstance(spec, (list, tuple)):
        return [ONNXKerasTensor(s.shape, dtype) for s in spec]
    return ONNXKerasTensor(spec.shape, dtype)
