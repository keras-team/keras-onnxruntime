"""Symbolic tensors for op-level ONNX tracing.

Every backend op has two paths. With NumPy inputs it computes eagerly. With
an `ONNXKerasTensor` input it records an ONNX node instead and returns a new
`ONNXKerasTensor`. Calling a Keras model on placeholders therefore leaves
behind the full graph of the ops it ran, whatever kind of model it is.
"""

import contextlib
import importlib

import ml_dtypes
import numpy as np
from keras.src.backend.common import standardize_dtype
from onnx import helper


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
    """Returns symbolic tensors from enclosing scopes referenced by `subgraphs`."""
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


class ONNXKerasTensor:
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

    # The default `==` compares identity and returns a Python bool, which a
    # model would then trace as a constant. Comparison ops do not exist yet,
    # so fail instead. `!=` is covered too: Python derives it from `==`.
    # `None` is exempt: Keras checks `None in shape`.
    def __eq__(self, other):
        if other is None:
            return False
        if not (
            isinstance(other, (bool, int, float, list, tuple))
            or hasattr(other, "dtype")
        ):
            return NotImplemented
        return self._numpy_ops().equal(self, other)

    def __ne__(self, other):
        if other is None:
            return True
        if not (
            isinstance(other, (bool, int, float, list, tuple))
            or hasattr(other, "dtype")
        ):
            return NotImplemented
        return self._numpy_ops().not_equal(self, other)

    __hash__ = object.__hash__

    # Without this, `ndarray + tensor` would be broadcast by NumPy element by
    # element instead of reaching `__radd__`.
    __array_ufunc__ = None

    # The op modules import this one, so they are imported lazily here.
    def _numpy_ops(self):
        from keras_onnxruntime.src import numpy as numpy_ops

        return numpy_ops

    def __add__(self, other):
        return self._numpy_ops().add(self, other)

    def __radd__(self, other):
        return self._numpy_ops().add(other, self)

    def __sub__(self, other):
        return self._numpy_ops().subtract(self, other)

    def __rsub__(self, other):
        return self._numpy_ops().subtract(other, self)

    def __mul__(self, other):
        return self._numpy_ops().multiply(self, other)

    def __rmul__(self, other):
        return self._numpy_ops().multiply(other, self)

    def __truediv__(self, other):
        return self._numpy_ops().divide(self, other)

    def __rtruediv__(self, other):
        return self._numpy_ops().divide(other, self)

    def __floordiv__(self, other):
        return self._numpy_ops().floor_divide(self, other)

    def __rfloordiv__(self, other):
        return self._numpy_ops().floor_divide(other, self)

    def __mod__(self, other):
        return self._numpy_ops().mod(self, other)

    def __rmod__(self, other):
        return self._numpy_ops().mod(other, self)

    def __pow__(self, other):
        return self._numpy_ops().power(self, other)

    def __rpow__(self, other):
        return self._numpy_ops().power(other, self)

    def __matmul__(self, other):
        return self._numpy_ops().matmul(self, other)

    def __rmatmul__(self, other):
        return self._numpy_ops().matmul(other, self)

    def __neg__(self):
        return self._numpy_ops().negative(self)

    def __abs__(self):
        return self._numpy_ops().abs(self)

    def __lt__(self, other):
        return self._numpy_ops().less(self, other)

    def __le__(self, other):
        return self._numpy_ops().less_equal(self, other)

    def __gt__(self, other):
        return self._numpy_ops().greater(self, other)

    def __ge__(self, other):
        return self._numpy_ops().greater_equal(self, other)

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


def _getitem_symbolic(x, key):
    """Lowers Python indexing (`int`, `slice`, `...`, `None`) to ONNX ops."""
    import builtins

    if is_symbolic(key):
        if key.dtype == "bool":
            raise NotImplementedError(
                "Boolean tensor indexing is not implemented yet for the "
                "onnxruntime backend."
            )
        if "int" not in key.dtype:
            raise ValueError(
                f"Index tensor must have an integer dtype, got {key.dtype}."
            )
        if x.ndim == 0:
            raise ValueError("Cannot index a 0-D tensor.")
        spec = ONNXKerasTensor(key.shape + x.shape[1:], x.dtype)
        return emit("Gather", [x, as_input(key, "int64")], spec, axis=0)

    if not is_symbolic(key) and hasattr(key, "numpy"):
        key = np.asarray(key)
    if isinstance(key, (list, np.ndarray)):
        arr = np.asarray(key)
        if arr.dtype == np.bool_:
            raise NotImplementedError(
                "Boolean indexing is not implemented yet for the "
                "onnxruntime backend."
            )
        if arr.ndim >= 1:
            raise NotImplementedError(
                "Fancy sequence/array indexing is not implemented yet for "
                "the onnxruntime backend."
            )
        if np.issubdtype(arr.dtype, np.integer):
            key = int(arr)

    raw_items = list(key) if isinstance(key, tuple) else [key]
    items = []
    spec_items = []
    has_symbolic_scalar = False
    for sub in raw_items:
        if not is_symbolic(sub) and hasattr(sub, "numpy"):
            sub = np.asarray(sub)
        if isinstance(sub, (bool, np.bool_)):
            raise NotImplementedError(
                "Boolean indexing is not implemented yet for the "
                "onnxruntime backend."
            )
        if isinstance(sub, (list, np.ndarray)):
            arr = np.asarray(sub)
            if arr.dtype == np.bool_:
                raise NotImplementedError(
                    "Boolean indexing is not implemented yet for the "
                    "onnxruntime backend."
                )
            if arr.ndim >= 1:
                raise NotImplementedError(
                    "Fancy sequence/array indexing is not implemented yet for "
                    "the onnxruntime backend."
                )
            if np.issubdtype(arr.dtype, np.integer):
                sub = int(arr)
        elif isinstance(sub, np.integer):
            sub = int(sub)

        if sub is Ellipsis or sub is None:
            items.append(sub)
            spec_items.append(sub)
        elif isinstance(sub, int):
            items.append(sub)
            spec_items.append(sub)
        elif is_symbolic(sub):
            if sub.ndim != 0 or "int" not in sub.dtype:
                raise NotImplementedError(
                    "Multi-axis indexing only supports 0-D integer symbolic "
                    "indices in the onnxruntime backend."
                )
            has_symbolic_scalar = True
            items.append(sub)
            spec_items.append(0)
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
            norm_slice = builtins.slice(start, stop, step)
            items.append(norm_slice)
            spec_items.append(
                builtins.slice(
                    0 if is_symbolic(start) else start,
                    None if is_symbolic(stop) else stop,
                    step,
                )
            )
        else:
            raise ValueError(f"Unsupported key type for array slice: `{key}`")

    if not has_symbolic_scalar:
        spec = keras_spec("numpy", "GetItem", x, tuple(spec_items))
    else:
        spec = None

    num_ellipses = sum(1 for item in items if item is Ellipsis)
    if num_ellipses > 1:
        raise ValueError(f"Slice should only have one ellipsis. Received: `{key}`")
    consumed = sum(1 for item in items if item is not Ellipsis and item is not None)
    if consumed > x.ndim:
        raise ValueError(
            f"Array has shape {x.shape} but slice has too many indices: `{key}`"
        )
    if num_ellipses == 1:
        pos = next(i for i, item in enumerate(items) if item is Ellipsis)
        fill = [builtins.slice(None, None, 1)] * (x.ndim - consumed)
        expanded = items[:pos] + fill + items[pos + 1 :]
    else:
        expanded = items + [builtins.slice(None, None, 1)] * (x.ndim - consumed)

    # 1) Slice all non-trivial slice axes in one ONNX `Slice` node.
    slice_axes, slice_starts, slice_ends, slice_steps = [], [], [], []
    sliced_shape = list(x.shape)
    gather_axes = []
    in_ax = 0
    for item in expanded:
        if item is None:
            continue
        if isinstance(item, builtins.slice):
            dim = x.shape[in_ax]
            if not (item.start is None and item.stop is None and item.step == 1):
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

    # 2) Gather single-index axes from highest axis to lowest so earlier axis
    #    indices stay valid.
    for ax, idx in reversed(gather_axes):
        next_shape = list(cur.shape)
        next_shape.pop(ax)
        cur = emit(
            "Gather",
            [cur, as_input(idx, "int64")],
            ONNXKerasTensor(next_shape, x.dtype),
            axis=ax,
        )

    # 3) Insert `None` (`newaxis`) dimensions in one `Unsqueeze` node.
    unsqueeze_axes = []
    out_ax = 0
    for item in expanded:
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
            spec if spec is not None else ONNXKerasTensor(out_shape, x.dtype),
        )
    return cur


def placeholder(shape, dtype):
    """Creates a graph input."""
    return ONNXKerasTensor(shape, dtype)


def is_symbolic(x):
    return isinstance(x, ONNXKerasTensor)


def any_symbolic(*xs):
    """Whether any argument, or any item of a list argument, is symbolic."""
    for x in xs:
        if isinstance(x, (list, tuple)):
            if any_symbolic(*x):
                return True
        elif is_symbolic(x):
            return True
    return False


def to_numpy_dtype(dtype):
    dt = standardize_dtype(dtype)
    if dt == "bfloat16":
        return ml_dtypes.bfloat16
    return np.dtype(dt)


def to_onnx_dtype(dtype):
    dt = standardize_dtype(dtype)
    if dt == "bfloat16":
        from onnx import TensorProto

        return TensorProto.BFLOAT16
    return helper.np_dtype_to_tensor_dtype(np.dtype(dt))


def constant(value, dtype):
    """A NumPy constant, ready to be used as a node input."""
    return np.asarray(value, dtype=None if dtype is None else to_numpy_dtype(dtype))


def as_input(x, dtype):
    """Prepares `x` as a node input of exactly `dtype`.

    ONNX ops do not promote types, so a symbolic tensor of another dtype gets
    a `Cast` node and anything else is converted to a constant of `dtype`.
    """
    dtype = standardize_dtype(dtype)
    if is_symbolic(x):
        if x.dtype == dtype:
            return x
        spec = ONNXKerasTensor(x.shape, dtype)
        return emit("Cast", [x], spec, to=to_onnx_dtype(dtype))
    return constant(x, dtype)


_FLOATS = {"float16", "float32", "float64"}
_ALL_INTS = {
    "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"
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
    "Erf": {"float16", "float32"},
    "Conv": {"float16", "float32"},
    "ConvTranspose": {"float16", "float32"},
    "MaxPool": {"int8", "uint8", "float16", "float32", "float64"},
    "AveragePool": {"float16", "float32"},
    "Pad": (_ALL_NUMERIC - {"int16", "uint16"}) | {"bool"},
    "Expand": _ALL_NUMERIC | {"bool"},
    "Tile": _ALL_NUMERIC | {"bool"},
    "Gather": _ALL_NUMERIC | {"bool", "bfloat16"},
    "GatherElements": _ALL_NUMERIC | {"bool"},
    "ScatterND": _ALL_NUMERIC | {"bool"},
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
    "MatMul": _ARITHMETIC_32_64,
    "Einsum": _FLOATS | {"int32", "int64"},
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
    "BitShift": {"uint8", "uint16", "uint32", "uint64"},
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
    "Resize": _FLOATS,
    "Multinomial": {"float16", "float32"},
    "RandomUniformLike": _FLOATS,
    "RandomNormalLike": _FLOATS,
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
                    op_type, cast_inputs, f32_specs, outer_deps=outer_deps, **attrs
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
    return emit_multi(op_type, inputs, [spec], outer_deps=outer_deps, **attrs)[0]


def emit_slice(x, starts, ends, axes, spec, steps=None):
    """Records `x[start:end:step]` along each of `axes`.

    A start or end of `None` means the natural boundary of that dimension in
    the direction of `step`.
    """
    int64_max = np.iinfo(np.int64).max
    int64_min = np.iinfo(np.int64).min
    if not any_symbolic(starts, ends):
        step_list = [1] * len(starts) if steps is None else [int(s) for s in steps]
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
        step_list = [1] * len(starts) if steps is None else [int(s) for s in steps]
        one_1d = constant([1], "int64")
        start_parts, end_parts = [], []
        for start, end, step in zip(starts, ends, step_list):
            if start is None:
                start_parts.append(constant([int64_max if step < 0 else 0], "int64"))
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
            else emit("Concat", start_parts, ONNXKerasTensor((n,), "int64"), axis=0)
        )
        ends_in = (
            end_parts[0]
            if n == 1
            else emit("Concat", end_parts, ONNXKerasTensor((n,), "int64"), axis=0)
        )
    else:
        starts_in = as_input(starts, "int64")
        ends_in = as_input(ends, "int64")
    axes_in = as_input(axes, "int64") if is_symbolic(axes) else constant(axes, "int64")
    inputs = [x, starts_in, ends_in, axes_in]
    if steps is not None:
        steps_in = as_input(steps, "int64") if is_symbolic(steps) else constant(steps, "int64")
        inputs.append(steps_in)
    return emit("Slice", inputs, spec)


def emit_shape(x):
    """Records the run-time shape of `x` as an int64 vector."""
    return emit("Shape", [x], ONNXKerasTensor((x.ndim,), "int64"))


def keras_spec(module, op_name, *args, **init_kwargs):
    """Output shape and dtype of a Keras op, from Keras's own inference.

    Asking the Keras operation class keeps traced shapes and dtype promotion
    identical to what every other backend reports. `keras.src.ops` imports
    this backend, so it is imported lazily.
    """
    ops_module = importlib.import_module(f"keras.src.ops.{module}")
    operation = getattr(ops_module, op_name)(**init_kwargs)
    return operation.compute_output_spec(*args)
