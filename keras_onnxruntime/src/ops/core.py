import builtins
import functools
import inspect
import types

import numpy as np
from keras.src import tree
from keras.src.backend import config
from keras.src.backend.common import KerasVariable
from keras.src.backend.common import dtypes
from keras.src.backend.common import standardize_dtype
from keras.src.backend.common.dtypes import BIT64_TO_BIT32_DTYPE
from keras.src.backend.common.keras_tensor import KerasTensor
from keras.src.backend.common.stateless_scope import StatelessScope
from keras.src.backend.common.symbolic_scope import SymbolicScope

from ..compiler import tensor as tracing


def _is_keras_tensor(x):
    return x.__class__.__name__ == "KerasTensor"


def cap_to_32bit(dtype):
    dtype = standardize_dtype(dtype)
    if config.x64_mode() == "explicit_x64":
        return dtype
    return BIT64_TO_BIT32_DTYPE.get(dtype, dtype)


def convert_to_tensor(x, dtype=None, sparse=None, ragged=None):
    if sparse:
        raise ValueError(
            "Sparse tensors are not supported by the ONNX Runtime backend."
        )
    if ragged:
        raise ValueError(
            "Ragged tensors are not supported by the ONNX Runtime backend."
        )
    if x is None:
        raise ValueError("Cannot convert `None` to a tensor.")

    if _is_keras_tensor(x):
        return x

    if dtype is not None:
        dtype = cap_to_32bit(dtype)

    if tracing.is_symbolic(x):
        # Traced path: a dtype change becomes a `Cast` node.
        if dtype is None or x.dtype == dtype:
            return x
        return tracing.as_input(x, dtype)

    if isinstance(x, KerasVariable):
        val = x.value
        target_dt = cap_to_32bit(x.dtype) if dtype is None else dtype
        if tracing.is_symbolic(val):
            return val if val.dtype == target_dt else tracing.as_input(val, target_dt)
        np_dt = tracing.to_numpy_dtype(target_dt)
        return val if val.dtype == np_dt else val.astype(np_dt)

    if not is_tensor(x) and dtype == "bfloat16":
        return np.asarray(x).astype(tracing.to_numpy_dtype("bfloat16"))

    if dtype is None:
        if hasattr(x, "dtype"):
            dtype = cap_to_32bit(x.dtype)
        else:
            flat = tree.flatten(x)
            dtype = (
                dtypes.result_type(
                    *(getattr(v, "dtype", type(v)) for v in flat)
                )
                if flat
                else cap_to_32bit(config.floatx())
            )
    np_dt = tracing.to_numpy_dtype(dtype)
    if isinstance(x, np.ndarray) and x.dtype == np_dt:
        return x
    return np.array(x, dtype=np_dt)


def convert_to_numpy(x):
    if _is_keras_tensor(x):
        raise ValueError("Cannot convert a symbolic KerasTensor to a numpy array.")
    return np.asarray(x)


def is_tensor(x):
    if _is_keras_tensor(x) or tracing.is_symbolic(x):
        return True
    return isinstance(x, (np.ndarray, np.generic))

def shape(x):
    if tracing.is_symbolic(x) and None in x.shape:
        # Dimensions unknown while tracing are read from the graph at run
        # time. Known ones stay plain ints.
        dims = tracing.emit_shape(x)
        scalar = tracing.ONNXKerasTensor((), "int64")
        return tuple(
            tracing.emit("Gather", [dims, tracing.constant(i, "int64")], scalar, axis=0)
            if dim is None
            else dim
            for i, dim in enumerate(x.shape)
        )
    return x.shape

def cast(x, dtype):
    return convert_to_tensor(x, dtype=dtype)

def slice(inputs, start_indices, shape):
    shape_items = shape.tolist() if isinstance(shape, np.ndarray) else list(shape)
    if not tracing.any_symbolic(inputs, start_indices, shape_items):
        starts = [int(start) for start in start_indices]
        ends = [
            None if int(size) == -1 else start + int(size)
            for start, size in zip(starts, shape_items)
        ]
        index = tuple(builtins.slice(start, end) for start, end in zip(starts, ends))
        return convert_to_tensor(inputs)[index]

    x = inputs if tracing.is_symbolic(inputs) else convert_to_tensor(inputs)
    ndim = x.ndim
    if len(shape_items) != ndim:
        raise ValueError(
            "The number of dimensions in `inputs` must match the number of "
            f"dimensions in `shape`. Received inputs.shape={x.shape} and "
            f"shape={shape}"
        )
    if not tracing.any_symbolic(start_indices, shape_items):
        starts = [int(start) for start in start_indices]
        sizes = [int(size) for size in shape_items]
        spec = tracing.keras_spec("core", "Slice", x, starts, shape=tuple(sizes))
        ends = [None if size == -1 else start + size for start, size in zip(starts, sizes)]
        return tracing.emit_slice(x, starts, ends, range(ndim), spec)

    from . import numpy as numpy_ops

    if tracing.is_symbolic(start_indices):
        if start_indices.ndim != 1 or (
            start_indices.shape[0] is not None and start_indices.shape[0] != ndim
        ):
            raise ValueError(
                "The number of dimensions in `start_indices` must match the "
                f"number of dimensions in `inputs`. Received start_indices="
                f"{start_indices} and inputs.shape={x.shape}"
            )
        start_items = [start_indices[i] for i in range(ndim)]
    else:
        start_items = (
            start_indices.tolist()
            if isinstance(start_indices, np.ndarray)
            else list(start_indices)
        )
        if len(start_items) != ndim:
            raise ValueError(
                "The number of dimensions in `start_indices` must match the "
                f"number of dimensions in `inputs`. Received start_indices="
                f"{start_indices} and inputs.shape={x.shape}"
            )

    int64_max = np.iinfo(np.int64).max
    start_parts, end_parts, final_shape = [], [], []
    for s, sz, in_dim in zip(start_items, shape_items, x.shape):
        s_1d = tracing.as_int64_1d(s)
        start_parts.append(s_1d)
        if not tracing.is_symbolic(sz) and int(sz) == -1:
            end_parts.append(tracing.constant([int64_max], "int64"))
            final_shape.append(
                None if (in_dim is None or tracing.is_symbolic(s)) else in_dim - int(s)
            )
        else:
            sz_1d = tracing.as_int64_1d(sz)
            end_parts.append(numpy_ops.add(s_1d, sz_1d))
            final_shape.append(None if tracing.is_symbolic(sz) else int(sz))

    starts_t = start_parts[0] if ndim == 1 else numpy_ops.concatenate(start_parts)
    ends_t = end_parts[0] if ndim == 1 else numpy_ops.concatenate(end_parts)
    spec = tracing.ONNXKerasTensor(final_shape, x.dtype)
    return tracing.emit_slice(x, starts_t, ends_t, range(ndim), spec)


def slice_update(inputs, start_indices, updates):
    if not tracing.any_symbolic(inputs, start_indices, updates):
        out = np.array(convert_to_tensor(inputs), copy=True)
        upd = np.asarray(updates, dtype=out.dtype)
        if upd.ndim != out.ndim:
            raise ValueError(
                "`updates` must have the same rank as `inputs`. "
                f"Received updates.shape={upd.shape} and inputs.shape={out.shape}."
            )
        starts = (
            start_indices.tolist()
            if isinstance(start_indices, np.ndarray)
            else list(start_indices)
        )
        if len(starts) != out.ndim:
            raise ValueError(
                "Length of `start_indices` must match rank of `inputs`. "
                f"Received start_indices={start_indices} for shape {out.shape}."
            )
        slices = []
        for ax, (s, in_d, u_d) in enumerate(zip(starts, out.shape, upd.shape)):
            if u_d > in_d:
                raise ValueError(
                    f"`updates` size ({u_d}) cannot exceed `inputs` size ({in_d}) "
                    f"along axis {ax}."
                )
            s_val = int(s) + in_d if int(s) < 0 else int(s)
            s_clamped = 0 if in_d == 0 else builtins.min(builtins.max(0, s_val), in_d - u_d)
            slices.append(builtins.slice(s_clamped, s_clamped + u_d))
        out[tuple(slices)] = upd
        return out

    from . import numpy as numpy_ops

    x_t = inputs if tracing.is_symbolic(inputs) else convert_to_tensor(inputs)
    x_dtype = x_t.dtype if tracing.is_symbolic(x_t) else standardize_dtype(x_t.dtype)
    u_raw = updates if tracing.is_symbolic(updates) else convert_to_tensor(updates)
    if u_raw.ndim != x_t.ndim:
        raise ValueError(
            "`updates` must have the same rank as `inputs`. "
            f"Received updates.shape={u_raw.shape} and inputs.shape={x_t.shape}."
        )
    ndim = x_t.ndim
    for ax, (in_d, u_d) in enumerate(zip(x_t.shape, u_raw.shape)):
        if in_d is not None and u_d is not None and u_d > in_d:
            raise ValueError(
                f"`updates` size ({u_d}) cannot exceed `inputs` size ({in_d}) "
                f"along axis {ax}."
            )

    if tracing.is_symbolic(start_indices):
        if start_indices.ndim != 1 or (
            start_indices.shape[0] is not None and start_indices.shape[0] != ndim
        ):
            raise ValueError(
                "Length of `start_indices` must match rank of `inputs`. "
                f"Received start_indices={start_indices} for shape {x_t.shape}."
            )
        start_items = [start_indices[i] for i in range(ndim)]
    else:
        start_items = (
            start_indices.tolist()
            if isinstance(start_indices, np.ndarray)
            else list(start_indices)
        )
        if len(start_items) != ndim:
            raise ValueError(
                "Length of `start_indices` must match rank of `inputs`. "
                f"Received start_indices={start_indices} for shape {x_t.shape}."
            )

    u_t = (
        cast(u_raw, x_dtype)
        if tracing.is_symbolic(u_raw)
        else tracing.constant(u_raw, x_dtype)
    )
    if ndim == 0:
        return u_t

    int64_max = np.iinfo(np.int64).max
    zero_1d = tracing.constant([0], "int64")
    max_1d = tracing.constant([int64_max], "int64")

    def _update_from_axis(cur, ax):
        if ax == ndim:
            return u_t
        s = start_items[ax]
        in_d = cur.shape[ax]
        u_d = u_t.shape[ax]
        cur_sym = cur if tracing.is_symbolic(cur) else tracing.constant(cur, x_dtype)

        if not tracing.is_symbolic(s) and in_d is not None and u_d is not None:
            s_val = int(s) + in_d if int(s) < 0 else int(s)
            s_clamped = (
                0 if in_d == 0 else builtins.min(builtins.max(0, s_val), in_d - u_d)
            )
            if s_clamped == 0 and in_d == u_d:
                return _update_from_axis(cur, ax + 1)
            s_1d = tracing.constant([s_clamped], "int64")
            u_1d = tracing.constant([u_d], "int64")
            b_dim = s_clamped
            a_dim = in_d - s_clamped - u_d
        else:
            dim_1d = (
                tracing.constant([in_d], "int64")
                if in_d is not None
                else slice(tracing.emit_shape(cur_sym), [ax], [1])
            )
            u_1d = (
                tracing.constant([u_d], "int64")
                if u_d is not None
                else slice(tracing.emit_shape(u_t), [ax], [1])
            )
            raw_s = tracing.as_int64_1d(s)
            s_pos = numpy_ops.where(
                numpy_ops.less(raw_s, zero_1d),
                numpy_ops.add(raw_s, dim_1d),
                raw_s,
            )
            max_s = numpy_ops.maximum(zero_1d, numpy_ops.subtract(dim_1d, u_1d))
            s_1d = numpy_ops.minimum(numpy_ops.maximum(s_pos, zero_1d), max_s)
            b_dim = None
            a_dim = None

        end_1d = numpy_ops.add(s_1d, u_1d)
        before_shape = list(cur_sym.shape)
        before_shape[ax] = b_dim
        before = tracing.emit_slice(
            cur_sym,
            zero_1d,
            s_1d,
            [ax],
            tracing.ONNXKerasTensor(before_shape, x_dtype),
        )
        after_shape = list(cur_sym.shape)
        after_shape[ax] = a_dim
        after = tracing.emit_slice(
            cur_sym,
            end_1d,
            max_1d,
            [ax],
            tracing.ONNXKerasTensor(after_shape, x_dtype),
        )
        if ax == ndim - 1:
            mid_updated = u_t
        else:
            mid_shape = list(cur_sym.shape)
            mid_shape[ax] = u_d
            mid = tracing.emit_slice(
                cur_sym,
                s_1d,
                end_1d,
                [ax],
                tracing.ONNXKerasTensor(mid_shape, x_dtype),
            )
            mid_updated = _update_from_axis(mid, ax + 1)
        res = numpy_ops.concatenate([before, mid_updated, after], axis=ax)
        res.shape = cur_sym.shape
        return res

    return _update_from_axis(x_t, 0)


def _has_symbolic_leaf(*structures):
    return builtins.any(
        tracing.is_symbolic(v) for v in tree.flatten(structures)
    )


def _emit_loop(trip_count, init_cond, init_struct, trace_step_fn, loop_name):
    from keras.src.backend.common import standardize_dtype

    from . import numpy as numpy_ops

    flat_init = [
        v if tracing.is_symbolic(v) else convert_to_tensor(v)
        for v in tree.flatten(init_struct)
    ]
    if not flat_init:
        return init_struct

    init_shapes = [tuple(v.shape) for v in flat_init]
    dtypes = [standardize_dtype(v.dtype) for v in flat_init]

    def _trace_body(shapes):
        start_uid = tracing.current_node_uid()
        iter_ph = tracing.placeholder((), "int64")
        cond_ph = tracing.placeholder((), "bool")
        state_phs = [
            tracing.placeholder(s, dt) for s, dt in zip(shapes, dtypes)
        ]
        packed_phs = tree.pack_sequence_as(init_struct, state_phs)
        with StatelessScope(), tracing.tracing_scope():
            cond_next_raw, next_struct = trace_step_fn(
                iter_ph, cond_ph, packed_phs
            )
        cond_next = numpy_ops.reshape(
            tracing.as_input(cond_next_raw, "bool"), ()
        )
        flat_next_raw = tree.flatten(next_struct)
        if len(flat_next_raw) != len(state_phs):
            raise ValueError(
                f"`{loop_name}` body must return the same number of state "
                f"tensors as its inputs ({len(state_phs)}), got "
                f"{len(flat_next_raw)}."
            )
        flat_next = []
        for in_ph, out_v, dt in zip(state_phs, flat_next_raw, dtypes):
            out_t = tracing.as_input(out_v, dt)
            if len(out_t.shape) != len(in_ph.shape):
                raise ValueError(
                    f"`{loop_name}` body changed state tensor rank from "
                    f"{len(in_ph.shape)} ({in_ph.shape}) to "
                    f"{len(out_t.shape)} ({out_t.shape})."
                )
            flat_next.append(out_t)
        return (
            iter_ph,
            cond_ph,
            state_phs,
            cond_next,
            flat_next,
            start_uid,
        )

    (
        iter_ph,
        cond_ph,
        state_phs,
        cond_next,
        flat_next,
        start_uid,
    ) = _trace_body(init_shapes)

    relaxed_shapes = [
        tuple(
            d_in if d_in == d_out else None
            for d_in, d_out in zip(s_in, out_v.shape)
        )
        for s_in, out_v in zip(init_shapes, flat_next)
    ]
    if relaxed_shapes != init_shapes:
        (
            iter_ph,
            cond_ph,
            state_phs,
            cond_next,
            flat_next,
            start_uid,
        ) = _trace_body(relaxed_shapes)

    body_sg = tracing.SubgraphSpec(
        loop_name,
        [iter_ph, cond_ph, *state_phs],
        [cond_next, *flat_next],
        start_uid,
    )
    outer_deps = tracing.collect_subgraph_outer_deps(body_sg)
    loop_inputs = [
        tracing.as_int64_scalar(trip_count),
        init_cond,
        *[
            v if tracing.is_symbolic(v) else tracing.as_input(v, dt)
            for v, dt in zip(flat_init, dtypes)
        ],
    ]
    out_specs = [
        tracing.ONNXKerasTensor(s, dt) for s, dt in zip(relaxed_shapes, dtypes)
    ]
    flat_res = tracing.emit_multi(
        "Loop", loop_inputs, out_specs, outer_deps=outer_deps, body=body_sg
    )
    return tree.pack_sequence_as(init_struct, flat_res)


def _code_referenced_names(code_obj):
    names = set(code_obj.co_names)
    for const in code_obj.co_consts:
        if isinstance(const, types.CodeType):
            names.update(_code_referenced_names(const))
    return names


def _callable_captures_symbolic(*fns):
    stack = list(fns)
    seen = set()
    while stack and len(seen) < 2048:
        obj = stack.pop()
        obj_id = id(obj)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        if tracing.is_symbolic(obj):
            return True
        if (
            obj is None
            or isinstance(
                obj,
                (np.ndarray, np.generic, str, bytes, int, float, bool, type),
            )
            or inspect.ismodule(obj)
        ):
            continue
        if isinstance(obj, (tuple, list, set, frozenset)):
            stack.extend(obj)
        elif isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, functools.partial):
            stack.append(obj.func)
            stack.extend(obj.args)
            if obj.keywords:
                stack.extend(obj.keywords.values())
        elif inspect.ismethod(obj):
            stack.append(obj.__func__)
            stack.append(obj.__self__)
        elif inspect.isfunction(obj):
            if obj.__closure__:
                for cell in obj.__closure__:
                    try:
                        stack.append(cell.cell_contents)
                    except ValueError:
                        pass
            if obj.__defaults__:
                stack.extend(obj.__defaults__)
            if obj.__kwdefaults__:
                stack.extend(obj.__kwdefaults__.values())
            gdict = obj.__globals__
            for name in _code_referenced_names(obj.__code__):
                if name in gdict:
                    gval = gdict[name]
                    if not inspect.ismodule(gval) and not isinstance(
                        gval, type
                    ):
                        stack.append(gval)
        elif hasattr(obj, "__dict__"):
            stack.extend(vars(obj).values())
    return False


def while_loop(cond, body, loop_vars, maximum_iterations=None):
    is_seq = isinstance(loop_vars, (tuple, list))
    init_args = tuple(loop_vars) if is_seq else (loop_vars,)
    init_tensors = tree.map_structure(
        lambda v: v if tracing.is_symbolic(v) else convert_to_tensor(v),
        init_args,
    )

    if (
        tracing.in_tracing_scope()
        or _has_symbolic_leaf(loop_vars, maximum_iterations)
        or _callable_captures_symbolic(cond, body)
    ):
        from . import numpy as numpy_ops

        if maximum_iterations is None:
            trip_count = tracing.constant(np.iinfo(np.int64).max, "int64")
        else:
            max_it = tracing.as_int64_scalar(maximum_iterations)
            trip_count = numpy_ops.maximum(
                tracing.constant(0, "int64"), max_it
            )
        with StatelessScope(), tracing.tracing_scope():
            c0_raw = cond(*init_tensors)
        c0 = numpy_ops.reshape(tracing.as_input(c0_raw, "bool"), ())

        def _step(iter_ph, cond_ph, state_tuple):
            del iter_ph, cond_ph
            next_state = body(*state_tuple)
            next_tuple = (
                tuple(next_state)
                if isinstance(next_state, (tuple, list)) and is_seq
                else ((next_state,) if not is_seq else tuple(next_state))
            )
            c_next = cond(*next_tuple)
            return c_next, next_tuple

        res_tuple = _emit_loop(
            trip_count, c0, init_tensors, _step, "while_loop_body"
        )
        if not is_seq:
            return res_tuple[0]
        return list(res_tuple) if isinstance(loop_vars, list) else res_tuple

    current_iter = 0
    cur = init_tensors
    while (
        maximum_iterations is None or current_iter < int(maximum_iterations)
    ) and bool(cond(*cur)):
        cur = body(*cur)
        if not is_seq:
            cur = (cur,)
        else:
            cur = tuple(cur)
        cur = tuple(tree.map_structure(convert_to_tensor, cur))
        current_iter += 1
    if not is_seq:
        return cur[0]
    return list(cur) if isinstance(loop_vars, list) else cur


def cond(pred, true_fn, false_fn):
    if tracing.is_symbolic(pred):
        from . import numpy as numpy_ops

        cond_b = numpy_ops.reshape(tracing.as_input(pred, "bool"), ())
        t_start = tracing.current_node_uid()
        with StatelessScope(), tracing.tracing_scope():
            t_out = true_fn()
        e_start = tracing.current_node_uid()
        with StatelessScope(), tracing.tracing_scope():
            e_out = false_fn()

        if t_out is None and e_out is None:
            return None
        flat_t_raw = tree.flatten(t_out)
        flat_e_raw = tree.flatten(e_out)
        if len(flat_t_raw) != len(flat_e_raw):
            raise ValueError(
                "`true_fn` and `false_fn` in `cond` must return the same "
                f"number of tensors, got {len(flat_t_raw)} vs "
                f"{len(flat_e_raw)}."
            )
        if not flat_t_raw:
            return t_out

        # `_sorted_nodes` walks backward from each branch's own outputs with
        # `uid >= branch.start_uid`, so casts attached to `tv0` stay isolated
        # to `then_branch` and casts attached to `ev0` stay in `else_branch`.
        flat_t, flat_e, out_specs = [], [], []
        for tv_raw, ev_raw in zip(flat_t_raw, flat_e_raw):
            tv0 = tv_raw if tracing.is_symbolic(tv_raw) else convert_to_tensor(tv_raw)
            ev0 = ev_raw if tracing.is_symbolic(ev_raw) else convert_to_tensor(ev_raw)
            if len(tv0.shape) != len(ev0.shape):
                raise ValueError(
                    "`true_fn` and `false_fn` in `cond` must return tensors "
                    f"of equal rank, got {tv0.shape} and {ev0.shape}."
                )
            dt = numpy_ops._promote(tv0, ev0)
            tv = tracing.as_input(tv0, dt)
            ev = tracing.as_input(ev0, dt)
            merged_shape = tuple(
                d1 if d1 == d2 else None
                for d1, d2 in zip(tv.shape, ev.shape)
            )
            flat_t.append(tv)
            flat_e.append(ev)
            out_specs.append(tracing.ONNXKerasTensor(merged_shape, dt))

        then_sg = tracing.SubgraphSpec("cond_then", [], flat_t, t_start)
        else_sg = tracing.SubgraphSpec("cond_else", [], flat_e, e_start)
        outer_deps = tracing.collect_subgraph_outer_deps(then_sg, else_sg)
        flat_res = tracing.emit_multi(
            "If",
            [cond_b],
            out_specs,
            outer_deps=outer_deps,
            then_branch=then_sg,
            else_branch=else_sg,
        )
        return tree.pack_sequence_as(t_out, flat_res)
    return true_fn() if bool(pred) else false_fn()


def compute_output_spec(fn, *args, **kwargs):
    """Infers the output shapes and dtypes of `fn` by tracing it.

    Every `KerasTensor` argument is replaced by a placeholder, `fn` runs on
    its traced path, and the resulting tensors are turned back into
    `KerasTensor`s.
    """
    with StatelessScope(), SymbolicScope(), tracing.tracing_scope():

        def to_placeholder(x):
            if isinstance(x, KerasTensor):
                return tracing.placeholder(x.shape, cap_to_32bit(x.dtype))
            return x

        def to_keras_tensor(x):
            if tracing.is_symbolic(x) or isinstance(x, (np.ndarray, np.generic)):
                return KerasTensor(x.shape, cap_to_32bit(x.dtype))
            return x

        args, kwargs = tree.map_structure(to_placeholder, (args, kwargs))
        outputs = fn(*args, **kwargs)
        return tree.map_structure(to_keras_tensor, outputs)


def grad(*args, **kwargs):
    raise NotImplementedError(
        "`grad` is not supported with the onnxruntime backend."
    )


class custom_gradient:
    """Pass-through custom_gradient decorator for forward-only inference."""

    def __init__(self, fun):
        self.fun = fun

    def __call__(self, *args, **kwargs):
        outputs, _ = self.fun(*args, **kwargs)
        return outputs


def remat(f):
    return f


def unstack(x, num=None, axis=0):
    if tracing.is_symbolic(x):
        from . import numpy as numpy_ops

        ax = axis if axis >= 0 else x.ndim + axis
        n = x.shape[ax] if num is None else int(num)
        if n is None:
            raise NotImplementedError(
                "Symbolic `unstack` along an axis of unknown size requires `num`."
            )
        if n == 0:
            return []
        parts = numpy_ops.split(x, n, axis=ax)
        return [numpy_ops.squeeze(p, axis=ax) for p in parts]
    arr = convert_to_tensor(x)
    return list(np.moveaxis(arr, axis, 0))


def fori_loop(lower, upper, body_fun, init_val):
    if (
        tracing.in_tracing_scope()
        or _has_symbolic_leaf(lower, upper, init_val)
        or _callable_captures_symbolic(body_fun)
    ):
        from . import numpy as numpy_ops

        init_tensors = tree.map_structure(
            lambda v: v if tracing.is_symbolic(v) else convert_to_tensor(v),
            init_val,
        )
        lo = tracing.as_int64_scalar(lower)
        hi = tracing.as_int64_scalar(upper)
        trip_count = numpy_ops.maximum(
            tracing.constant(0, "int64"), numpy_ops.subtract(hi, lo)
        )
        c0 = numpy_ops.greater(trip_count, tracing.constant(0, "int64"))

        def _step(iter_ph, cond_ph, state_val):
            i_val = cast(numpy_ops.add(lo, iter_ph), "int32")
            return cond_ph, body_fun(i_val, state_val)

        return _emit_loop(
            trip_count, c0, init_tensors, _step, "fori_loop_body"
        )
    val = init_val
    for i in range(int(lower), int(upper)):
        val = body_fun(i, val)
    return val


def scatter(indices, values, shape):
    from . import numpy as numpy_ops

    dims = numpy_ops._unpack_dims(shape)
    if tracing.any_symbolic(indices, values, dims):
        val_t = (
            values if tracing.is_symbolic(values) else convert_to_tensor(values)
        )
        dt = standardize_dtype(val_t.dtype)
        work_dt = "int32" if dt == "bool" else dt
        zeros = numpy_ops.zeros(dims, dtype=work_dt)
        zeros_sym = (
            zeros
            if tracing.is_symbolic(zeros)
            else tracing.as_input(zeros, work_dt)
        )
        idx_in = tracing.as_input(indices, "int64")
        if idx_in.ndim < 1:
            raise ValueError(
                f"`scatter` indices must have rank >= 1, got {idx_in.shape}."
            )
        idx_len = idx_in.shape[-1]
        val_w = cast(val_t, work_dt) if dt != work_dt else val_t
        if idx_len is None:
            idx_nd = idx_in
            upd_in = tracing.as_input(val_w, work_dt)
        else:
            idx_nd = numpy_ops.reshape(idx_in, (-1, idx_len))
            val_tail = dims[idx_len:]
            upd_in = tracing.as_input(
                numpy_ops.reshape(
                    tracing.as_input(val_w, work_dt), (-1, *val_tail)
                ),
                work_dt,
            )
        out = tracing.emit(
            "ScatterND",
            [zeros_sym, tracing.as_input(idx_nd, "int64"), upd_in],
            tracing.ONNXKerasTensor(zeros_sym.shape, work_dt),
            reduction="add",
        )
        if dt == "bool":
            return numpy_ops.greater(out, tracing.constant(0, "int32"))
        return out
    indices = convert_to_tensor(indices)
    values = convert_to_tensor(values)
    orig_np_dt = values.dtype
    work_vals = values.astype(np.int32) if orig_np_dt == np.bool_ else values
    out_shape = tuple(int(d) for d in dims)
    zeros = np.zeros(out_shape, dtype=work_vals.dtype)
    index_length = indices.shape[-1]
    value_shape = out_shape[index_length:]
    indices = np.reshape(indices, [-1, index_length])
    work_vals = np.reshape(work_vals, [-1] + list(value_shape))
    np.add.at(zeros, tuple(indices.T), work_vals)
    return zeros > 0 if orig_np_dt == np.bool_ else zeros


def scatter_update(inputs, indices, updates, reduction=None):
    red_map = {
        None: "none",
        "add": "add",
        "max": "max",
        "min": "min",
        "mul": "mul",
    }
    if reduction not in red_map:
        raise ValueError(f"Unsupported reduction: {reduction}")
    if tracing.any_symbolic(inputs, indices, updates):
        from . import numpy as numpy_ops

        in_t = inputs if tracing.is_symbolic(inputs) else convert_to_tensor(inputs)
        dt = standardize_dtype(in_t.dtype)
        use_i32_bool = dt == "bool" and reduction is not None
        work_dt = "int32" if use_i32_bool else dt
        in_w = cast(in_t, work_dt) if use_i32_bool else in_t
        data_in = in_w if tracing.is_symbolic(in_w) else tracing.as_input(in_w, work_dt)
        idx_in = tracing.as_input(indices, "int64")
        upd_in = tracing.as_input(updates, work_dt)
        out = tracing.emit(
            "ScatterND",
            [data_in, idx_in, upd_in],
            tracing.ONNXKerasTensor(data_in.shape, work_dt),
            reduction=red_map[reduction],
        )
        if use_i32_bool:
            return numpy_ops.greater(out, tracing.constant(0, "int32"))
        return out
    out = np.array(convert_to_tensor(inputs), copy=True)
    idx = tuple(np.moveaxis(np.asarray(indices), -1, 0))
    upd = convert_to_tensor(updates, dtype=out.dtype)
    if reduction is None:
        out[idx] = upd
    elif out.dtype == np.bool_:
        out_i = out.astype(np.int32)
        upd_i = upd.astype(np.int32)
        if reduction in ("add", "max"):
            np.add.at(out_i, idx, upd_i)
        else:
            np.multiply.at(out_i, idx, upd_i)
        return out_i > 0
    elif reduction == "add":
        np.add.at(out, idx, upd)
    elif reduction == "max":
        np.maximum.at(out, idx, upd)
    elif reduction == "min":
        np.minimum.at(out, idx, upd)
    elif reduction == "mul":
        np.multiply.at(out, idx, upd)
    return out


def switch(index, branches, *operands):
    n = len(branches)
    if n == 0:
        raise ValueError("`branches` in `switch` must be non-empty.")
    if n == 1:
        return branches[0](*operands)
    if tracing.is_symbolic(index):
        from . import numpy as numpy_ops

        idx_i32 = numpy_ops.clip(cast(index, "int32"), 0, n - 1)

        def _select(lo, hi):
            if lo == hi:
                return branches[lo](*operands)
            mid = (lo + hi) // 2
            return cond(
                numpy_ops.less_equal(idx_i32, mid),
                lambda: _select(lo, mid),
                lambda: _select(mid + 1, hi),
            )

        return _select(0, n - 1)
    idx_int = int(np.clip(convert_to_tensor(index, "int32"), 0, n - 1))
    return branches[idx_int](*operands)


def stop_gradient(variable):
    if isinstance(variable, (np.ndarray, np.generic)):
        return convert_to_tensor(variable)
    return variable


def device_scope(device_name):
    from ..compiler.providers import device_scope as _provider_device_scope

    return _provider_device_scope(device_name)

def make_unimplemented_getattr(module_name):
    """Module `__getattr__` that fails loudly for ops that do not exist yet.

    Keras looks every op up on the backend module by name. Returning a
    function that raises keeps `hasattr` checks working while making a call
    to a missing op an error instead of a silent `None`.
    """

    def __getattr__(name):
        if name.startswith("__"):
            raise AttributeError(name)

        def unimplemented(*args, **kwargs):
            raise NotImplementedError(
                f"`{module_name}.{name}` is not implemented yet for the "
                "onnxruntime backend."
            )

        return unimplemented

    return __getattr__


__getattr__ = make_unimplemented_getattr("core")
