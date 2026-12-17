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
from keras_onnxruntime.src.compiler import tracing
from keras_onnxruntime.src.tensor import ONNXTensor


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
            return (
                val
                if val.dtype == target_dt
                else tracing.as_input(val, target_dt)
            )
        if isinstance(val, ONNXTensor):
            return (
                val
                if standardize_dtype(val.dtype) == target_dt
                else val.astype(target_dt)
            )
        np_dt = tracing.to_numpy_dtype(target_dt)
        arr = (
            val
            if isinstance(val, np.ndarray) and val.dtype == np_dt
            else np.asarray(val, dtype=np_dt)
        )
        return ONNXTensor(arr, copy=arr.flags.writeable)

    if isinstance(x, ONNXTensor):
        target_dt = cap_to_32bit(x.dtype) if dtype is None else dtype
        if standardize_dtype(x.dtype) == target_dt:
            return x
        return x.astype(target_dt)

    if not is_tensor(x) and dtype == "bfloat16":
        return ONNXTensor(
            np.asarray(x).astype(tracing.to_numpy_dtype("bfloat16")),
            copy=False,
        )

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
        return ONNXTensor(x, copy=x.flags.writeable)
    return ONNXTensor(np.array(x, dtype=np_dt), copy=False)


def convert_to_numpy(x):
    if _is_keras_tensor(x):
        raise ValueError(
            "Cannot convert a symbolic KerasTensor to a numpy array."
        )
    if isinstance(x, ONNXTensor):
        return x.numpy()
    arr = np.asarray(x)
    # 0-D arrays already have c_contiguous=True; calling np.ascontiguousarray
    # unconditionally wraps scalars to shape (1,) via ndmin=1.
    return arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)


def is_tensor(x):
    return isinstance(
        x, (ONNXTensor, tracing.ONNXKerasTensor)
    ) or _is_keras_tensor(x)


def shape(x):
    if tracing.is_symbolic(x) and None in x.shape:
        # Dimensions unknown while tracing are read from the graph at run
        # time. Known ones stay plain ints.
        dims = tracing.emit_shape(x)
        scalar = tracing.ONNXKerasTensor((), "int64")
        return tuple(
            tracing.emit(
                "Gather", [dims, tracing.constant(i, "int64")], scalar, axis=0
            )
            if dim is None
            else dim
            for i, dim in enumerate(x.shape)
        )
    return x.shape


def cast(x, dtype):
    return convert_to_tensor(x, dtype=dtype)


def slice(inputs, start_indices, shape):
    shape_items = (
        shape.tolist()
        if isinstance(shape, (ONNXTensor, np.ndarray))
        else list(shape)
    )
    if not tracing.any_symbolic(inputs, start_indices, shape_items):
        starts = [int(start) for start in start_indices]
        ends = [
            None if int(size) == -1 else start + int(size)
            for start, size in zip(starts, shape_items)
        ]
        index = tuple(
            builtins.slice(start, end) for start, end in zip(starts, ends)
        )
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
        spec = tracing.with_dtype(
            tracing.keras_spec("core", "Slice", x, starts, shape=tuple(sizes)),
            x.dtype,
        )
        ends = [
            None if size == -1 else start + size
            for start, size in zip(starts, sizes)
        ]
        return tracing.emit_slice(x, starts, ends, range(ndim), spec)

    from keras_onnxruntime.src.ops import numpy as numpy_ops

    if tracing.is_symbolic(start_indices):
        if start_indices.ndim != 1 or (
            start_indices.shape[0] is not None
            and start_indices.shape[0] != ndim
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
            if isinstance(start_indices, (ONNXTensor, np.ndarray))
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
                None
                if (in_dim is None or tracing.is_symbolic(s))
                else in_dim - int(s)
            )
        else:
            sz_1d = tracing.as_int64_1d(sz)
            end_parts.append(numpy_ops.add(s_1d, sz_1d))
            final_shape.append(None if tracing.is_symbolic(sz) else int(sz))

    starts_t = (
        start_parts[0] if ndim == 1 else numpy_ops.concatenate(start_parts)
    )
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
                f"Received updates.shape={upd.shape} and "
                f"inputs.shape={out.shape}."
            )
        starts = (
            start_indices.tolist()
            if isinstance(start_indices, (ONNXTensor, np.ndarray))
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
                    f"`updates` size ({u_d}) cannot exceed `inputs` size "
                    f"({in_d}) along axis {ax}."
                )
            s_val = int(s) + in_d if int(s) < 0 else int(s)
            s_clamped = (
                0
                if in_d == 0
                else builtins.min(builtins.max(0, s_val), in_d - u_d)
            )
            slices.append(builtins.slice(s_clamped, s_clamped + u_d))
        out[tuple(slices)] = upd
        return out

    from keras_onnxruntime.src.ops import numpy as numpy_ops

    x_t = inputs if tracing.is_symbolic(inputs) else convert_to_tensor(inputs)
    x_dtype = (
        x_t.dtype if tracing.is_symbolic(x_t) else standardize_dtype(x_t.dtype)
    )
    u_raw = (
        updates if tracing.is_symbolic(updates) else convert_to_tensor(updates)
    )
    if u_raw.ndim != x_t.ndim:
        raise ValueError(
            "`updates` must have the same rank as `inputs`. "
            f"Received updates.shape={u_raw.shape} and "
            f"inputs.shape={x_t.shape}."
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
            start_indices.shape[0] is not None
            and start_indices.shape[0] != ndim
        ):
            raise ValueError(
                "Length of `start_indices` must match rank of `inputs`. "
                f"Received start_indices={start_indices} for shape {x_t.shape}."
            )
        start_items = [start_indices[i] for i in range(ndim)]
    else:
        start_items = (
            start_indices.tolist()
            if isinstance(start_indices, (ONNXTensor, np.ndarray))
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
        cur_sym = (
            cur if tracing.is_symbolic(cur) else tracing.constant(cur, x_dtype)
        )

        if not tracing.is_symbolic(s) and in_d is not None and u_d is not None:
            s_val = int(s) + in_d if int(s) < 0 else int(s)
            s_clamped = (
                0
                if in_d == 0
                else builtins.min(builtins.max(0, s_val), in_d - u_d)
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
    from keras_onnxruntime.src.ops import numpy as numpy_ops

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
        from keras_onnxruntime.src.ops import numpy as numpy_ops

        if maximum_iterations is None:
            trip_count = tracing.constant(np.iinfo(np.int64).max, "int64")
        else:
            max_it = tracing.as_int64_scalar(maximum_iterations)
            trip_count = numpy_ops.maximum(tracing.constant(0, "int64"), max_it)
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
        from keras_onnxruntime.src.ops import numpy as numpy_ops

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
            tv0 = (
                tv_raw
                if tracing.is_symbolic(tv_raw)
                else convert_to_tensor(tv_raw)
            )
            ev0 = (
                ev_raw
                if tracing.is_symbolic(ev_raw)
                else convert_to_tensor(ev_raw)
            )
            if len(tv0.shape) != len(ev0.shape):
                raise ValueError(
                    "`true_fn` and `false_fn` in `cond` must return tensors "
                    f"of equal rank, got {tv0.shape} and {ev0.shape}."
                )
            dt = numpy_ops._promote(tv0, ev0)
            tv = tracing.as_input(tv0, dt)
            ev = tracing.as_input(ev0, dt)
            merged_shape = tuple(
                d1 if d1 == d2 else None for d1, d2 in zip(tv.shape, ev.shape)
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
            if tracing.is_symbolic(x) or isinstance(
                x, (ONNXTensor, np.ndarray, np.generic)
            ):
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
        from keras_onnxruntime.src.ops import numpy as numpy_ops

        ax = axis if axis >= 0 else x.ndim + axis
        n = x.shape[ax] if num is None else int(num)
        if n is None:
            raise NotImplementedError(
                "Symbolic `unstack` along an axis of unknown size requires "
                "`num`."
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
        from keras_onnxruntime.src.ops import numpy as numpy_ops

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

        return _emit_loop(trip_count, c0, init_tensors, _step, "fori_loop_body")
    val = init_val
    for i in range(int(lower), int(upper)):
        val = body_fun(i, val)
    return val


def scatter(indices, values, shape):
    from keras_onnxruntime.src.ops import numpy as numpy_ops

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
        out = tracing.emit_scatter_nd(
            zeros_sym,
            tracing.as_input(idx_nd, "int64"),
            upd_in,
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
        from keras_onnxruntime.src.ops import numpy as numpy_ops

        in_t = (
            inputs if tracing.is_symbolic(inputs) else convert_to_tensor(inputs)
        )
        dt = standardize_dtype(in_t.dtype)
        use_i32_bool = dt == "bool" and reduction is not None
        work_dt = "int32" if use_i32_bool else dt
        in_w = cast(in_t, work_dt) if use_i32_bool else in_t
        data_in = (
            in_w
            if tracing.is_symbolic(in_w)
            else tracing.as_input(in_w, work_dt)
        )
        idx_in = tracing.as_input(indices, "int64")
        upd_in = tracing.as_input(updates, work_dt)
        out = tracing.emit_scatter_nd(
            data_in,
            idx_in,
            upd_in,
            tracing.ONNXKerasTensor(data_in.shape, work_dt),
            reduction=red_map[reduction],
        )
        if use_i32_bool:
            return numpy_ops.greater(out, tracing.constant(0, "int32"))
        return out
    out = np.array(convert_to_tensor(inputs), copy=True)
    idx = tuple(np.moveaxis(np.asarray(indices), -1, 0))
    upd = np.asarray(convert_to_tensor(updates, dtype=out.dtype))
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
        from keras_onnxruntime.src.ops import numpy as numpy_ops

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
    if isinstance(variable, (ONNXTensor, np.ndarray, np.generic)):
        return convert_to_tensor(variable)
    return variable


def device_scope(device_name):
    from keras_onnxruntime.src.compiler.providers import (
        device_scope as _provider_device_scope,
    )

    return _provider_device_scope(device_name)


def scan(f, init, xs=None, length=None, reverse=False, unroll=1):
    from keras.src.backend.common.backend_utils import empty_scan_ys_spec
    from keras_onnxruntime.src.ops import numpy as numpy_ops

    if not callable(f):
        raise TypeError(f"`f` should be a callable. Received: f={f}")
    if not isinstance(unroll, bool):
        if not isinstance(unroll, int) or unroll < 1:
            raise ValueError(
                "`unroll` must be an positive integer or boolean. "
                f"Received: unroll={unroll}"
            )
    if xs is None and length is None:
        raise ValueError("Got no `xs` to scan over and `length` not provided.")

    input_is_sequence = tree.is_nested(xs)
    output_is_sequence = tree.is_nested(init)

    def _pack_in(vals):
        return tree.pack_sequence_as(xs, vals) if input_is_sequence else vals[0]

    def _pack_carry(vals):
        return (
            tree.pack_sequence_as(init, vals)
            if output_is_sequence
            else (vals[0] if vals else ())
        )

    xs_flat = (
        []
        if xs is None
        else [
            elem if tracing.is_symbolic(elem) else convert_to_tensor(elem)
            for elem in tree.flatten(xs)
        ]
    )
    init_flat = [
        elem if tracing.is_symbolic(elem) else convert_to_tensor(elem)
        for elem in tree.flatten(init)
    ]
    init_packed = (
        _pack_carry(init_flat) if init_flat or output_is_sequence else init
    )

    if (
        tracing.in_tracing_scope()
        or _has_symbolic_leaf(init_flat, xs_flat, length)
        or _callable_captures_symbolic(f)
    ):
        n_steps = (
            shape(xs_flat[0])[0]
            if length is None
            else (length if tracing.is_symbolic(length) else int(length))
        )
        if not tracing.is_symbolic(n_steps) and int(n_steps) == 0:
            sample_x = (
                _pack_in(
                    [
                        x[0]
                        if x.shape[0] != 0
                        else numpy_ops.zeros(x.shape[1:], dtype=x.dtype)
                        for x in xs_flat
                    ]
                )
                if xs_flat
                else None
            )
            _, y_spec = compute_output_spec(f, init_packed, sample_x)
            stacked_empty = tree.map_structure(
                lambda s: numpy_ops.zeros((0, *s.shape), dtype=s.dtype), y_spec
            )
            return init_packed, stacked_empty

        # Probe one step with placeholders to discover `y` structure, shapes,
        # and dtypes.
        carry_kt = tree.map_structure(
            lambda t: KerasTensor(t.shape, dtype=t.dtype), init_packed
        )
        elem_kt = (
            _pack_in([KerasTensor(x.shape[1:], dtype=x.dtype) for x in xs_flat])
            if xs_flat
            else None
        )
        _, y_spec_tree = compute_output_spec(f, carry_kt, elem_kt)
        if y_spec_tree is None:
            y_specs_flat = []
        else:
            y_specs_flat = tree.flatten(y_spec_tree)

        n_i32 = (
            cast(n_steps, "int32")
            if tracing.is_symbolic(n_steps)
            else int(n_steps)
        )
        y_bufs = [
            numpy_ops.zeros(
                (n_i32, *[d if d is not None else 0 for d in s.shape]),
                dtype=s.dtype,
            )
            if builtins.all(d is not None for d in s.shape)
            else None
            for s in y_specs_flat
        ]
        # If any `y` has dynamic inner dims, materialize runtime shape from a
        # concrete step 0 probe.
        if any(b is None for b in y_bufs):
            x0 = _pack_in([x[0] for x in xs_flat]) if xs_flat else None
            with StatelessScope(), tracing.tracing_scope():
                _, y0_sample = f(init_packed, x0)
            y0_flat = tree.flatten(y0_sample)
            y_bufs = [
                numpy_ops.zeros(
                    (n_i32, *shape(y0_i)), dtype=standardize_dtype(y0_i.dtype)
                )
                for y0_i in y0_flat
            ]

        def _loop_step(step_i, state):
            cur_carry, cur_bufs = state
            read_i = (
                numpy_ops.subtract(numpy_ops.subtract(n_i32, 1), step_i)
                if reverse
                else step_i
            )
            x_i = (
                _pack_in([numpy_ops.take(x, read_i, axis=0) for x in xs_flat])
                if xs_flat
                else None
            )
            next_carry, y_step = f(cur_carry, x_i)
            if y_spec_tree is None or y_step is None:
                return next_carry, cur_bufs
            y_flat = tree.flatten(y_step)
            new_bufs = []
            for buf, y_val in zip(cur_bufs, y_flat):
                y_cast = cast(y_val, buf.dtype)
                starts = [read_i] + [0] * len(y_cast.shape)
                new_bufs.append(
                    slice_update(buf, starts, numpy_ops.expand_dims(y_cast, 0))
                )
            return next_carry, tuple(new_bufs)

        final_carry, final_bufs = fori_loop(
            0, n_i32, _loop_step, (init_packed, tuple(y_bufs))
        )
        if y_spec_tree is None:
            return final_carry, None
        for buf, spec in zip(final_bufs, y_specs_flat):
            if tracing.is_symbolic(buf):
                lead = None if tracing.is_symbolic(n_steps) else int(n_steps)
                buf.shape = (lead, *spec.shape)
        packed_ys = tree.pack_sequence_as(y_spec_tree, list(final_bufs))
        return final_carry, packed_ys

    n = int(length) if length is not None else int(xs_flat[0].shape[0])
    dummy_y = [np.zeros_like(t) for t in init_flat]
    if n == 0:
        packed_xs = _pack_in(xs_flat) if xs_flat else None
        ys_spec = empty_scan_ys_spec(
            compute_output_spec, f, init_packed, packed_xs
        )
        if ys_spec is None:
            ys_spec = dummy_y
        stacked_y = tree.map_structure(
            lambda y: numpy_ops.zeros((0, *y.shape), dtype=y.dtype), ys_spec
        )
        return init_packed, stacked_y

    carry = init_packed
    ys = []
    indices = reversed(range(n)) if reverse else range(n)
    for i in indices:
        packed_xs = _pack_in([x[i] for x in xs_flat]) if xs_flat else None
        carry, y = f(carry, packed_xs)
        ys.append(y if y is not None else dummy_y)
    ordered_ys = list(reversed(ys)) if reverse else ys
    if ordered_ys[0] is None or (y is None and not dummy_y):
        return carry, None
    stacked_y = tree.map_structure(lambda *items: np.stack(items), *ordered_ys)
    return carry, stacked_y


def map(f, xs):
    def _body(_, x):
        return (), f(x)

    _, ys = scan(_body, (), xs)
    return ys


def vectorized_map(function, elements):
    from keras_onnxruntime.src.ops import numpy as numpy_ops

    if (
        tracing.in_tracing_scope()
        or _has_symbolic_leaf(elements)
        or _callable_captures_symbolic(function)
    ):
        elems_flat = tree.flatten(elements)
        if not elems_flat:
            raise ValueError("`elements` cannot be empty.")
        b0 = elems_flat[0].shape[0]
        for idx, el in enumerate(elems_flat[1:], start=1):
            if b0 is not None and el.shape[0] is not None and el.shape[0] != b0:
                raise ValueError(
                    "All elements passed to `vectorized_map` must have the "
                    f"same batch size (dimension 0). Element 0 has {b0}, "
                    f"element {idx} has {el.shape[0]}."
                )
        return map(function, elements)

    if not tree.is_nested(elements):
        arr = convert_to_tensor(elements)
        outs = [function(arr[i]) for i in range(arr.shape[0])]
        return tree.map_structure(lambda *items: numpy_ops.stack(items), *outs)

    elems_flat = [convert_to_tensor(e) for e in tree.flatten(elements)]
    if not elems_flat:
        raise ValueError("`elements` cannot be empty.")
    batch_size = elems_flat[0].shape[0]
    for i, el in enumerate(elems_flat):
        if el.shape[0] != batch_size:
            raise ValueError(
                "All elements passed to `vectorized_map` must have the "
                f"same batch size (dimension 0). Element at index 0 has "
                f"batch size {batch_size}, but element at index {i} has "
                f"batch size {el.shape[0]}."
            )
    outs = [
        function(tree.pack_sequence_as(elements, [el[r] for el in elems_flat]))
        for r in range(batch_size)
    ]
    return tree.map_structure(lambda *items: numpy_ops.stack(items), *outs)


def associative_scan(f, elems, reverse=False, axis=0):
    from keras.src.backend.common.backend_utils import canonicalize_axis
    from keras_onnxruntime.src.ops import numpy as numpy_ops

    if not callable(f):
        raise TypeError(f"`f` should be a callable. Received: f={f}")
    elems_flat = [
        e if tracing.is_symbolic(e) else convert_to_tensor(e)
        for e in tree.flatten(elems)
    ]
    if not elems_flat:
        return elems
    el_axes = [canonicalize_axis(int(axis), len(el.shape)) for el in elems_flat]
    ax = el_axes[0]
    static_n = elems_flat[0].shape[ax]
    for el, ax_i in zip(elems_flat[1:], el_axes[1:]):
        el_n = el.shape[ax_i]
        if static_n is not None and el_n is not None and el_n != static_n:
            raise ValueError(
                "Array inputs to associative_scan must have the same "
                f"first dimension. (saw: {[e.shape for e in elems_flat]})"
            )

    if reverse:
        elems_flat = [
            numpy_ops.flip(e, axis=ax_i) for e, ax_i in zip(elems_flat, el_axes)
        ]

    def _combine(a_flat, b_flat):
        c = f(
            tree.pack_sequence_as(elems, a_flat),
            tree.pack_sequence_as(elems, b_flat),
        )
        return [
            t if tracing.is_symbolic(t) else convert_to_tensor(t)
            for t in tree.flatten(c)
        ]

    if static_n is None:
        # Dynamic-length fallback via sequential scan along `axis`.
        moved = [
            numpy_ops.moveaxis(e, ax_i, 0)
            for e, ax_i in zip(elems_flat, el_axes)
        ]
        n_dyn = cast(shape(moved[0])[0], "int32")

        def _dyn_scan():
            init_acc = [m[0] for m in moved]
            bufs = [numpy_ops.zeros_like(m) for m in moved]
            bufs = [
                slice_update(
                    b,
                    [0] + [0] * (len(b.shape) - 1),
                    numpy_ops.expand_dims(a0, 0),
                )
                for b, a0 in zip(bufs, init_acc)
            ]

            def _step(i, st):
                acc_cur, buf_cur = st
                cur_x = [numpy_ops.take(m, i, axis=0) for m in moved]
                nxt_acc = _combine(
                    [
                        numpy_ops.expand_dims(a, ax_i)
                        for a, ax_i in zip(acc_cur, el_axes)
                    ],
                    [
                        numpy_ops.expand_dims(x, ax_i)
                        for x, ax_i in zip(cur_x, el_axes)
                    ],
                )
                nxt_squeezed = [
                    numpy_ops.squeeze(na, axis=ax_i)
                    for na, ax_i in zip(nxt_acc, el_axes)
                ]
                nxt_bufs = [
                    slice_update(
                        b,
                        [i] + [0] * (len(b.shape) - 1),
                        numpy_ops.expand_dims(ns, 0),
                    )
                    for b, ns in zip(buf_cur, nxt_squeezed)
                ]
                return tuple(nxt_squeezed), tuple(nxt_bufs)

            _, res_bufs = fori_loop(
                1, n_dyn, _step, (tuple(init_acc), tuple(bufs))
            )
            return list(res_bufs)

        scanned_0 = cond(
            numpy_ops.less_equal(n_dyn, 1),
            lambda: moved,
            _dyn_scan,
        )
        scanned = [
            numpy_ops.moveaxis(s, 0, ax_i)
            for s, ax_i in zip(scanned_0, el_axes)
        ]
        if reverse:
            scanned = [
                numpy_ops.flip(s, axis=ax_i)
                for s, ax_i in zip(scanned, el_axes)
            ]
        for s, orig in zip(scanned, elems_flat):
            if tracing.is_symbolic(s):
                s.shape = orig.shape
        return tree.pack_sequence_as(elems, scanned)

    def _slice_ax(arr, start, stop, step=1):
        sl = [builtins.slice(None)] * len(arr.shape)
        sl[ax] = builtins.slice(start, stop, step)
        return arr[tuple(sl)]

    def _interleave(a, b):
        na, nb = a.shape[ax], b.shape[ax]
        sh_pre = list(shape(a)[:ax])
        sh_post = list(shape(a)[ax + 1 :])
        if na == nb:
            stacked = numpy_ops.stack([a, b], axis=ax + 1)
            return numpy_ops.reshape(stacked, (*sh_pre, na + nb, *sh_post))
        # `na == nb + 1`
        a_head = _slice_ax(a, 0, nb)
        a_last = _slice_ax(a, nb, na)
        stacked = numpy_ops.stack([a_head, b], axis=ax + 1)
        paired = numpy_ops.reshape(stacked, (*sh_pre, 2 * nb, *sh_post))
        return numpy_ops.concatenate([paired, a_last], axis=ax)

    def _rec_scan(cur_elems):
        n_cur = cur_elems[0].shape[ax]
        if n_cur < 2:
            return cur_elems
        left = [_slice_ax(e, 0, n_cur - (n_cur % 2), 2) for e in cur_elems]
        right = [_slice_ax(e, 1, None, 2) for e in cur_elems]
        odd = _rec_scan(_combine(left, right))
        if n_cur % 2 == 0:
            even_tail = (
                _combine(
                    [_slice_ax(o, 0, n_cur // 2 - 1) for o in odd],
                    [_slice_ax(e, 2, None, 2) for e in cur_elems],
                )
                if n_cur > 2
                else None
            )
        else:
            even_tail = _combine(
                odd, [_slice_ax(e, 2, None, 2) for e in cur_elems]
            )
        even = [
            _slice_ax(e, 0, 1)
            if even_tail is None
            else numpy_ops.concatenate([_slice_ax(e, 0, 1), et], axis=ax)
            for e, et in zip(cur_elems, even_tail or [None] * len(cur_elems))
        ]
        return [_interleave(ev, od) for ev, od in zip(even, odd)]

    res = _rec_scan(elems_flat)
    if reverse:
        res = [numpy_ops.flip(r, axis=ax) for r in res]
    return tree.pack_sequence_as(elems, res)
