"""Compiled generation entry point for KerasHub generative models."""

import inspect
import threading

import numpy as np

from keras.src import tree
from keras.src.backend.common import standardize_dtype
from keras.src.backend.common.stateless_scope import StatelessScope
from keras_onnxruntime.src.compiler import build_session
from keras_onnxruntime.src.compiler import placeholder
from keras_onnxruntime.src.compiler import provider_cache_key
from keras_onnxruntime.src.compiler import resolve_providers
from keras_onnxruntime.src.compiler import run_session
from keras_onnxruntime.src.ops.core import convert_to_tensor
from keras_onnxruntime.src.ops.core import is_tensor
from keras_onnxruntime.src.tensor import ONNXTensor
from keras_onnxruntime.src.variable import assignment_count


def _is_dynamic_tensor_leaf(value):
    return is_tensor(value) or isinstance(value, (np.ndarray, np.generic))


def _freeze_static(value):
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return (type(value).__name__, value)
    if isinstance(value, list):
        return ("list", tuple(_freeze_static(v) for v in value))
    if isinstance(value, tuple):
        return ("tuple", tuple(_freeze_static(v) for v in value))
    if isinstance(value, (set, frozenset)):
        frozen_items = [_freeze_static(v) for v in value]
        return (
            type(value).__name__,
            tuple(sorted(frozen_items, key=repr)),
        )
    if isinstance(value, dict):
        return (
            "dict",
            tuple((k, _freeze_static(value[k])) for k in sorted(value)),
        )
    if isinstance(value, (ONNXTensor, np.ndarray, np.generic)):
        arr = np.asarray(value)
        return (
            "ndarray",
            standardize_dtype(arr.dtype),
            arr.shape,
            arr.tobytes(),
        )
    return ("obj", id(value))


def _model_weights_key(model):
    if model is None or not hasattr(model, "variables"):
        return ("global", assignment_count())
    sampler = getattr(model, "sampler", None)
    sampler_var_ids = (
        {id(v) for v in getattr(sampler, "variables", ())}
        if sampler is not None
        else set()
    )
    return tuple(
        (id(v), getattr(v, "_version", id(getattr(v, "_value", v))))
        for v in model.variables
        if id(v) not in sampler_var_ids
    )


def _sampler_key(model):
    sampler = getattr(model, "sampler", None)
    if sampler is None:
        return None
    cfg = sampler.get_config() if hasattr(sampler, "get_config") else None
    return (type(sampler), _freeze_static(cfg))


class _ArgMarker:
    __slots__ = ("kind", "payload")

    def __init__(self, kind, payload):
        self.kind = kind
        self.payload = payload


def _structure_signature(entry):
    if isinstance(entry, _ArgMarker):
        if entry.kind == "dyn":
            return ("dyn", entry.payload)
        if entry.kind in ("stat", "raw_static"):
            return (entry.kind,)
        if entry.kind == "var_pos":
            return (
                "var_pos",
                tuple(_structure_signature(v) for v in entry.payload),
            )
        if entry.kind == "var_kw":
            return (
                "var_kw",
                tuple(
                    (k, _structure_signature(entry.payload[k]))
                    for k in sorted(entry.payload)
                ),
            )
    if isinstance(entry, dict):
        return (
            "dict",
            tuple((k, _structure_signature(entry[k])) for k in sorted(entry)),
        )
    if isinstance(entry, (list, tuple)):
        return (
            type(entry).__name__,
            tuple(_structure_signature(v) for v in entry),
        )
    return ("atom", type(entry).__name__)


def make_generate_function(model, generate_step, static_argnames=()):
    """Compiles `generate_step` into a cached ONNX Runtime `InferenceSession`.

    Matches KerasHub's pluggable backend hook contract
    (`get_backend_package().make_generate_function(model, generate_step,
    static_argnames=...)`), compiling prefill + autoregressive / diffusion
    decode loops (`ops.while_loop`, `ops.fori_loop`, `ops.cond`) into a single
    zero-copy ONNX graph without any model-specific branching.
    """
    from keras_onnxruntime.src.compiler.tracing import tracing_scope

    if getattr(model, "run_eagerly", False):
        return generate_step

    static_set = frozenset(static_argnames or ())
    sig = inspect.signature(generate_step)
    var_pos_name = next(
        (
            name
            for name, p in sig.parameters.items()
            if p.kind == inspect.Parameter.VAR_POSITIONAL
        ),
        None,
    )
    var_kw_name = next(
        (
            name
            for name, p in sig.parameters.items()
            if p.kind == inspect.Parameter.VAR_KEYWORD
        ),
        None,
    )
    cache_lock = threading.Lock()
    session_cache = {}
    last_model_state_key = None
    prefer_static_batch = False

    def _prepare_call(args, kwargs, dynamic_batch, resolved_providers):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()

        arrays = []
        placeholders = []
        dyn_specs = []
        static_entries = []

        def _convert_leaf(val, allow_numeric_scalar):
            if _is_dynamic_tensor_leaf(val) or (
                allow_numeric_scalar
                and isinstance(val, (int, float))
                and not isinstance(val, bool)
            ):
                arr = convert_to_tensor(val)
                dt = standardize_dtype(arr.dtype)
                ph_shape = (
                    ((None,) + arr.shape[1:] if dynamic_batch else arr.shape)
                    if arr.ndim >= 1
                    else ()
                )
                idx = len(arrays)
                arrays.append(arr)
                placeholders.append(placeholder(ph_shape, dt))
                dyn_specs.append((dt, arr.ndim, ph_shape))
                return _ArgMarker("dyn", idx)
            static_entries.append(_freeze_static(val))
            return _ArgMarker("stat", val)

        def _convert_top_arg(val):
            top_scalar = isinstance(val, (int, float)) and not isinstance(
                val, bool
            )
            if top_scalar:
                return _convert_leaf(val, True)
            return tree.map_structure(
                lambda leaf: _convert_leaf(leaf, False), val
            )

        marked_arguments = {}
        for name, val in bound.arguments.items():
            if name in static_set:
                static_entries.append((name, _freeze_static(val)))
                marked_arguments[name] = _ArgMarker("raw_static", val)
            elif name == var_pos_name and isinstance(val, tuple):
                marked_arguments[name] = _ArgMarker(
                    "var_pos", tuple(_convert_top_arg(v) for v in val)
                )
            elif name == var_kw_name and isinstance(val, dict):
                marked_kw = {}
                for k, v in val.items():
                    if k in static_set:
                        static_entries.append((k, _freeze_static(v)))
                        marked_kw[k] = _ArgMarker("raw_static", v)
                    else:
                        marked_kw[k] = _convert_top_arg(v)
                marked_arguments[name] = _ArgMarker("var_kw", marked_kw)
            else:
                marked_arguments[name] = _convert_top_arg(val)

        def _materialize_for_trace(entry):
            if isinstance(entry, _ArgMarker):
                if entry.kind == "dyn":
                    return placeholders[entry.payload]
                if entry.kind in ("stat", "raw_static"):
                    return entry.payload
                if entry.kind == "var_pos":
                    return tuple(
                        _materialize_for_trace(v) for v in entry.payload
                    )
                if entry.kind == "var_kw":
                    return {
                        k: _materialize_for_trace(v)
                        for k, v in entry.payload.items()
                    }
            return tree.map_structure(
                lambda leaf: (
                    placeholders[leaf.payload]
                    if isinstance(leaf, _ArgMarker) and leaf.kind == "dyn"
                    else (
                        leaf.payload if isinstance(leaf, _ArgMarker) else leaf
                    )
                ),
                entry,
            )

        struct_sig = tuple(
            (name, _structure_signature(entry))
            for name, entry in marked_arguments.items()
        )
        state_key = (_model_weights_key(model), _sampler_key(model))
        cache_key = (
            dynamic_batch,
            struct_sig,
            tuple(static_entries),
            tuple(dyn_specs),
            state_key,
            provider_cache_key(resolved_providers),
        )
        return (
            cache_key,
            state_key,
            arrays,
            placeholders,
            marked_arguments,
            _materialize_for_trace,
        )

    def _trace_and_compile(
        placeholders,
        bound_template,
        marked_arguments,
        materialize_fn,
        resolved_providers,
    ):
        traced_bound = bound_template.signature.bind_partial()
        for name, entry in marked_arguments.items():
            traced_bound.arguments[name] = materialize_fn(entry)
        with StatelessScope(), tracing_scope():
            outputs = generate_step(*traced_bound.args, **traced_bound.kwargs)
        flat_outputs = tree.flatten(outputs)
        output_present = [out is not None for out in flat_outputs]
        session, input_names = build_session(
            placeholders,
            [out for out in flat_outputs if out is not None],
            providers=resolved_providers,
        )
        output_skeleton = tree.map_structure(lambda _: None, outputs)
        return session, input_names, output_skeleton, output_present

    def _lookup_cached(cache_key, state_key):
        nonlocal last_model_state_key
        with cache_lock:
            if (
                last_model_state_key is not None
                and state_key != last_model_state_key
            ):
                session_cache.clear()
            last_model_state_key = state_key
            return session_cache.get(cache_key)

    def _store_cached(cache_key, state_key, cached):
        nonlocal last_model_state_key
        with cache_lock:
            if (
                last_model_state_key is not None
                and state_key != last_model_state_key
            ):
                session_cache.clear()
            last_model_state_key = state_key
            session_cache[cache_key] = cached

    def compiled_generate(*args, **kwargs):
        nonlocal prefer_static_batch
        if getattr(model, "run_eagerly", False):
            return generate_step(*args, **kwargs)

        resolved_providers = resolve_providers()
        dynamic_batch = not prefer_static_batch
        (
            cache_key,
            state_key,
            arrays,
            placeholders,
            marked_arguments,
            materialize_fn,
        ) = _prepare_call(
            args,
            kwargs,
            dynamic_batch=dynamic_batch,
            resolved_providers=resolved_providers,
        )

        cached = _lookup_cached(cache_key, state_key)
        if cached is None:
            bound_template = sig.bind(*args, **kwargs)
            bound_template.apply_defaults()
            active_dyn_batch = dynamic_batch
            pre_assign = assignment_count()
            try:
                cached = _trace_and_compile(
                    placeholders,
                    bound_template,
                    marked_arguments,
                    materialize_fn,
                    resolved_providers,
                )
            except (ValueError, TypeError, NotImplementedError):
                if not dynamic_batch:
                    raise
                prefer_static_batch = True
                active_dyn_batch = False
                (
                    cache_key,
                    state_key,
                    arrays,
                    placeholders,
                    marked_arguments,
                    materialize_fn,
                ) = _prepare_call(
                    args,
                    kwargs,
                    dynamic_batch=False,
                    resolved_providers=resolved_providers,
                )
                cached = _lookup_cached(cache_key, state_key)
                if cached is None:
                    pre_assign = assignment_count()
                    cached = _trace_and_compile(
                        placeholders,
                        bound_template,
                        marked_arguments,
                        materialize_fn,
                        resolved_providers,
                    )
            post_state_key = (_model_weights_key(model), _sampler_key(model))
            if post_state_key != state_key or assignment_count() != pre_assign:
                (
                    cache_key,
                    state_key,
                    arrays,
                    placeholders,
                    marked_arguments,
                    materialize_fn,
                ) = _prepare_call(
                    args,
                    kwargs,
                    dynamic_batch=active_dyn_batch,
                    resolved_providers=resolved_providers,
                )
                cached = _trace_and_compile(
                    placeholders,
                    bound_template,
                    marked_arguments,
                    materialize_fn,
                    resolved_providers,
                )
            _store_cached(cache_key, state_key, cached)

        session, input_names, output_skeleton, output_present = cached
        results = iter(run_session(session, input_names, arrays))
        flat_outputs = [
            ONNXTensor(next(results), copy=False) if present else None
            for present in output_present
        ]
        return tree.pack_sequence_as(output_skeleton, flat_outputs)

    return compiled_generate
