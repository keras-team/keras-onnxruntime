import builtins
import math
import sys

import numpy as np

from keras.src.backend.common import is_float_dtype
from keras.src.backend.common import standardize_dtype
from keras.src.backend.config import floatx
from keras.src.random.seed_generator import SeedGenerator  # noqa: F401
from keras.src.random.seed_generator import draw_seed
from keras.src.random.seed_generator import make_default_seed  # noqa: F401
from keras_onnxruntime.src.compiler import tracing
from keras_onnxruntime.src.ops import core
from keras_onnxruntime.src.ops import numpy as numpy_ops
from keras_onnxruntime.src.tensor import wrap_module_eager_outputs


def seed_dtype():
    return "int32"


def _numpy_rng(seed_val):
    """NumPy generator from a drawn seed; int32 seed state may be negative."""
    return np.random.default_rng(np.asarray(seed_val).astype(np.uint32))


def _normalize_shape(shape):
    if isinstance(shape, (int, np.integer)):
        return (int(shape),)
    return tuple(int(d) for d in shape)


def _mix_seed_24bit(a, b=0):
    """Hashes integer seed state into a 24-bit exact `float32` integer."""
    h = (int(a) * 0x9E3779B1 + int(b) * 0x85EBCA6B + 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return float(h & 0xFFFFFF)


def _onnx_seed_attr(seed):
    if seed is None:
        return {}
    if isinstance(seed, (int, np.integer)):
        s = int(seed)
        return {"seed": float(s) if 0 <= s <= 0xFFFFFF else _mix_seed_24bit(s)}
    if isinstance(seed, SeedGenerator):
        state = seed.next()
        if tracing.is_symbolic(state):
            return {}
        arr = np.asarray(state).reshape(-1)
        return {"seed": _mix_seed_24bit(arr[0], arr[-1])}
    if tracing.is_symbolic(seed):
        return {}
    arr = np.asarray(seed).reshape(-1)
    if arr.size == 0:
        return {}
    return {"seed": _mix_seed_24bit(arr[0], arr[-1])}


def _symbolic_template(dims, dtype):
    tmpl = numpy_ops.zeros(dims, dtype=dtype)
    if tracing.is_symbolic(tmpl):
        return tmpl
    return tracing.emit(
        "Identity", [tmpl], tracing.ONNXKerasTensor(tmpl.shape, dtype)
    )


def normal(shape, mean=0.0, stddev=1.0, dtype=None, seed=None):
    dtype = core.cap_to_32bit(dtype or floatx())
    if not is_float_dtype(dtype):
        raise ValueError(
            f"`normal` requires a floating point `dtype`, got {dtype}."
        )
    dims = numpy_ops._unpack_dims(shape)
    if tracing.in_tracing_scope() or tracing.any_symbolic(dims, mean, stddev):
        comp_dt = "float32" if dtype == "bfloat16" else dtype
        tmpl = _symbolic_template(dims, comp_dt)
        z = tracing.emit(
            "RandomNormalLike",
            [tmpl],
            tracing.ONNXKerasTensor(tmpl.shape, comp_dt),
            mean=0.0,
            scale=1.0,
            **_onnx_seed_attr(seed),
        )
        if tracing.is_symbolic(stddev) or float(np.asarray(stddev)) != 1.0:
            z = numpy_ops.multiply(z, tracing.as_input(stddev, comp_dt))
        if tracing.is_symbolic(mean) or float(np.asarray(mean)) != 0.0:
            z = numpy_ops.add(z, tracing.as_input(mean, comp_dt))
        return z if comp_dt == dtype else core.cast(z, dtype)
    shape = _normalize_shape(dims)
    seed_val = draw_seed(seed)
    rng = _numpy_rng(seed_val)
    return rng.normal(loc=mean, scale=stddev, size=shape).astype(
        tracing.to_numpy_dtype(dtype)
    )


def truncated_normal(shape, mean=0.0, stddev=1.0, dtype=None, seed=None):
    dtype = core.cap_to_32bit(dtype or floatx())
    if not is_float_dtype(dtype):
        raise ValueError(
            "`truncated_normal` requires a floating point `dtype`, "
            f"got {dtype}."
        )
    if not tracing.is_symbolic(stddev) and float(np.asarray(stddev)) < 0:
        raise ValueError(f"`stddev` must be non-negative, got {stddev}.")
    dims = numpy_ops._unpack_dims(shape)
    if tracing.in_tracing_scope() or tracing.any_symbolic(dims, mean, stddev):
        # Parameterized inverse-CDF of standard normal truncated to [-2, 2]:
        # Phi(-2) = 0.02275013194817921, Phi(2) = 0.9772498680518208,
        # Z = sqrt(2) * erfinv(2 * u - 1). Approximate erfinv via Winitzki
        # + two Halley/Newton steps in float32 for machine accuracy on [-2, 2].
        from keras_onnxruntime.src.ops import math as math_ops

        comp_dt = "float32" if dtype in ("bfloat16", "float16") else dtype
        u = uniform(
            dims,
            minval=0.02275013194817921,
            maxval=0.9772498680518208,
            dtype=comp_dt,
            seed=seed,
        )
        x = numpy_ops.subtract(numpy_ops.multiply(u, 2.0), 1.0)
        a = 0.147
        ln_term = numpy_ops.log(
            numpy_ops.subtract(1.0, numpy_ops.multiply(x, x))
        )
        part = numpy_ops.add(
            2.0 / (math.pi * a), numpy_ops.multiply(ln_term, 0.5)
        )
        y = numpy_ops.multiply(
            numpy_ops.sign(x),
            numpy_ops.sqrt(
                numpy_ops.subtract(
                    numpy_ops.sqrt(
                        numpy_ops.subtract(
                            numpy_ops.multiply(part, part),
                            numpy_ops.divide(ln_term, a),
                        )
                    ),
                    part,
                )
            ),
        )
        two_over_sqrt_pi = 2.0 / math.sqrt(math.pi)
        for _ in range(2):
            err = numpy_ops.subtract(math_ops.erf(y), x)
            deriv = numpy_ops.multiply(
                two_over_sqrt_pi,
                numpy_ops.exp(numpy_ops.negative(numpy_ops.multiply(y, y))),
            )
            y = numpy_ops.subtract(y, numpy_ops.divide(err, deriv))
        z = numpy_ops.clip(numpy_ops.multiply(y, math.sqrt(2.0)), -2.0, 2.0)
        out = numpy_ops.add(
            numpy_ops.multiply(z, tracing.as_input(stddev, comp_dt)),
            tracing.as_input(mean, comp_dt),
        )
        return out if comp_dt == dtype else core.cast(out, dtype)

    shape = _normalize_shape(dims)
    seed_val = draw_seed(seed)
    rng = _numpy_rng(seed_val)
    np_dt = tracing.to_numpy_dtype(dtype)
    flat_size = math.prod(shape)
    if flat_size == 0:
        return np.empty(shape, dtype=np_dt)
    if stddev == 0.0:
        return np.full(shape, mean, dtype=np_dt)
    collected = []
    total = 0
    batch_size = max(flat_size * 2, 16)
    while total < flat_size:
        z = rng.normal(loc=0.0, scale=1.0, size=batch_size)
        valid = z[(z >= -2.0) & (z <= 2.0)]
        if valid.size:
            collected.append(valid)
            total += valid.size
    samples = np.concatenate(collected)[:flat_size]
    return (samples * stddev + mean).astype(np_dt).reshape(shape)


def uniform(shape, minval=0.0, maxval=1.0, dtype=None, seed=None):
    dtype = core.cap_to_32bit(dtype or floatx())
    if not is_float_dtype(dtype):
        raise ValueError(
            f"`uniform` requires a floating point `dtype`, got {dtype}."
        )
    dims = numpy_ops._unpack_dims(shape)
    if tracing.in_tracing_scope() or tracing.any_symbolic(dims, minval, maxval):
        comp_dt = "float32" if dtype == "bfloat16" else dtype
        tmpl = _symbolic_template(dims, comp_dt)
        u = tracing.emit(
            "RandomUniformLike",
            [tmpl],
            tracing.ONNXKerasTensor(tmpl.shape, comp_dt),
            low=0.0,
            high=1.0,
            **_onnx_seed_attr(seed),
        )
        min_sym = tracing.is_symbolic(minval)
        max_sym = tracing.is_symbolic(maxval)
        if (
            min_sym
            or max_sym
            or float(np.asarray(minval)) != 0.0
            or float(np.asarray(maxval)) != 1.0
        ):
            lo_t = tracing.as_input(minval, comp_dt)
            hi_t = tracing.as_input(maxval, comp_dt)
            u = numpy_ops.add(
                lo_t, numpy_ops.multiply(u, numpy_ops.subtract(hi_t, lo_t))
            )
        return u if comp_dt == dtype else core.cast(u, dtype)
    shape = _normalize_shape(dims)
    seed_val = draw_seed(seed)
    rng = _numpy_rng(seed_val)
    return rng.uniform(low=minval, high=maxval, size=shape).astype(
        tracing.to_numpy_dtype(dtype)
    )


def _sanitize_multinomial_logits_2d(in_2d):
    """Normalizes non-finite rows so ONNX `Multinomial` returns no OOB index."""
    x = core.cast(in_2d, "float32")
    zeros = numpy_ops.zeros_like(x)
    neg_large = numpy_ops.full_like(x, -1e9)
    has_nan = numpy_ops.any(numpy_ops.isnan(x), axis=-1, keepdims=True)
    is_pos_inf = numpy_ops.logical_and(
        numpy_ops.isinf(x), numpy_ops.greater(x, 0.0)
    )
    has_pos_inf = numpy_ops.any(is_pos_inf, axis=-1, keepdims=True)
    finite_mask = numpy_ops.isfinite(x)
    any_finite = numpy_ops.any(finite_mask, axis=-1, keepdims=True)
    safe_for_max = numpy_ops.where(finite_mask, x, -1e38)
    row_max = numpy_ops.max(safe_for_max, axis=-1, keepdims=True)
    shifted = numpy_ops.where(any_finite, numpy_ops.subtract(x, row_max), zeros)
    pos_inf_logits = numpy_ops.where(is_pos_inf, zeros, neg_large)
    out = numpy_ops.where(has_pos_inf, pos_inf_logits, shifted)
    return numpy_ops.where(has_nan, zeros, out)


def categorical(logits, num_samples, dtype="int32", seed=None):
    dtype = core.cap_to_32bit(dtype or "int32")
    if "int" not in dtype:
        raise ValueError(
            f"`categorical` requires an integer `dtype`, got {dtype}."
        )
    if tracing.is_symbolic(num_samples):
        raise NotImplementedError(
            "`categorical` with symbolic `num_samples` is not implemented yet "
            "for the onnxruntime backend."
        )
    n_samples = int(num_samples)
    if n_samples < 0:
        raise ValueError(
            f"`num_samples` must be non-negative, got {n_samples}."
        )

    if tracing.is_symbolic(logits) or tracing.in_tracing_scope():
        log_t = (
            logits
            if tracing.is_symbolic(logits)
            else tracing.as_input(
                core.convert_to_tensor(logits),
                standardize_dtype(core.convert_to_tensor(logits).dtype),
            )
        )
        if log_t.ndim < 2:
            raise ValueError(
                "`logits` must have rank >= 2 with shape "
                f"[..., num_classes], got {log_t.shape}."
            )
        if log_t.shape[-1] == 0:
            raise ValueError(
                "`logits` last dimension (`num_classes`) must be > 0."
            )
        out_batch_shape = log_t.shape[:-1]
        rt_batch = [
            log_t.shape[i]
            if log_t.shape[i] is not None
            else core.shape(log_t)[i]
            for i in range(log_t.ndim - 1)
        ]
        if n_samples == 0 or any(d == 0 for d in out_batch_shape):
            res_empty = numpy_ops.zeros((*rt_batch, n_samples), dtype=dtype)
            return (
                res_empty
                if tracing.is_symbolic(res_empty)
                else tracing.emit(
                    "Identity",
                    [res_empty],
                    tracing.ONNXKerasTensor(
                        (*out_batch_shape, n_samples), dtype
                    ),
                )
            )
        num_classes = (
            log_t.shape[-1]
            if log_t.shape[-1] is not None
            else core.shape(log_t)[-1]
        )
        was_nd = log_t.ndim > 2
        log_2d = (
            numpy_ops.reshape(log_t, (-1, num_classes)) if was_nd else log_t
        )
        seed_attrs = _onnx_seed_attr(seed)

        def _sample_non_empty(mat_2d):
            clean_2d = _sanitize_multinomial_logits_2d(mat_2d)
            raw_i64 = tracing.emit(
                "Multinomial",
                [clean_2d],
                tracing.ONNXKerasTensor((mat_2d.shape[0], n_samples), "int64"),
                sample_size=n_samples,
                dtype=tracing.to_onnx_dtype("int64"),
                **seed_attrs,
            )
            max_cls = numpy_ops.subtract(
                tracing.as_input(num_classes, "int64"),
                tracing.constant(1, "int64"),
            )
            clamped = numpy_ops.minimum(
                numpy_ops.maximum(raw_i64, tracing.constant(0, "int64")),
                max_cls,
            )
            return clamped if dtype == "int64" else core.cast(clamped, dtype)

        if log_2d.shape[0] is None:
            b_sz = core.shape(log_2d)[0]
            sampled = core.cond(
                numpy_ops.equal(b_sz, 0),
                lambda: numpy_ops.zeros((b_sz, n_samples), dtype=dtype),
                lambda: _sample_non_empty(log_2d),
            )
            sampled.shape = (None, n_samples)
        else:
            sampled = _sample_non_empty(log_2d)

        if was_nd:
            sampled = numpy_ops.reshape(sampled, (*rt_batch, n_samples))
            sampled.shape = (*out_batch_shape, n_samples)
        return sampled

    arr = core.convert_to_tensor(logits)
    if arr.ndim < 2:
        raise ValueError(
            "`logits` must have rank >= 2 with shape "
            f"[..., num_classes], got {arr.shape}."
        )
    batch_shape = arr.shape[:-1]
    num_classes = arr.shape[-1]
    if num_classes == 0:
        raise ValueError("`logits` last dimension (`num_classes`) must be > 0.")
    seed_val = draw_seed(seed)
    rng = _numpy_rng(seed_val)
    np_dt = tracing.to_numpy_dtype(dtype)
    if n_samples == 0 or math.prod(batch_shape) == 0:
        return np.empty((*batch_shape, n_samples), dtype=np_dt)
    flat = arr.astype(np.float64).reshape(-1, num_classes)
    has_nan = np.any(np.isnan(flat), axis=-1, keepdims=True)
    is_pos_inf = np.isposinf(flat)
    has_pos_inf = np.any(is_pos_inf, axis=-1, keepdims=True)
    row_max = np.max(
        np.where(np.isfinite(flat), flat, -np.inf), axis=-1, keepdims=True
    )
    row_max = np.where(np.isfinite(row_max), row_max, 0.0)
    probs = np.exp(np.where(np.isfinite(flat), flat - row_max, -np.inf))
    probs = np.where(has_pos_inf, is_pos_inf.astype(np.float64), probs)
    probs = np.where(has_nan, 1.0, probs)
    probs_sum = np.sum(probs, axis=-1, keepdims=True)
    safe_sum = np.where(probs_sum > 0.0, probs_sum, 1.0)
    probs = np.where(probs_sum > 0.0, probs / safe_sum, 1.0 / num_classes)
    cdf = np.cumsum(probs, axis=-1)
    cdf[:, -1] = 1.0
    u = rng.uniform(0.0, 1.0, size=(flat.shape[0], n_samples))
    samples = (u[..., None] >= cdf[:, None, :]).sum(axis=-1)
    samples = np.clip(samples, 0, num_classes - 1)
    return samples.reshape((*batch_shape, n_samples)).astype(np_dt)


def randint(shape, minval, maxval, dtype="int32", seed=None):
    dtype = core.cap_to_32bit(dtype or "int32")
    if "int" not in dtype:
        raise ValueError(f"`randint` requires an integer `dtype`, got {dtype}.")
    dims = numpy_ops._unpack_dims(shape)
    if tracing.in_tracing_scope() or tracing.any_symbolic(dims, minval, maxval):
        u = uniform(dims, minval=0.0, maxval=1.0, dtype="float32", seed=seed)
        lo_f = tracing.as_input(minval, "float32")
        hi_f = tracing.as_input(maxval, "float32")
        scaled = numpy_ops.add(
            lo_f, numpy_ops.multiply(u, numpy_ops.subtract(hi_f, lo_f))
        )
        clamp_dt = "uint64" if dtype == "uint64" else "int64"
        floored = tracing.as_input(numpy_ops.floor(scaled), clamp_dt)
        hi_m1 = numpy_ops.subtract(
            tracing.as_input(maxval, clamp_dt), tracing.constant(1, clamp_dt)
        )
        clamped = numpy_ops.minimum(
            numpy_ops.maximum(floored, tracing.as_input(minval, clamp_dt)),
            hi_m1,
        )
        return clamped if dtype == clamp_dt else core.cast(clamped, dtype)
    shape = _normalize_shape(dims)
    seed_val = draw_seed(seed)
    rng = _numpy_rng(seed_val)
    return rng.integers(
        low=minval, high=maxval, size=shape, dtype=tracing.to_numpy_dtype(dtype)
    )


def dropout(inputs, rate, noise_shape=None, seed=None):
    if not tracing.is_symbolic(rate):
        r_val = float(rate)
        if r_val < 0.0 or r_val > 1.0:
            raise ValueError(
                f"`rate` must be in the interval [0, 1], got {rate}."
            )
        if r_val == 0.0:
            return (
                inputs
                if tracing.is_symbolic(inputs)
                else core.convert_to_tensor(inputs)
            )
        if r_val == 1.0:
            return numpy_ops.zeros_like(inputs)
    if tracing.any_symbolic(inputs, rate) or tracing.in_tracing_scope():
        in_t = (
            inputs
            if tracing.is_symbolic(inputs)
            else core.convert_to_tensor(inputs)
        )
        in_dt = standardize_dtype(in_t.dtype)
        if noise_shape is None:
            u_shape = [
                in_t.shape[i]
                if in_t.shape[i] is not None
                else core.shape(in_t)[i]
                for i in range(in_t.ndim)
            ]
        else:
            u_shape = [
                (
                    in_t.shape[i]
                    if in_t.shape[i] is not None
                    else core.shape(in_t)[i]
                )
                if n is None
                else int(n)
                for i, n in enumerate(noise_shape)
            ]
        u = uniform(u_shape, minval=0.0, maxval=1.0, dtype="float32", seed=seed)
        if tracing.is_symbolic(rate):
            keep_prob = numpy_ops.subtract(
                tracing.constant(1.0, "float32"),
                tracing.as_input(rate, "float32"),
            )
            mask = numpy_ops.less(u, keep_prob)
            scaled = core.cast(
                numpy_ops.divide_no_nan(core.cast(in_t, "float32"), keep_prob),
                in_dt,
            )
        else:
            keep_prob = 1.0 - float(rate)
            mask = numpy_ops.less(u, keep_prob)
            scaled = numpy_ops.divide(in_t, keep_prob)
        return numpy_ops.where(mask, scaled, numpy_ops.zeros_like(in_t))
    arr = core.convert_to_tensor(inputs)
    seed_val = draw_seed(seed)
    rng = _numpy_rng(seed_val)
    if noise_shape is None:
        resolved_shape = arr.shape
    else:
        resolved_shape = tuple(
            arr.shape[i] if n is None else int(n)
            for i, n in enumerate(noise_shape)
        )
    keep_prob = 1.0 - float(rate)
    mask = np.broadcast_to(
        rng.uniform(size=resolved_shape) < keep_prob, arr.shape
    )
    scaled = (arr / np.array(keep_prob, dtype=arr.dtype)).astype(arr.dtype)
    return np.where(mask, scaled, np.zeros_like(arr))


def _derive_subseed(seed, salt):
    if seed is None:
        return None
    if isinstance(seed, (int, np.integer)):
        return (int(seed) * 1664525 + 1013904223 + int(salt)) & 0x7FFFFFFF
    return seed


def shuffle(x, axis=0, seed=None):
    from keras.src.backend.common.backend_utils import canonicalize_axis

    t = x if tracing.is_symbolic(x) else core.convert_to_tensor(x)
    ax = canonicalize_axis(int(axis), len(t.shape))
    if tracing.is_symbolic(t) or tracing.in_tracing_scope():
        t_sym = numpy_ops._as_symbolic_tensor(t)
        u = uniform((core.shape(t_sym)[ax],), dtype="float32", seed=seed)
        perm = numpy_ops.argsort(u, axis=0)
        return numpy_ops.take(t_sym, perm, axis=ax)
    seed_val = draw_seed(seed)
    rng = _numpy_rng(seed_val)
    return rng.permuted(t, axis=ax)


def gamma(shape, alpha, dtype=None, seed=None):
    dtype = core.cap_to_32bit(dtype or floatx())
    if not is_float_dtype(dtype):
        raise ValueError(f"`gamma` requires a float `dtype`, got {dtype}.")
    dims = numpy_ops._unpack_dims(shape)
    if tracing.in_tracing_scope() or tracing.any_symbolic(dims, alpha):
        a = tracing.as_input(numpy_ops._as_symbolic_tensor(alpha), "float32")
        out_tmpl = _symbolic_template(dims, "float32")
        a_b = numpy_ops.add(a, numpy_ops.zeros_like(out_tmpl, dtype="float32"))
        b_sh = core.shape(a_b)
        small = numpy_ops.less(a_b, 1.0)
        a_boost = numpy_ops.where(small, numpy_ops.add(a_b, 1.0), a_b)
        d = numpy_ops.subtract(a_boost, 1.0 / 3.0)
        c = numpy_ops.divide(1.0, numpy_ops.sqrt(numpy_ops.multiply(9.0, d)))
        z = normal(b_sh, dtype="float32", seed=_derive_subseed(seed, 11))
        v = numpy_ops.power(
            numpy_ops.maximum(
                1e-6, numpy_ops.add(1.0, numpy_ops.multiply(c, z))
            ),
            3.0,
        )
        samp = numpy_ops.multiply(d, v)
        u_boost = numpy_ops.maximum(
            1e-7,
            uniform(
                b_sh,
                minval=0.0,
                maxval=1.0,
                dtype="float32",
                seed=_derive_subseed(seed, 29),
            ),
        )
        boost_factor = numpy_ops.power(
            u_boost, numpy_ops.divide(1.0, numpy_ops.maximum(a_b, 1e-7))
        )
        samp = numpy_ops.where(
            small, numpy_ops.multiply(samp, boost_factor), samp
        )
        return samp if dtype == "float32" else core.cast(samp, dtype)
    norm_shape = _normalize_shape(dims)
    a_np = core.convert_to_tensor(alpha, dtype="float32")
    seed_val = draw_seed(seed)
    rng = _numpy_rng(seed_val)
    return rng.gamma(a_np, scale=1.0, size=norm_shape).astype(
        tracing.to_numpy_dtype(dtype)
    )


def beta(shape, alpha, beta, dtype=None, seed=None):
    dtype = core.cap_to_32bit(dtype or floatx())
    if not is_float_dtype(dtype):
        raise ValueError(f"`beta` requires a float `dtype`, got {dtype}.")
    dims = numpy_ops._unpack_dims(shape)
    if tracing.in_tracing_scope() or tracing.any_symbolic(dims, alpha, beta):
        g1 = gamma(dims, alpha, dtype="float32", seed=_derive_subseed(seed, 3))
        g2 = gamma(dims, beta, dtype="float32", seed=_derive_subseed(seed, 7))
        res = numpy_ops.divide_no_nan(g1, numpy_ops.add(g1, g2))
        return res if dtype == "float32" else core.cast(res, dtype)
    norm_shape = _normalize_shape(dims)
    a_np = core.convert_to_tensor(alpha, dtype="float32")
    b_np = core.convert_to_tensor(beta, dtype="float32")
    seed_val = draw_seed(seed)
    rng = _numpy_rng(seed_val)
    return rng.beta(a=a_np, b=b_np, size=norm_shape).astype(
        tracing.to_numpy_dtype(dtype)
    )


def binomial(shape, counts, probabilities, dtype=None, seed=None):
    dtype = core.cap_to_32bit(dtype or floatx())
    dims = numpy_ops._unpack_dims(shape)
    if tracing.in_tracing_scope() or tracing.any_symbolic(
        dims, counts, probabilities
    ):
        c_f = tracing.as_input(numpy_ops._as_symbolic_tensor(counts), "float32")
        p_f = numpy_ops.clip(
            tracing.as_input(
                numpy_ops._as_symbolic_tensor(probabilities), "float32"
            ),
            0.0,
            1.0,
        )
        tmpl = _symbolic_template(dims, "float32")
        c_b = numpy_ops.add(c_f, numpy_ops.zeros_like(tmpl, dtype="float32"))
        p_b = numpy_ops.add(p_f, numpy_ops.zeros_like(c_b, dtype="float32"))
        b_sh = core.shape(p_b)
        n_int = numpy_ops.maximum(0, core.cast(numpy_ops.floor(c_b), "int32"))
        max_n = (
            numpy_ops.max(n_int)
            if builtins.all(d is None or d > 0 for d in n_int.shape)
            else tracing.constant(0, "int32")
        )

        def _exact_trials():
            def _trial(step_i, acc):
                u_i = uniform(
                    b_sh, minval=0.0, maxval=1.0, dtype="float32", seed=None
                )
                active = numpy_ops.less(step_i, n_int)
                hit = numpy_ops.logical_and(active, numpy_ops.less(u_i, p_b))
                return numpy_ops.add(acc, core.cast(hit, "float32"))

            return core.fori_loop(
                0, max_n, _trial, numpy_ops.zeros(b_sh, dtype="float32")
            )

        def _normal_approx():
            mu = numpy_ops.multiply(core.cast(n_int, "float32"), p_b)
            var = numpy_ops.multiply(mu, numpy_ops.subtract(1.0, p_b))
            z = normal(b_sh, dtype="float32", seed=seed)
            raw = numpy_ops.round(
                numpy_ops.add(mu, numpy_ops.multiply(numpy_ops.sqrt(var), z))
            )
            return numpy_ops.clip(raw, 0.0, core.cast(n_int, "float32"))

        res = core.cond(
            numpy_ops.less_equal(max_n, 256), _exact_trials, _normal_approx
        )
        res.shape = p_b.shape
        return core.cast(res, dtype)
    norm_shape = _normalize_shape(dims)
    c_np = core.convert_to_tensor(counts).astype("int64")
    p_np = core.convert_to_tensor(probabilities, dtype="float32").astype(
        "float64"
    )
    seed_val = draw_seed(seed)
    rng = _numpy_rng(seed_val)
    return rng.binomial(n=c_np, p=p_np, size=norm_shape).astype(
        tracing.to_numpy_dtype(dtype)
    )


wrap_module_eager_outputs(sys.modules[__name__], exclude=("seed_dtype",))
