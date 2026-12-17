import builtins
import math

import numpy as np
import scipy.special

from keras.src.backend.common import dtypes
from keras.src.backend.common import is_float_dtype
from keras.src.backend.common import standardize_data_format
from keras.src.backend.common import standardize_dtype
from keras.src.backend.common.backend_utils import canonicalize_axis
from keras.src.backend.common.backend_utils import check_conv_input_channels
from keras.src.backend.common.backend_utils import (
    check_conv_transpose_input_channels,
)
from keras.src.backend.common.backend_utils import (
    compute_adaptive_pooling_window_sizes,
)
from keras.src.backend.common.backend_utils import (
    compute_conv_transpose_output_shape,
)
from keras.src.backend.common.backend_utils import (
    compute_conv_transpose_padding_args_for_jax,
)
from keras.src.backend.config import epsilon as backend_epsilon
from keras.src.backend.config import floatx
from keras.src.utils.argument_validation import standardize_tuple
from keras_onnxruntime.src.compiler import tracing
from keras_onnxruntime.src.ops import core
from keras_onnxruntime.src.ops import numpy as numpy_ops

_SELU_ALPHA = 1.6732632423543772848170429916717
_SELU_SCALE = 1.0507009873554804934193349852946


def _op_utils():
    from keras.src.ops import operation_utils

    return operation_utils


def _activation(onnx_op, x, **attrs):
    """Traced elementwise op: the output keeps the shape and dtype of `x`."""
    return tracing.emit(onnx_op, [x], x, **attrs)


def _promote_float_input(x):
    x_t = x if tracing.is_symbolic(x) else core.convert_to_tensor(x)
    float_dtype = dtypes.promote_to_float_dtype(x_t.dtype)
    if float_dtype != standardize_dtype(x_t.dtype):
        return core.cast(x_t, float_dtype)
    return x_t


def relu(x):
    if tracing.is_symbolic(x):
        return _activation("Relu", x)
    arr = core.convert_to_tensor(x)
    return np.maximum(arr, np.array(0, dtype=arr.dtype))


def relu6(x):
    if tracing.is_symbolic(x):
        return tracing.emit(
            "Clip",
            [x, tracing.constant(0, x.dtype), tracing.constant(6, x.dtype)],
            x,
        )
    arr = core.convert_to_tensor(x)
    return np.minimum(
        np.maximum(arr, np.array(0, dtype=arr.dtype)),
        np.array(6, dtype=arr.dtype),
    )


def sigmoid(x):
    x_t = _promote_float_input(x)
    if tracing.is_symbolic(x_t):
        return _activation("Sigmoid", x_t)
    dt = standardize_dtype(x_t.dtype)
    work_dt = np.float32 if dt in ("float16", "bfloat16") else x_t.dtype
    x_w = x_t.astype(work_dt, copy=False)
    one = np.array(1.0, dtype=work_dt)
    return (one / (one + np.exp(-x_w))).astype(x_t.dtype, copy=False)


tanh = numpy_ops.tanh


def sparse_sigmoid(x):
    x_t = _promote_float_input(x)
    return numpy_ops.clip(
        numpy_ops.multiply(0.5, numpy_ops.add(x_t, 1.0)), 0.0, 1.0
    )


def softsign(x):
    x_t = _promote_float_input(x)
    return numpy_ops.divide(x_t, numpy_ops.add(numpy_ops.abs(x_t), 1.0))


def soft_shrink(x, threshold=0.5):
    x_t = _promote_float_input(x)
    t_val = (
        float(threshold) if not tracing.is_symbolic(threshold) else threshold
    )
    neg_t = (
        -t_val if not tracing.is_symbolic(t_val) else numpy_ops.negative(t_val)
    )
    return numpy_ops.where(
        numpy_ops.greater(x_t, t_val),
        numpy_ops.subtract(x_t, t_val),
        numpy_ops.where(
            numpy_ops.less(x_t, neg_t),
            numpy_ops.add(x_t, t_val),
            numpy_ops.zeros_like(x_t),
        ),
    )


def sparse_plus(x):
    x_t = _promote_float_input(x)
    mid = numpy_ops.multiply(0.25, numpy_ops.square(numpy_ops.add(x_t, 1.0)))
    return numpy_ops.where(
        numpy_ops.less_equal(x_t, -1.0),
        numpy_ops.zeros_like(x_t),
        numpy_ops.where(numpy_ops.less(x_t, 1.0), mid, x_t),
    )


def celu(x, alpha=1.0):
    x_t = _promote_float_input(x)
    a_val = float(alpha) if not tracing.is_symbolic(alpha) else alpha
    neg_branch = numpy_ops.multiply(
        a_val, numpy_ops.expm1(numpy_ops.divide(x_t, a_val))
    )
    return numpy_ops.where(numpy_ops.greater_equal(x_t, 0.0), x_t, neg_branch)


def glu(x, axis=-1):
    x_t = _promote_float_input(x)
    ax = canonicalize_axis(int(axis), len(x_t.shape))
    if x_t.shape[ax] is not None and x_t.shape[ax] % 2 != 0:
        raise ValueError(
            "axis size must be divisible by 2. "
            f"Received: x.shape={x_t.shape} with axis={axis}"
        )
    a, b = numpy_ops.split(x_t, 2, axis=ax)
    return numpy_ops.multiply(a, sigmoid(b))


def tanh_shrink(x):
    x_t = _promote_float_input(x)
    return numpy_ops.subtract(x_t, numpy_ops.tanh(x_t))


def hard_tanh(x):
    x_t = x if tracing.is_symbolic(x) else core.convert_to_tensor(x)
    if standardize_dtype(x_t.dtype) == "bool":
        x_t = _promote_float_input(x_t)
    return numpy_ops.clip(x_t, -1, 1)


def hard_shrink(x, threshold=0.5):
    x_t = _promote_float_input(x)
    t_val = (
        float(threshold) if not tracing.is_symbolic(threshold) else threshold
    )
    return numpy_ops.where(
        numpy_ops.greater(numpy_ops.abs(x_t), t_val),
        x_t,
        numpy_ops.zeros_like(x_t),
    )


def threshold(x, threshold, default_value):
    x_t = x if tracing.is_symbolic(x) else core.convert_to_tensor(x)
    out_dt = standardize_dtype(x_t.dtype)
    if out_dt == "bool":
        x_t = _promote_float_input(x_t)
        out_dt = standardize_dtype(x_t.dtype)
    def_t = (
        core.cast(default_value, out_dt)
        if tracing.is_symbolic(default_value)
        else np.asarray(default_value, dtype=tracing.to_numpy_dtype(out_dt))
    )
    return core.cast(
        numpy_ops.where(numpy_ops.greater(x_t, threshold), x_t, def_t), out_dt
    )


def mish(x):
    x_t = _promote_float_input(x)
    return numpy_ops.multiply(x_t, numpy_ops.tanh(softplus(x_t)))


def silu(x):
    x_t = _promote_float_input(x)
    if tracing.is_symbolic(x_t):
        return numpy_ops.multiply(x_t, _activation("Sigmoid", x_t))
    return (
        (x_t.astype(np.float32) * sigmoid(x_t).astype(np.float32)).astype(
            x_t.dtype
        )
        if standardize_dtype(x_t.dtype) in ("float16", "bfloat16")
        else x_t * sigmoid(x_t)
    )


swish = silu


def elu(x, alpha=1.0):
    x_t = _promote_float_input(x)
    if tracing.is_symbolic(x_t):
        return _activation("Elu", x_t, alpha=float(alpha))
    dt = standardize_dtype(x_t.dtype)
    work_dt = np.float32 if dt in ("float16", "bfloat16") else x_t.dtype
    x_w = x_t.astype(work_dt, copy=False)
    zero = np.array(0.0, dtype=work_dt)
    return np.where(
        x_w >= zero, x_w, np.array(alpha, dtype=work_dt) * np.expm1(x_w)
    ).astype(x_t.dtype, copy=False)


def selu(x):
    x_t = _promote_float_input(x)
    if tracing.is_symbolic(x_t):
        return _activation("Selu", x_t, alpha=_SELU_ALPHA, gamma=_SELU_SCALE)
    return np.array(_SELU_SCALE, dtype=x_t.dtype) * elu(x_t, alpha=_SELU_ALPHA)


def leaky_relu(x, negative_slope=0.2):
    x_t = _promote_float_input(x)
    if tracing.is_symbolic(x_t):
        return _activation("LeakyRelu", x_t, alpha=float(negative_slope))
    zero = np.array(0.0, dtype=x_t.dtype)
    slope = np.array(negative_slope, dtype=x_t.dtype)
    return np.where(x_t >= zero, x_t, slope * x_t)


def softplus(x):
    x_t = _promote_float_input(x)
    if tracing.is_symbolic(x_t):
        return _activation("Softplus", x_t)
    dt = standardize_dtype(x_t.dtype)
    work_dt = np.float32 if dt in ("float16", "bfloat16") else x_t.dtype
    x_w = x_t.astype(work_dt, copy=False)
    return np.logaddexp(x_w, np.array(0.0, dtype=work_dt)).astype(
        x_t.dtype, copy=False
    )


def log_sigmoid(x):
    x_t = _promote_float_input(x)
    return numpy_ops.negative(softplus(numpy_ops.negative(x_t)))


def hard_sigmoid(x):
    x_t = _promote_float_input(x)
    if tracing.is_symbolic(x_t):
        return _activation("HardSigmoid", x_t, alpha=1.0 / 6.0, beta=0.5)
    scaled = x_t / np.array(6.0, dtype=x_t.dtype) + np.array(
        0.5, dtype=x_t.dtype
    )
    return np.minimum(
        np.maximum(scaled, np.array(0.0, dtype=x_t.dtype)),
        np.array(1.0, dtype=x_t.dtype),
    )


def hard_silu(x):
    x_t = _promote_float_input(x)
    if tracing.is_symbolic(x_t):
        return _activation("HardSwish", x_t)
    return x_t * hard_sigmoid(x_t)


hard_swish = hard_silu


def squareplus(x, b=4):
    x_t = _promote_float_input(x)
    if tracing.any_symbolic(x_t, b):
        x_sym = x_t if tracing.is_symbolic(x_t) else core.convert_to_tensor(x_t)
        x_dtype = standardize_dtype(x_sym.dtype)
        b_in = tracing.as_input(b, x_dtype)
        return (
            x_sym + numpy_ops.sqrt(numpy_ops.multiply(x_sym, x_sym) + b_in)
        ) * 0.5
    b_arr = np.asarray(b, dtype=x_t.dtype)
    return (x_t + np.sqrt(x_t * x_t + b_arr)) / np.array(2.0, dtype=x_t.dtype)


def _softmax_or_log_softmax(x, axis, log):
    x_t = _promote_float_input(x)
    op_name = "LogSoftmax" if log else "Softmax"
    if isinstance(axis, (tuple, list)):
        if len(axis) == 0:
            return (
                numpy_ops.zeros_like(x_t) if log else numpy_ops.ones_like(x_t)
            )
        norm_axes = [canonicalize_axis(int(a), x_t.ndim) for a in axis]
        if len(set(norm_axes)) != len(norm_axes):
            raise ValueError(f"Duplicate axes in `{op_name.lower()}`: {axis}.")
        if len(norm_axes) == 1:
            return _softmax_or_log_softmax(x_t, norm_axes[0], log=log)
        keep = [i for i in range(x_t.ndim) if i not in norm_axes]
        perm = keep + norm_axes
        x_tr = numpy_ops.transpose(x_t, perm)
        if tracing.is_symbolic(x_tr):
            tr_dims = tracing.emit_shape(x_tr)
            prefix = core.slice(tr_dims, [0], [len(keep)]) if keep else None
            spec_1d = tracing.ONNXKerasTensor((1,), "int64")
            tail_prod = core.slice(tr_dims, [len(keep)], [1])
            for ax_idx in range(len(keep) + 1, x_tr.ndim):
                tail_prod = tracing.emit(
                    "Mul",
                    [tail_prod, core.slice(tr_dims, [ax_idx], [1])],
                    spec_1d,
                )
            flat_target = (
                tail_prod
                if prefix is None
                else numpy_ops.concatenate([prefix, tail_prod])
            )
            static_flat = tuple(x_tr.shape[i] for i in range(len(keep))) + (
                None
                if any(
                    x_tr.shape[i] is None for i in range(len(keep), x_tr.ndim)
                )
                else math.prod(x_tr.shape[len(keep) :]),
            )
            x_flat = tracing.emit(
                "Reshape",
                [x_tr, flat_target],
                tracing.ONNXKerasTensor(static_flat, x_tr.dtype),
                allowzero=1,
            )
            y_flat = _activation(op_name, x_flat, axis=-1)
            y_tr = tracing.emit("Reshape", [y_flat, tr_dims], x_tr, allowzero=1)
        elif x_tr.size == 0:
            y_tr = np.empty_like(x_tr)
        else:
            flat_shape = tuple(x_tr.shape[: len(keep)]) + (-1,)
            y_flat = _softmax_or_log_softmax(
                x_tr.reshape(flat_shape), -1, log=log
            )
            y_tr = y_flat.reshape(x_tr.shape)
        inv_perm = [perm.index(i) for i in range(len(perm))]
        return numpy_ops.transpose(y_tr, inv_perm)

    if axis is None:
        if x_t.ndim == 0:
            return (
                numpy_ops.zeros_like(x_t) if log else numpy_ops.ones_like(x_t)
            )
        if tracing.is_symbolic(x_t):
            flat = numpy_ops.reshape(x_t, (-1,))
            out = _activation(op_name, flat, axis=0)
            return tracing.emit(
                "Reshape", [out, tracing.emit_shape(x_t)], x_t, allowzero=1
            )
        if x_t.size == 0:
            return np.empty_like(x_t)
        flat_res = _softmax_or_log_softmax(x_t.reshape(-1), 0, log=log)
        return flat_res.reshape(x_t.shape)

    ax = canonicalize_axis(int(axis), x_t.ndim)
    if tracing.is_symbolic(x_t):
        return _activation(op_name, x_t, axis=ax)
    if x_t.size == 0:
        return np.empty_like(x_t)
    dt = standardize_dtype(x_t.dtype)
    work_dt = np.float32 if dt in ("float16", "bfloat16") else x_t.dtype
    x_w = x_t.astype(work_dt, copy=False)
    max_x = np.max(x_w, axis=ax, keepdims=True)
    max_x = np.where(np.isfinite(max_x), max_x, np.array(0.0, dtype=work_dt))
    shifted = x_w - max_x
    exp_x = np.exp(shifted)
    sum_exp = np.sum(exp_x, axis=ax, keepdims=True)
    if log:
        return (shifted - np.log(sum_exp)).astype(x_t.dtype, copy=False)
    return (exp_x / sum_exp).astype(x_t.dtype, copy=False)


def softmax(x, axis=-1):
    return _softmax_or_log_softmax(x, axis=axis, log=False)


def log_softmax(x, axis=-1):
    return _softmax_or_log_softmax(x, axis=axis, log=True)


def gelu(x, approximate=True):
    x_t = _promote_float_input(x)
    if tracing.is_symbolic(x_t):
        # `Gelu` only exists from opset 20, so build it from its formula.
        # Python floats take the dtype of `x_t`; a NumPy float64 scalar would
        # widen a float16 `x_t` to float32.
        if approximate:
            cubed = numpy_ops.multiply(numpy_ops.multiply(x_t, x_t), x_t)
            inner = float(np.sqrt(2 / np.pi)) * (x_t + 0.044715 * cubed)
            return 0.5 * x_t * (1.0 + _activation("Tanh", inner))
        return x_t * 0.5 * (1.0 + _activation("Erf", x_t / float(np.sqrt(2.0))))
    dt = standardize_dtype(x_t.dtype)
    work_dt = np.float32 if dt in ("float16", "bfloat16") else x_t.dtype
    x_w = x_t.astype(work_dt, copy=False)
    half = np.array(0.5, dtype=work_dt)
    one = np.array(1.0, dtype=work_dt)
    if approximate:
        c = np.array(np.sqrt(2.0 / np.pi), dtype=work_dt)
        k = np.array(0.044715, dtype=work_dt)
        return (
            x_w * half * (one + np.tanh(c * (x_w + k * x_w * x_w * x_w)))
        ).astype(x_t.dtype, copy=False)
    inv_sqrt2 = np.array(1.0 / np.sqrt(2.0), dtype=work_dt)
    erf_val = scipy.special.erf(x_w * inv_sqrt2).astype(work_dt)
    return (x_w * half * (one + erf_val)).astype(x_t.dtype, copy=False)


def one_hot(x, num_classes, axis=-1, dtype=None, sparse=False):
    if sparse:
        raise ValueError(
            "Unsupported value `sparse=True` in the onnxruntime backend."
        )
    if tracing.is_symbolic(num_classes):
        raise NotImplementedError(
            "`one_hot` with symbolic `num_classes` is not implemented yet "
            "for the onnxruntime backend."
        )
    depth = int(num_classes)
    if depth < 0:
        raise ValueError(f"`num_classes` must be non-negative, got {depth}.")
    out_dtype = core.cap_to_32bit(dtype or floatx())
    x_t = x if tracing.is_symbolic(x) else core.convert_to_tensor(x)
    out_rank = x_t.ndim + 1
    ax = canonicalize_axis(int(axis), out_rank)
    out_shape = list(x_t.shape)
    out_shape.insert(ax, depth)

    if tracing.is_symbolic(x_t):
        if depth == 0:
            rt_dims = [
                x_t.shape[i] if x_t.shape[i] is not None else core.shape(x_t)[i]
                for i in range(x_t.ndim)
            ]
            rt_dims.insert(ax, 0)
            if tracing.any_symbolic(rt_dims):
                return numpy_ops.zeros(rt_dims, dtype=out_dtype)
            return tracing.emit(
                "Expand",
                [
                    tracing.constant(0, out_dtype),
                    tracing.constant(rt_dims, "int64"),
                ],
                tracing.ONNXKerasTensor(out_shape, out_dtype),
            )
        idx = tracing.as_input(x_t, "int64")
        # Keras maps negative indices to all-zeros, whereas ONNX `OneHot`
        # wraps `[-depth, -1]` to `idx + depth`. Sending `idx < 0` to `depth`
        # puts it out of range so `OneHot` fills the slice with zeros.
        safe_idx = numpy_ops.where(
            numpy_ops.less(idx, tracing.constant(0, "int64")),
            tracing.constant(depth, "int64"),
            idx,
        )
        onehot_dtype = (
            out_dtype
            if out_dtype in ("int64", "float16", "float32")
            else ("float32" if is_float_dtype(out_dtype) else "int64")
        )
        was_scalar = safe_idx.ndim == 0
        if was_scalar:
            safe_idx = numpy_ops.expand_dims(safe_idx, 0)
            emit_ax = 1
            emit_shape = [1, depth]
        else:
            emit_ax = ax
            emit_shape = out_shape
        res = tracing.emit(
            "OneHot",
            [
                safe_idx,
                tracing.constant(depth, "int64"),
                tracing.constant([0, 1], onehot_dtype),
            ],
            tracing.ONNXKerasTensor(emit_shape, onehot_dtype),
            axis=emit_ax,
        )
        if was_scalar:
            res = numpy_ops.squeeze(res, axis=0)
        return res if onehot_dtype == out_dtype else core.cast(res, out_dtype)

    flat = np.asarray(x_t).reshape(-1)
    if not np.issubdtype(flat.dtype, np.integer):
        flat = flat.astype(np.int64)
    n = flat.shape[0]
    cat = np.zeros((n, depth), dtype=out_dtype)
    if depth > 0 and n > 0:
        valid = (flat >= 0) & (flat < depth)
        cat[np.arange(n)[valid], flat[valid]] = 1
    cat = cat.reshape(tuple(x_t.shape) + (depth,))
    if ax != out_rank - 1:
        cat = np.moveaxis(cat, -1, ax)
    return cat


def _check_spatial_rank(ndim, op_name):
    if ndim not in (3, 4, 5):
        raise ValueError(
            f"`{op_name}` expects a 3D, 4D, or 5D tensor (1D, 2D, or 3D "
            f"spatial dimensions), got rank {ndim}."
        )


def _validate_non_empty_spatial(in_spatial, out_spatial, op_name):
    for in_s, out_s in zip(in_spatial, out_spatial):
        if in_s is not None and in_s > 0 and out_s is not None and out_s <= 0:
            raise ValueError(
                f"`{op_name}` resulted in an empty output spatial shape "
                f"{tuple(out_spatial)} for input spatial shape "
                f"{tuple(in_spatial)}."
            )


def _to_channels_first(x, data_format):
    if data_format == "channels_first":
        return x
    perm = (0, x.ndim - 1, *range(1, x.ndim - 1))
    if tracing.is_symbolic(x):
        return numpy_ops.transpose(x, perm)
    return np.transpose(x, perm)


def _from_channels_first(x, data_format):
    if data_format == "channels_first":
        return x
    perm = (0, *range(2, x.ndim), 1)
    if tracing.is_symbolic(x):
        return numpy_ops.transpose(x, perm)
    return np.transpose(x, perm)


def _same_pads_static(in_spatial, k_spatial, strides, dilations):
    pads_begin, pads_end = [], []
    for in_s, k_s, st, dil in zip(in_spatial, k_spatial, strides, dilations):
        ek = (k_s - 1) * dil + 1
        out_s = (in_s + st - 1) // st
        pad_needed = max(0, (out_s - 1) * st + ek - in_s)
        pb = pad_needed // 2
        pads_begin.append(pb)
        pads_end.append(pad_needed - pb)
    return pads_begin, pads_end


def _pad_dynamic_same(x_nc, k_spatial, strides, dilations, constant_value=None):
    """Pads `x_nc` symbolically for clamped `padding='same'`.

    `x_nc` has shape `(B, C, *spatial)`.
    """
    dims = tracing.emit_shape(x_nc)
    zero_1d = tracing.constant([0], "int64")
    two_1d = tracing.constant([2], "int64")
    spec_1d = tracing.ONNXKerasTensor((1,), "int64")
    begins = [zero_1d, zero_1d]
    ends = [zero_1d, zero_1d]
    padded_shape = [x_nc.shape[0], x_nc.shape[1]]
    for i, (k_s, st, dil) in enumerate(zip(k_spatial, strides, dilations)):
        ek = (int(k_s) - 1) * int(dil) + 1
        in_s = core.slice(dims, [2 + i], [1])
        st_c = tracing.constant([int(st)], "int64")
        in_plus = tracing.emit(
            "Add", [in_s, tracing.constant([int(st) - 1], "int64")], spec_1d
        )
        out_s = tracing.emit("Div", [in_plus, st_c], spec_1d)
        out_m1 = tracing.emit(
            "Sub", [out_s, tracing.constant([1], "int64")], spec_1d
        )
        span = tracing.emit("Mul", [out_m1, st_c], spec_1d)
        req = tracing.emit(
            "Add", [span, tracing.constant([ek], "int64")], spec_1d
        )
        raw_pad = tracing.emit("Sub", [req, in_s], spec_1d)
        pad_needed = tracing.emit("Max", [zero_1d, raw_pad], spec_1d)
        pb = tracing.emit("Div", [pad_needed, two_1d], spec_1d)
        pe = tracing.emit("Sub", [pad_needed, pb], spec_1d)
        begins.append(pb)
        ends.append(pe)
        if x_nc.shape[2 + i] is not None:
            s_val = x_nc.shape[2 + i]
            o_val = (s_val + st - 1) // st
            pn_val = max(0, (o_val - 1) * st + ek - s_val)
            padded_shape.append(s_val + pn_val)
        else:
            padded_shape.append(None)
    pads_1d = numpy_ops.concatenate(begins + ends, axis=0)
    pad_inputs = [x_nc, pads_1d]
    if constant_value is not None:
        pad_inputs.append(tracing.constant(constant_value, x_nc.dtype))
    return tracing.emit(
        "Pad",
        pad_inputs,
        tracing.ONNXKerasTensor(padded_shape, x_nc.dtype),
        mode="constant",
    )


def _eager_conv_nc(
    x_nc, w_oik, strides, pads_begin, pads_end, dilations, groups
):
    n_spatial = x_nc.ndim - 2
    b, c_in = x_nc.shape[:2]
    c_out = w_oik.shape[0]
    k_shape = w_oik.shape[2:]
    ek = tuple((k - 1) * d + 1 for k, d in zip(k_shape, dilations))
    out_spatial = []
    for i in range(n_spatial):
        in_s = x_nc.shape[2 + i]
        padded = in_s + pads_begin[i] + pads_end[i]
        if in_s > 0 and padded < ek[i]:
            raise ValueError(
                "`conv` resulted in an empty spatial dimension along axis "
                f"{i} for input shape {x_nc.shape}."
            )
        out_s = 0 if in_s == 0 else (padded - ek[i]) // strides[i] + 1
        out_spatial.append(out_s)
    if b == 0 or c_out == 0 or any(s == 0 for s in out_spatial):
        return np.zeros((b, c_out, *out_spatial), dtype=x_nc.dtype)

    if any(pads_begin) or any(pads_end):
        pad_spec = [(0, 0), (0, 0)] + list(zip(pads_begin, pads_end))
        x_pad = np.pad(x_nc, pad_spec, mode="constant")
    else:
        x_pad = x_nc

    win = np.lib.stride_tricks.sliding_window_view(
        x_pad, ek, axis=tuple(range(2, 2 + n_spatial))
    )
    slices = [slice(None), slice(None)]
    slices.extend(slice(None, None, s) for s in strides)
    slices.extend(slice(None, None, d) for d in dilations)
    win = win[tuple(slices)]

    orig_dtype = x_nc.dtype
    work_dtype = (
        np.float32
        if standardize_dtype(orig_dtype) in ("float16", "bfloat16")
        else orig_dtype
    )
    c_per_g = c_in // groups
    o_per_g = c_out // groups
    win_g = win.reshape((b, groups, c_per_g, *out_spatial, *k_shape)).astype(
        work_dtype, copy=False
    )
    w_g = w_oik.reshape((groups, o_per_g, c_per_g, *k_shape)).astype(
        work_dtype, copy=False
    )

    sp_letters = "xyz"[:n_spatial]
    k_letters = "uvw"[:n_spatial]
    eq = f"bgc{sp_letters}{k_letters},goc{k_letters}->bgo{sp_letters}"
    out = np.einsum(eq, win_g, w_g)
    return out.reshape((b, c_out, *out_spatial)).astype(orig_dtype, copy=False)


def conv(
    inputs,
    kernel,
    strides=1,
    padding="valid",
    data_format=None,
    dilation_rate=1,
):
    data_format = standardize_data_format(data_format)
    padding = padding.lower()
    if padding not in ("valid", "same"):
        raise ValueError(
            f"`padding` must be 'valid' or 'same', received {padding!r}."
        )
    x_t = (
        inputs
        if tracing.is_symbolic(inputs)
        else core.convert_to_tensor(inputs)
    )
    k_t = (
        kernel
        if tracing.is_symbolic(kernel)
        else core.convert_to_tensor(kernel)
    )
    _check_spatial_rank(x_t.ndim, "conv")
    if k_t.ndim != x_t.ndim:
        raise ValueError(
            f"`kernel` rank ({k_t.ndim}) must match `inputs` rank ({x_t.ndim})."
        )
    n_spatial = x_t.ndim - 2
    strides_t = standardize_tuple(strides, n_spatial, "strides")
    dilations_t = standardize_tuple(dilation_rate, n_spatial, "dilation_rate")

    in_ch = x_t.shape[-1] if data_format == "channels_last" else x_t.shape[1]
    k_in_ch = k_t.shape[-2]
    out_ch = k_t.shape[-1]
    if k_in_ch is None or out_ch is None:
        raise ValueError(
            "`conv` requires static channel dimensions on `kernel`, "
            f"got {k_t.shape}."
        )
    if in_ch is not None:
        if k_in_ch <= 0 or in_ch % k_in_ch != 0:
            raise ValueError(
                "The number of input channels must be evenly divisible by "
                f"kernel's input channels. Received input channels={in_ch} "
                f"and kernel input channels={k_in_ch}."
            )
        groups = in_ch // k_in_ch
    else:
        groups = 1
    if out_ch % groups != 0:
        raise ValueError(
            "The number of output filters must be evenly divisible by "
            f"groups ({groups}), got {out_ch}."
        )

    out_shape = _op_utils().compute_conv_output_shape(
        x_t.shape,
        out_ch,
        k_t.shape[:-2],
        strides_t,
        padding,
        data_format,
        dilations_t,
    )
    in_sp = x_t.shape[1:-1] if data_format == "channels_last" else x_t.shape[2:]
    out_sp = (
        out_shape[1:-1] if data_format == "channels_last" else out_shape[2:]
    )
    _validate_non_empty_spatial(in_sp, out_sp, "conv")

    out_dtype = numpy_ops._promote(x_t, k_t)
    w_perm = (k_t.ndim - 1, k_t.ndim - 2, *range(n_spatial))

    if tracing.any_symbolic(x_t, k_t):
        if any(k is None for k in k_t.shape[:-2]):
            raise NotImplementedError(
                "`conv` with unknown kernel spatial dimensions is not "
                "implemented yet."
            )
        x_in = tracing.as_input(x_t, out_dtype)
        k_in = tracing.as_input(k_t, out_dtype)
        x_nc = _to_channels_first(x_in, data_format)
        w_oik = (
            numpy_ops.transpose(k_in, w_perm)
            if tracing.is_symbolic(k_in)
            else np.transpose(k_in, w_perm)
        )
        nc_out_shape = (out_shape[0], out_ch, *out_sp)
        ek_t = tuple(
            (k - 1) * d + 1 for k, d in zip(k_t.shape[:-2], dilations_t)
        )
        if padding == "valid" or all(ek == 1 for ek in ek_t):
            pad_kwargs = {"auto_pad": "VALID"}
        elif all(s is not None for s in in_sp):
            pb, pe = _same_pads_static(
                in_sp, k_t.shape[:-2], strides_t, dilations_t
            )
            pad_kwargs = {"pads": pb + pe}
        elif all(
            d == 1 and ek >= st
            for d, ek, st in zip(dilations_t, ek_t, strides_t)
        ):
            pad_kwargs = {"auto_pad": "SAME_UPPER"}
        else:
            x_nc = _pad_dynamic_same(
                x_nc, k_t.shape[:-2], strides_t, dilations_t
            )
            pad_kwargs = {"auto_pad": "VALID"}
        y_nc = tracing.emit(
            "Conv",
            [x_nc, w_oik],
            tracing.ONNXKerasTensor(nc_out_shape, out_dtype),
            strides=list(strides_t),
            dilations=list(dilations_t),
            group=int(groups),
            **pad_kwargs,
        )
        return _from_channels_first(y_nc, data_format)

    x_nc = _to_channels_first(x_t.astype(out_dtype, copy=False), data_format)
    w_oik = np.transpose(k_t.astype(out_dtype, copy=False), w_perm)
    if padding == "valid":
        pb = pe = (0,) * n_spatial
    else:
        pb, pe = _same_pads_static(
            x_nc.shape[2:], k_t.shape[:-2], strides_t, dilations_t
        )
    y_nc = _eager_conv_nc(x_nc, w_oik, strides_t, pb, pe, dilations_t, groups)
    return _from_channels_first(y_nc, data_format)


def depthwise_conv(
    inputs,
    kernel,
    strides=1,
    padding="valid",
    data_format=None,
    dilation_rate=1,
):
    data_format = standardize_data_format(data_format)
    x_t = (
        inputs
        if tracing.is_symbolic(inputs)
        else core.convert_to_tensor(inputs)
    )
    k_t = (
        kernel
        if tracing.is_symbolic(kernel)
        else core.convert_to_tensor(kernel)
    )
    _check_spatial_rank(x_t.ndim, "depthwise_conv")
    if k_t.ndim != x_t.ndim:
        raise ValueError(
            f"`kernel` rank ({k_t.ndim}) must match `inputs` rank ({x_t.ndim})."
        )
    check_conv_input_channels(x_t, k_t, data_format)
    if k_t.shape[-2] is None or k_t.shape[-1] is None:
        raise ValueError(
            "`depthwise_conv` requires static channel and multiplier "
            f"dimensions on `kernel`, got {k_t.shape}."
        )
    grouped_shape = tuple(k_t.shape[:-2]) + (1, k_t.shape[-2] * k_t.shape[-1])
    k_grouped = (
        numpy_ops.reshape(k_t, grouped_shape)
        if tracing.is_symbolic(k_t)
        else k_t.reshape(grouped_shape)
    )
    return conv(
        x_t,
        k_grouped,
        strides=strides,
        padding=padding,
        data_format=data_format,
        dilation_rate=dilation_rate,
    )


def separable_conv(
    inputs,
    depthwise_kernel,
    pointwise_kernel,
    strides=1,
    padding="valid",
    data_format=None,
    dilation_rate=1,
):
    data_format = standardize_data_format(data_format)
    hidden = depthwise_conv(
        inputs,
        depthwise_kernel,
        strides=strides,
        padding=padding,
        data_format=data_format,
        dilation_rate=dilation_rate,
    )
    return conv(
        hidden,
        pointwise_kernel,
        strides=1,
        padding="valid",
        data_format=data_format,
        dilation_rate=1,
    )


def conv_transpose(
    inputs,
    kernel,
    strides=1,
    padding="valid",
    output_padding=None,
    data_format=None,
    dilation_rate=1,
):
    data_format = standardize_data_format(data_format)
    padding = padding.lower()
    if padding not in ("valid", "same"):
        raise ValueError(
            f"`padding` must be 'valid' or 'same', received {padding!r}."
        )
    x_t = (
        inputs
        if tracing.is_symbolic(inputs)
        else core.convert_to_tensor(inputs)
    )
    k_t = (
        kernel
        if tracing.is_symbolic(kernel)
        else core.convert_to_tensor(kernel)
    )
    _check_spatial_rank(x_t.ndim, "conv_transpose")
    if k_t.ndim != x_t.ndim:
        raise ValueError(
            f"`kernel` rank ({k_t.ndim}) must match `inputs` rank ({x_t.ndim})."
        )
    check_conv_transpose_input_channels(x_t, k_t, data_format)
    n_spatial = x_t.ndim - 2
    strides_t = standardize_tuple(strides, n_spatial, "strides")
    dilations_t = standardize_tuple(dilation_rate, n_spatial, "dilation_rate")
    out_pad_t = (
        None
        if output_padding is None
        else standardize_tuple(
            output_padding, n_spatial, "output_padding", allow_zero=True
        )
    )
    if out_pad_t is not None:
        for op, st in zip(out_pad_t, strides_t):
            if op < 0 or op >= st:
                raise ValueError(
                    "`output_padding` must satisfy "
                    "`0 <= output_padding < stride`, "
                    f"got output_padding={out_pad_t} and strides={strides_t}."
                )
    if any(d is None for d in k_t.shape):
        raise ValueError(
            "`conv_transpose` requires static dimensions on `kernel`, "
            f"got {k_t.shape}."
        )

    out_ch = k_t.shape[-2]
    out_shape = compute_conv_transpose_output_shape(
        x_t.shape,
        k_t.shape[:-2],
        out_ch,
        strides_t,
        padding,
        out_pad_t,
        data_format,
        dilations_t,
    )
    in_sp = x_t.shape[1:-1] if data_format == "channels_last" else x_t.shape[2:]
    out_sp = (
        out_shape[1:-1] if data_format == "channels_last" else out_shape[2:]
    )
    _validate_non_empty_spatial(in_sp, out_sp, "conv_transpose")

    out_dtype = numpy_ops._promote(x_t, k_t)
    # Keras kernel: (*spatial, C_out, C_in) -> ONNX ConvTranspose:
    # (C_in, C_out, *spatial)
    w_perm = (k_t.ndim - 1, k_t.ndim - 2, *range(n_spatial))
    jax_pads = compute_conv_transpose_padding_args_for_jax(
        x_t.shape, k_t.shape, strides_t, padding, out_pad_t, dilations_t
    )

    if tracing.any_symbolic(x_t, k_t):
        x_in = tracing.as_input(x_t, out_dtype)
        k_in = tracing.as_input(k_t, out_dtype)
        x_nc = _to_channels_first(x_in, data_format)
        w_iok = (
            numpy_ops.transpose(k_in, w_perm)
            if tracing.is_symbolic(k_in)
            else np.transpose(k_in, w_perm)
        )
        pads_begin, pads_end, onnx_opad, extra_right = [], [], [], []
        for (lp, rp), k_s, st, dil in zip(
            jax_pads, k_t.shape[:-2], strides_t, dilations_t
        ):
            ek = (k_s - 1) * dil + 1
            cb = (ek - 1) - lp
            ce = (ek - 1) - rp
            pads_begin.append(cb)
            if ce >= 0:
                pads_end.append(ce)
                onnx_opad.append(0)
                extra_right.append(0)
            else:
                pads_end.append(0)
                op = min(-ce, st - 1)
                onnx_opad.append(op)
                extra_right.append(-ce - op)

        ct_sp = [
            None if s is None else s - er for s, er in zip(out_sp, extra_right)
        ]
        y_nc = tracing.emit(
            "ConvTranspose",
            [x_nc, w_iok],
            tracing.ONNXKerasTensor((out_shape[0], out_ch, *ct_sp), out_dtype),
            strides=list(strides_t),
            dilations=list(dilations_t),
            pads=pads_begin + pads_end,
            output_padding=onnx_opad,
        )
        if any(extra_right):
            pad_pairs = [(0, 0), (0, 0)] + [(0, er) for er in extra_right]
            y_nc = numpy_ops.pad(y_nc, pad_pairs, mode="constant")
        return _from_channels_first(y_nc, data_format)

    x_nc = _to_channels_first(x_t.astype(out_dtype, copy=False), data_format)
    w_iok = np.transpose(k_t.astype(out_dtype, copy=False), w_perm)
    b, c_in = x_nc.shape[:2]
    up_spatial = [
        0 if s_in == 0 else (s_in - 1) * st + 1
        for s_in, st in zip(x_nc.shape[2:], strides_t)
    ]
    x_up = np.zeros((b, c_in, *up_spatial), dtype=out_dtype)
    if b > 0 and all(s > 0 for s in up_spatial):
        up_slices = [slice(None), slice(None)] + [
            slice(None, None, st) for st in strides_t
        ]
        x_up[tuple(up_slices)] = x_nc
    pb = [lp for lp, _ in jax_pads]
    pe = [rp for _, rp in jax_pads]
    flip_axes = tuple(range(2, 2 + n_spatial))
    w_oik = np.flip(w_iok, axis=flip_axes).transpose((1, 0, *flip_axes))
    y_nc = _eager_conv_nc(
        x_up, w_oik, (1,) * n_spatial, pb, pe, dilations_t, groups=1
    )
    return _from_channels_first(y_nc, data_format)


def _pool(inputs, pool_size, strides, padding, data_format, mode):
    data_format = standardize_data_format(data_format)
    padding = padding.lower()
    if padding not in ("valid", "same"):
        raise ValueError(
            f"`padding` must be 'valid' or 'same', received {padding!r}."
        )
    op_label = "max_pool" if mode == "max" else "average_pool"
    x_t = (
        _promote_float_input(inputs)
        if mode == "avg"
        else (
            inputs
            if tracing.is_symbolic(inputs)
            else core.convert_to_tensor(inputs)
        )
    )
    _check_spatial_rank(x_t.ndim, op_label)
    n_spatial = x_t.ndim - 2
    pool_t = standardize_tuple(pool_size, n_spatial, "pool_size")
    strides_t = (
        pool_t
        if strides is None
        else standardize_tuple(strides, n_spatial, "strides")
    )
    out_shape = _op_utils().compute_pooling_output_shape(
        x_t.shape, pool_t, strides_t, padding, data_format
    )
    in_sp = x_t.shape[1:-1] if data_format == "channels_last" else x_t.shape[2:]
    out_sp = (
        out_shape[1:-1] if data_format == "channels_last" else out_shape[2:]
    )
    _validate_non_empty_spatial(in_sp, out_sp, op_label)
    x_dtype = standardize_dtype(x_t.dtype)

    if tracing.is_symbolic(x_t):
        x_nc = _to_channels_first(x_t, data_format)
        ch = x_nc.shape[1]
        nc_out_shape = (out_shape[0], ch, *out_sp)
        out_spec = tracing.ONNXKerasTensor(nc_out_shape, x_dtype)
        op_type = "MaxPool" if mode == "max" else "AveragePool"
        extra = {"count_include_pad": 0} if mode == "avg" else {}
        if padding == "valid" or all(p == 1 for p in pool_t):
            y_nc = tracing.emit(
                op_type,
                [x_nc],
                out_spec,
                kernel_shape=list(pool_t),
                strides=list(strides_t),
                auto_pad="VALID",
                **extra,
            )
        elif all(s is not None for s in in_sp):
            pb, pe = _same_pads_static(
                in_sp, pool_t, strides_t, (1,) * n_spatial
            )
            y_nc = tracing.emit(
                op_type,
                [x_nc],
                out_spec,
                kernel_shape=list(pool_t),
                strides=list(strides_t),
                pads=pb + pe,
                **extra,
            )
        elif all(p >= st for p, st in zip(pool_t, strides_t)):
            y_nc = tracing.emit(
                op_type,
                [x_nc],
                out_spec,
                kernel_shape=list(pool_t),
                strides=list(strides_t),
                auto_pad="SAME_UPPER",
                **extra,
            )
        elif mode == "max":
            fill = (
                float(-np.inf)
                if is_float_dtype(x_dtype)
                else int(np.iinfo(np.dtype(x_dtype)).min)
            )
            x_pad = _pad_dynamic_same(
                x_nc, pool_t, strides_t, (1,) * n_spatial, constant_value=fill
            )
            y_nc = tracing.emit(
                "MaxPool",
                [x_pad],
                out_spec,
                kernel_shape=list(pool_t),
                strides=list(strides_t),
                auto_pad="VALID",
            )
        else:
            work_dtype = (
                "float32" if x_dtype in ("float16", "bfloat16") else x_dtype
            )
            x_work = (
                core.cast(x_nc, work_dtype) if work_dtype != x_dtype else x_nc
            )
            x_pad = _pad_dynamic_same(
                x_work, pool_t, strides_t, (1,) * n_spatial
            )
            m_pad = _pad_dynamic_same(
                numpy_ops.ones_like(x_work), pool_t, strides_t, (1,) * n_spatial
            )
            work_spec = tracing.ONNXKerasTensor(nc_out_shape, work_dtype)
            num = tracing.emit(
                "AveragePool",
                [x_pad],
                work_spec,
                kernel_shape=list(pool_t),
                strides=list(strides_t),
                auto_pad="VALID",
            )
            den = tracing.emit(
                "AveragePool",
                [m_pad],
                work_spec,
                kernel_shape=list(pool_t),
                strides=list(strides_t),
                auto_pad="VALID",
            )
            y_nc = numpy_ops.divide(num, den)
            if work_dtype != x_dtype:
                y_nc = core.cast(y_nc, x_dtype)
        return _from_channels_first(y_nc, data_format)

    x_nc = _to_channels_first(x_t, data_format)
    b, ch = x_nc.shape[:2]
    if padding == "valid":
        pb = pe = (0,) * n_spatial
    else:
        pb, pe = _same_pads_static(
            x_nc.shape[2:], pool_t, strides_t, (1,) * n_spatial
        )
    if b == 0 or ch == 0 or any(s == 0 for s in out_sp):
        y_nc = np.zeros((b, ch, *out_sp), dtype=x_nc.dtype)
        return _from_channels_first(y_nc, data_format)

    sp_axes = tuple(range(2, 2 + n_spatial))
    win_axes = tuple(range(2 + n_spatial, 2 + 2 * n_spatial))
    slices = [slice(None), slice(None)] + [
        slice(None, None, s) for s in strides_t
    ]

    if mode == "max":
        fill = (
            -np.inf
            if is_float_dtype(standardize_dtype(x_nc.dtype))
            else np.iinfo(x_nc.dtype).min
        )
        if any(pb) or any(pe):
            pad_spec = [(0, 0), (0, 0)] + list(zip(pb, pe))
            x_pad = np.pad(
                x_nc, pad_spec, mode="constant", constant_values=fill
            )
        else:
            x_pad = x_nc
        win = np.lib.stride_tricks.sliding_window_view(
            x_pad, pool_t, axis=sp_axes
        )[tuple(slices)]
        y_nc = np.max(win, axis=win_axes)
    else:
        work_dtype = (
            np.float32
            if standardize_dtype(x_nc.dtype) in ("float16", "bfloat16")
            else x_nc.dtype
        )
        x_work = x_nc.astype(work_dtype, copy=False)
        if any(pb) or any(pe):
            pad_spec = [(0, 0), (0, 0)] + list(zip(pb, pe))
            x_pad = np.pad(
                x_work, pad_spec, mode="constant", constant_values=0.0
            )
            mask = np.ones((1, 1, *x_nc.shape[2:]), dtype=work_dtype)
            mask_pad = np.pad(
                mask, pad_spec, mode="constant", constant_values=0.0
            )
            win = np.lib.stride_tricks.sliding_window_view(
                x_pad, pool_t, axis=sp_axes
            )[tuple(slices)]
            cnt = np.lib.stride_tricks.sliding_window_view(
                mask_pad, pool_t, axis=sp_axes
            )[tuple(slices)]
            y_nc = (
                np.sum(win, axis=win_axes) / np.sum(cnt, axis=win_axes)
            ).astype(x_nc.dtype, copy=False)
        else:
            win = np.lib.stride_tricks.sliding_window_view(
                x_work, pool_t, axis=sp_axes
            )[tuple(slices)]
            y_nc = np.mean(win, axis=win_axes).astype(x_nc.dtype, copy=False)
    return _from_channels_first(y_nc, data_format)


def max_pool(
    inputs, pool_size, strides=None, padding="valid", data_format=None
):
    return _pool(inputs, pool_size, strides, padding, data_format, mode="max")


def average_pool(
    inputs, pool_size, strides=None, padding="valid", data_format=None
):
    return _pool(inputs, pool_size, strides, padding, data_format, mode="avg")


def moments(x, axes, keepdims=False, synchronized=False):
    if synchronized:
        raise NotImplementedError(
            "Argument `synchronized=True` is not supported with the "
            "onnxruntime backend."
        )
    mean_out, var_out, res_dtype, work_dtype = numpy_ops._mean_and_var(
        x, axis=axes, keepdims=keepdims
    )
    if res_dtype in ("float16", "bfloat16"):
        finfo = numpy_ops._float_finfo(res_dtype)
        lo, hi = float(finfo.min), float(finfo.max)
        mean_out = core.cast(numpy_ops.clip(mean_out, lo, hi), res_dtype)
        var_out = core.cast(numpy_ops.clip(var_out, lo, hi), res_dtype)
    elif res_dtype != work_dtype:
        mean_out = core.cast(mean_out, res_dtype)
        var_out = core.cast(var_out, res_dtype)
    return mean_out, var_out


def _can_fuse_last_axis_param(param, last_dim):
    if param is None:
        return True
    p_shape = (
        param.shape if tracing.is_symbolic(param) else np.asarray(param).shape
    )
    if len(p_shape) == 0 or p_shape[-1] is None:
        return False
    if any(d != 1 for d in p_shape[:-1]):
        return False
    return last_dim is None or p_shape[-1] == last_dim


def layer_normalization(
    x, gamma=None, beta=None, axis=-1, epsilon=None, rms_scaling=False
):
    eps = float(backend_epsilon() if epsilon is None else epsilon)
    x_t = x if tracing.is_symbolic(x) else core.convert_to_tensor(x)
    orig_dtype = standardize_dtype(x_t.dtype)
    compute_dtype = "float64" if orig_dtype == "float64" else "float32"
    x_w = core.cast(x_t, compute_dtype) if orig_dtype != compute_dtype else x_t

    if x_w.ndim == 0:
        out = numpy_ops.zeros_like(x_w)
        if not rms_scaling and beta is not None:
            b_w = (
                core.cast(beta, compute_dtype)
                if tracing.is_symbolic(beta)
                else np.asarray(beta, dtype=compute_dtype)
            )
            out = out + b_w
        return (
            out if compute_dtype == orig_dtype else core.cast(out, orig_dtype)
        )

    raw_axes = [axis] if isinstance(axis, (int, np.integer)) else list(axis)
    norm_axes = sorted({canonicalize_axis(int(a), x_w.ndim) for a in raw_axes})
    last_dim = x_w.shape[-1]

    if (
        tracing.any_symbolic(x, gamma, beta)
        and not rms_scaling
        and norm_axes == [x_w.ndim - 1]
        and (gamma is not None or last_dim is not None)
        and _can_fuse_last_axis_param(gamma, last_dim)
        and _can_fuse_last_axis_param(beta, last_dim)
    ):
        if gamma is not None:
            s_in = tracing.as_input(gamma, compute_dtype)
            if s_in.ndim != 1:
                s_in = (
                    numpy_ops.reshape(s_in, (-1,))
                    if tracing.is_symbolic(s_in)
                    else s_in.reshape(-1)
                )
        else:
            s_in = tracing.constant(
                np.ones((last_dim,), dtype=compute_dtype), compute_dtype
            )
        ln_inputs = [x_w, s_in]
        if beta is not None:
            b_in = tracing.as_input(beta, compute_dtype)
            if b_in.ndim != 1:
                b_in = (
                    numpy_ops.reshape(b_in, (-1,))
                    if tracing.is_symbolic(b_in)
                    else b_in.reshape(-1)
                )
            ln_inputs.append(b_in)
        out = tracing.emit(
            "LayerNormalization",
            ln_inputs,
            tracing.ONNXKerasTensor(x_w.shape, compute_dtype),
            axis=-1,
            epsilon=eps,
        )
        return (
            out if compute_dtype == orig_dtype else core.cast(out, orig_dtype)
        )

    def _broadcast_param(param):
        if param is None:
            return None
        p_w = (
            core.cast(param, compute_dtype)
            if tracing.is_symbolic(param)
            else np.asarray(param, dtype=compute_dtype)
        )
        if p_w.ndim != x_w.ndim and norm_axes != [x_w.ndim - 1]:
            b_shape = [1] * x_w.ndim
            x_rt_shape = None
            for idx_k, ax_i in enumerate(norm_axes):
                if p_w.ndim == len(norm_axes) and p_w.shape[idx_k] is not None:
                    b_shape[ax_i] = p_w.shape[idx_k]
                elif x_w.shape[ax_i] is not None:
                    b_shape[ax_i] = x_w.shape[ax_i]
                else:
                    if x_rt_shape is None:
                        x_rt_shape = core.shape(x_w)
                    b_shape[ax_i] = x_rt_shape[ax_i]
            return (
                numpy_ops.reshape(p_w, b_shape)
                if tracing.any_symbolic(p_w, b_shape)
                else p_w.reshape(b_shape)
            )
        return p_w

    mean_w, var_w = moments(x_w, axes=norm_axes, keepdims=True)
    inv = numpy_ops.reciprocal(numpy_ops.sqrt(var_w + eps))
    g_w = _broadcast_param(gamma)
    if rms_scaling:
        out = numpy_ops.multiply(x_w, inv)
        if g_w is not None:
            out = numpy_ops.multiply(out, g_w)
        return (
            out if compute_dtype == orig_dtype else core.cast(out, orig_dtype)
        )

    if g_w is not None:
        inv = numpy_ops.multiply(inv, g_w)
    out = numpy_ops.multiply(numpy_ops.subtract(x_w, mean_w), inv)
    b_w = _broadcast_param(beta)
    if b_w is not None:
        out = numpy_ops.add(out, b_w)
    return out if compute_dtype == orig_dtype else core.cast(out, orig_dtype)


def rms_normalization(x, scale=None, axis=-1, epsilon=None):
    eps = float(backend_epsilon() if epsilon is None else epsilon)
    x_t = x if tracing.is_symbolic(x) else core.convert_to_tensor(x)
    orig_dtype = standardize_dtype(x_t.dtype)
    compute_dtype = "float64" if orig_dtype == "float64" else "float32"
    x_w = core.cast(x_t, compute_dtype) if orig_dtype != compute_dtype else x_t
    if x_w.ndim == 0:
        x_w = numpy_ops.expand_dims(x_w, 0)
    if isinstance(axis, (tuple, list)):
        axis = sorted(int(a) for a in axis)
    mean_sq = numpy_ops.mean(
        numpy_ops.multiply(x_w, x_w), axis=axis, keepdims=True
    )
    inv_rms = numpy_ops.reciprocal(numpy_ops.sqrt(mean_sq + eps))
    out = numpy_ops.multiply(x_w, inv_rms)
    if scale is not None:
        s_w = (
            core.cast(scale, compute_dtype)
            if tracing.is_symbolic(scale)
            else np.asarray(scale, dtype=compute_dtype)
        )
        out = numpy_ops.multiply(out, s_w)
    return out if compute_dtype == orig_dtype else core.cast(out, orig_dtype)


def batch_normalization(
    x, mean, variance, axis, offset=None, scale=None, epsilon=1e-3
):
    eps = float(epsilon)
    x_t = x if tracing.is_symbolic(x) else core.convert_to_tensor(x)
    if x_t.ndim == 0:
        raise ValueError("`batch_normalization` requires rank >= 1.")
    ax = canonicalize_axis(int(axis), x_t.ndim)
    ch_dim = x_t.shape[ax]

    for name, vec in (
        ("mean", mean),
        ("variance", variance),
        ("offset", offset),
        ("scale", scale),
    ):
        if vec is None:
            continue
        v_shape = (
            vec.shape if tracing.is_symbolic(vec) else np.asarray(vec).shape
        )
        if len(v_shape) != 1 or (
            ch_dim is not None
            and v_shape[0] is not None
            and v_shape[0] != ch_dim
        ):
            raise ValueError(
                f"Argument `{name}` must be a 1D vector of length "
                f"{ch_dim}, got shape {v_shape}."
            )

    orig_dtype = standardize_dtype(x_t.dtype)
    compute_dtype = "float64" if orig_dtype == "float64" else "float32"

    if tracing.any_symbolic(x_t, mean, variance, offset, scale):
        x_w = (
            core.cast(x_t, compute_dtype)
            if tracing.is_symbolic(x_t)
            else tracing.constant(x_t, compute_dtype)
        )
        m_w = tracing.as_input(mean, compute_dtype)
        v_w = tracing.as_input(variance, compute_dtype)
        if scale is not None:
            s_w = tracing.as_input(scale, compute_dtype)
        elif tracing.is_symbolic(m_w):
            s_w = numpy_ops.ones_like(m_w, dtype=compute_dtype)
        else:
            s_w = tracing.constant(np.ones_like(m_w), compute_dtype)
        if offset is not None:
            b_w = tracing.as_input(offset, compute_dtype)
        elif tracing.is_symbolic(m_w):
            b_w = numpy_ops.zeros_like(m_w, dtype=compute_dtype)
        else:
            b_w = tracing.constant(np.zeros_like(m_w), compute_dtype)

        was_1d = x_w.ndim == 1
        if was_1d:
            x_nc = (
                numpy_ops.expand_dims(x_w, 0)
                if tracing.is_symbolic(x_w)
                else np.expand_dims(x_w, 0)
            )
            perm = None
        elif ax != 1:
            perm = [0, ax] + [i for i in range(1, x_w.ndim) if i != ax]
            if ax == 0:
                perm = [1, 0] + list(range(2, x_w.ndim))
            x_nc = (
                numpy_ops.transpose(x_w, perm)
                if tracing.is_symbolic(x_w)
                else np.transpose(x_w, perm)
            )
        else:
            perm = None
            x_nc = x_w

        y_nc = tracing.emit(
            "BatchNormalization",
            [x_nc, s_w, b_w, m_w, v_w],
            tracing.ONNXKerasTensor(x_nc.shape, compute_dtype),
            epsilon=eps,
        )
        if was_1d:
            out = numpy_ops.squeeze(y_nc, axis=0)
        elif perm is not None:
            inv_perm = [perm.index(i) for i in range(len(perm))]
            out = numpy_ops.transpose(y_nc, inv_perm)
        else:
            out = y_nc
        return (
            out if compute_dtype == orig_dtype else core.cast(out, orig_dtype)
        )

    x_w = x_t.astype(compute_dtype, copy=False)
    b_shape = [1] * x_w.ndim
    b_shape[ax] = -1
    m_b = np.asarray(mean, dtype=compute_dtype).reshape(b_shape)
    v_b = np.asarray(variance, dtype=compute_dtype).reshape(b_shape)
    inv = 1.0 / np.sqrt(v_b + eps)
    if scale is not None:
        inv = inv * np.asarray(scale, dtype=compute_dtype).reshape(b_shape)
    out = (x_w - m_b) * inv
    if offset is not None:
        out = out + np.asarray(offset, dtype=compute_dtype).reshape(b_shape)
    return out.astype(orig_dtype, copy=False)


def dot_product_attention(
    query,
    key,
    value,
    bias=None,
    mask=None,
    scale=None,
    is_causal=False,
    flash_attention=None,
    attn_logits_soft_cap=None,
):
    if flash_attention:
        raise ValueError(
            "Flash attention is not supported in the onnxruntime backend."
        )
    if attn_logits_soft_cap is not None:
        raise ValueError(
            "attn_logits_soft_cap is only supported for JAX on TPU. "
            "Set attn_logits_soft_cap=None when not using JAX on TPU."
        )
    q = query if tracing.is_symbolic(query) else core.convert_to_tensor(query)
    k = key if tracing.is_symbolic(key) else core.convert_to_tensor(key)
    v = value if tracing.is_symbolic(value) else core.convert_to_tensor(value)
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            "`dot_product_attention` requires 4D `query`, `key`, and `value` "
            f"tensors, got shapes {q.shape}, {k.shape}, {v.shape}."
        )
    if (
        q.shape[3] is not None
        and k.shape[3] is not None
        and q.shape[3] != k.shape[3]
    ):
        raise ValueError(
            "`query` and `key` must share the same head dimension, "
            f"got {q.shape[3]} vs {k.shape[3]}."
        )
    if (
        k.shape[1] is not None
        and v.shape[1] is not None
        and k.shape[1] != v.shape[1]
    ):
        raise ValueError(
            "`key` and `value` must share the same sequence length, "
            f"got {k.shape[1]} vs {v.shape[1]}."
        )
    n_heads = q.shape[2]
    kv_heads = k.shape[2]
    if (
        kv_heads is not None
        and v.shape[2] is not None
        and kv_heads != v.shape[2]
    ):
        raise ValueError(
            "`key` and `value` must have the same number of KV heads, "
            f"got {kv_heads} vs {v.shape[2]}."
        )
    if n_heads is not None and kv_heads is not None:
        if kv_heads <= 0 or n_heads % kv_heads != 0:
            raise ValueError(
                "`query` heads must be a positive multiple of `key` heads, "
                f"got query heads={n_heads} and key heads={kv_heads}."
            )
        if n_heads != kv_heads:
            groups = n_heads // kv_heads
            k = numpy_ops.repeat(k, groups, axis=2)
            v = numpy_ops.repeat(v, groups, axis=2)

    out_dtype = numpy_ops._promote(q, k, v)
    if not is_float_dtype(out_dtype):
        out_dtype = dtypes.promote_to_float_dtype(out_dtype)
    logits_dtype = (
        "float32" if out_dtype in ("float16", "bfloat16") else out_dtype
    )

    q_f = core.cast(q, logits_dtype)
    k_f = core.cast(k, logits_dtype)
    if scale is None:
        if q.shape[3] is not None:
            scale_in = (
                1.0 / math.sqrt(q.shape[3])
                if tracing.is_symbolic(q_f)
                else np.array(1.0 / math.sqrt(q.shape[3]), dtype=logits_dtype)
            )
        else:
            h_dim = core.cast(core.shape(q_f)[3], logits_dtype)
            scale_in = numpy_ops.reciprocal(numpy_ops.sqrt(h_dim))
    elif tracing.is_symbolic(scale):
        scale_in = core.cast(scale, logits_dtype)
    else:
        scale_in = (
            float(scale)
            if tracing.any_symbolic(q_f, k_f)
            else np.asarray(scale, dtype=logits_dtype)
        )

    # Use `Transpose` + `MatMul` rather than `Einsum`: ONNX Runtime's CPU
    # `Einsum` kernel divides by batch count (SIGFPE on x86_64 when batch=0),
    # whereas `MatMul` hits MLAS AVX-512/AMX directly and handles empty batches.
    q_bnth = numpy_ops.transpose(q_f, (0, 2, 1, 3))
    k_bnhs = numpy_ops.transpose(k_f, (0, 2, 3, 1))
    logits = numpy_ops.multiply(numpy_ops.matmul(q_bnth, k_bnhs), scale_in)
    if bias is not None:
        b_f = (
            core.cast(bias, logits_dtype)
            if tracing.is_symbolic(bias)
            else np.asarray(bias, dtype=logits_dtype)
        )
        logits = numpy_ops.add(logits, b_f)

    combined_mask = None
    if is_causal:
        q_len = q_f.shape[1] if q_f.shape[1] is not None else core.shape(q_f)[1]
        k_len = k_f.shape[1] if k_f.shape[1] is not None else core.shape(k_f)[1]
        causal_2d = numpy_ops.tril(numpy_ops.ones((q_len, k_len), dtype="bool"))
        combined_mask = numpy_ops.expand_dims(
            numpy_ops.expand_dims(causal_2d, 0), 0
        )
    if mask is not None:
        m_bool = (
            core.cast(mask, "bool")
            if tracing.is_symbolic(mask)
            else np.asarray(mask, dtype=bool)
        )
        combined_mask = (
            m_bool
            if combined_mask is None
            else numpy_ops.logical_and(m_bool, combined_mask)
        )
    if combined_mask is not None:
        large_neg = float(-0.7 * float(np.finfo(np.dtype(logits_dtype)).max))
        neg_fill = (
            large_neg
            if tracing.any_symbolic(combined_mask, logits)
            else np.array(large_neg, dtype=logits_dtype)
        )
        logits = numpy_ops.where(combined_mask, logits, neg_fill)

    probs = core.cast(softmax(logits, axis=-1), out_dtype)
    v_bnsh = numpy_ops.transpose(core.cast(v, out_dtype), (0, 2, 1, 3))
    return numpy_ops.transpose(numpy_ops.matmul(probs, v_bnsh), (0, 2, 1, 3))


def categorical_crossentropy(target, output, from_logits=False, axis=-1):
    t = (
        target
        if tracing.is_symbolic(target)
        else core.convert_to_tensor(target)
    )
    o = _promote_float_input(output)
    if len(t.shape) != len(o.shape) or any(
        d1 is not None and d2 is not None and d1 != d2
        for d1, d2 in zip(t.shape, o.shape)
    ):
        raise ValueError(
            "Arguments `target` and `output` must have the same shape. "
            f"Received: target.shape={t.shape}, output.shape={o.shape}"
        )
    if len(o.shape) < 1:
        raise ValueError(
            "Arguments `target` and `output` must be at least rank 1. "
            f"Received: target.shape={t.shape}, output.shape={o.shape}"
        )
    out_dt = standardize_dtype(o.dtype)
    work_dt = "float32" if out_dt in ("float16", "bfloat16") else out_dt
    o_w = core.cast(o, work_dt)
    t_f = core.cast(t, work_dt)
    if from_logits:
        log_prob = log_softmax(o_w, axis=axis)
    else:
        eps = float(backend_epsilon())
        o_norm = numpy_ops.divide(
            o_w, numpy_ops.sum(o_w, axis=axis, keepdims=True)
        )
        log_prob = numpy_ops.log(numpy_ops.clip(o_norm, eps, 1.0 - eps))
    loss = numpy_ops.negative(
        numpy_ops.sum(numpy_ops.multiply(t_f, log_prob), axis=axis)
    )
    return core.cast(loss, out_dt)


def sparse_categorical_crossentropy(target, output, from_logits=False, axis=-1):
    t = (
        target
        if tracing.is_symbolic(target)
        else core.convert_to_tensor(target)
    )
    o = _promote_float_input(output)
    if len(o.shape) < 1:
        raise ValueError(
            "Argument `output` must be at least rank 1. "
            f"Received: output.shape={o.shape}"
        )
    ax = canonicalize_axis(int(axis), len(o.shape))
    if len(t.shape) == len(o.shape) and t.shape[-1] == 1:
        t = numpy_ops.squeeze(t, axis=-1)
    expected_shape = o.shape[:ax] + o.shape[ax + 1 :]
    if len(t.shape) != len(expected_shape) or any(
        d1 is not None and d2 is not None and d1 != d2
        for d1, d2 in zip(t.shape, expected_shape)
    ):
        raise ValueError(
            "Arguments `target` and `output` must have the same shape "
            "up until the class dimension: "
            f"target.shape={t.shape}, output.shape={o.shape}"
        )
    out_dt = standardize_dtype(o.dtype)
    if o.shape[ax] == 0:
        rt_dims = [
            t.shape[i] if t.shape[i] is not None else core.shape(t)[i]
            for i in range(len(t.shape))
        ]
        return numpy_ops.zeros(rt_dims, dtype=out_dt)
    work_dt = "float32" if out_dt in ("float16", "bfloat16") else out_dt
    o_w = core.cast(o, work_dt)
    if from_logits:
        log_prob = log_softmax(o_w, axis=ax)
    else:
        eps = float(backend_epsilon())
        o_norm = numpy_ops.divide(
            o_w, numpy_ops.sum(o_w, axis=ax, keepdims=True)
        )
        log_prob = numpy_ops.log(numpy_ops.clip(o_norm, eps, 1.0 - eps))
    t_i = core.cast(t, "int32")
    n_cls = (
        o.shape[ax]
        if o.shape[ax] is not None
        else core.cast(core.shape(o)[ax], "int32")
    )
    valid = numpy_ops.logical_and(
        numpy_ops.greater_equal(t_i, 0), numpy_ops.less(t_i, n_cls)
    )
    safe_t = numpy_ops.where(valid, t_i, 0)
    picked = numpy_ops.squeeze(
        numpy_ops.take_along_axis(
            log_prob, numpy_ops.expand_dims(safe_t, axis=ax), axis=ax
        ),
        axis=ax,
    )
    loss = numpy_ops.negative(picked)
    res = numpy_ops.where(valid, loss, numpy_ops.zeros_like(loss))
    return core.cast(res, out_dt)


def binary_crossentropy(target, output, from_logits=False):
    o = _promote_float_input(output)
    out_dt = standardize_dtype(o.dtype)
    t_raw = (
        target
        if tracing.is_symbolic(target)
        else core.convert_to_tensor(target)
    )
    if len(t_raw.shape) != len(o.shape) or any(
        d1 is not None and d2 is not None and d1 != d2
        for d1, d2 in zip(t_raw.shape, o.shape)
    ):
        raise ValueError(
            "Arguments `target` and `output` must have the same shape. "
            f"Received: target.shape={t_raw.shape}, output.shape={o.shape}"
        )
    work_dt = "float32" if out_dt in ("float16", "bfloat16") else out_dt
    o_w = core.cast(o, work_dt)
    t = core.cast(t_raw, work_dt)
    if from_logits:
        loss = numpy_ops.add(
            numpy_ops.subtract(relu(o_w), numpy_ops.multiply(o_w, t)),
            softplus(numpy_ops.negative(numpy_ops.abs(o_w))),
        )
        return core.cast(loss, out_dt)
    eps = float(backend_epsilon())
    o_clip = numpy_ops.clip(o_w, eps, 1.0 - eps)
    pos = numpy_ops.multiply(t, numpy_ops.log(o_clip))
    neg = numpy_ops.multiply(
        numpy_ops.subtract(1.0, t),
        numpy_ops.log(numpy_ops.subtract(1.0, o_clip)),
    )
    return core.cast(numpy_ops.negative(numpy_ops.add(pos, neg)), out_dt)


def sparsemax(x, axis=-1):
    x_t = _promote_float_input(x)
    out_dt = standardize_dtype(x_t.dtype)
    w_dt = "float32" if out_dt in ("float16", "bfloat16") else out_dt
    logits = core.cast(x_t, w_dt)
    ax = canonicalize_axis(int(axis), len(logits.shape))
    logits_sorted = numpy_ops.negative(
        numpy_ops.sort(numpy_ops.negative(logits), axis=ax)
    )
    logits_cumsum = numpy_ops.cumsum(logits_sorted, axis=ax)
    dim_len = core.shape(logits)[ax]
    r = core.cast(
        numpy_ops.arange(1, numpy_ops.add(dim_len, 1), 1, dtype="int32"), w_dt
    )
    r = numpy_ops.reshape(
        r, (1,) * ax + (-1,) + (1,) * (len(logits.shape) - ax - 1)
    )
    support = numpy_ops.greater(
        numpy_ops.subtract(
            logits_sorted,
            numpy_ops.divide(numpy_ops.subtract(logits_cumsum, 1.0), r),
        ),
        0.0,
    )
    k = core.cast(
        numpy_ops.sum(core.cast(support, "int32"), axis=ax, keepdims=True), w_dt
    )
    safe_vals = numpy_ops.where(support, logits_sorted, 0.0)
    tau = numpy_ops.divide(
        numpy_ops.subtract(
            numpy_ops.sum(safe_vals, axis=ax, keepdims=True), 1.0
        ),
        k,
    )
    return core.cast(
        numpy_ops.maximum(numpy_ops.subtract(logits, tau), 0.0), out_dt
    )


def multi_hot(
    inputs, num_classes=None, axis=-1, dtype=None, sparse=False, **kwargs
):
    if sparse:
        raise ValueError(
            "Sparse tensors are not supported by the ONNX Runtime backend."
        )
    if num_classes is None:
        num_classes = kwargs.get("depth")
    x_t = (
        inputs
        if tracing.is_symbolic(inputs)
        else core.convert_to_tensor(inputs)
    )
    out_dt = core.cap_to_32bit(dtype or floatx())
    red_axis = 1 if len(x_t.shape) > 1 else 0
    oh = one_hot(core.cast(x_t, "int32"), num_classes, axis=axis, dtype=out_dt)
    return numpy_ops.max(oh, axis=red_axis)


def psnr(x1, x2, max_val):
    a = x1 if tracing.is_symbolic(x1) else core.convert_to_tensor(x1)
    b = x2 if tracing.is_symbolic(x2) else core.convert_to_tensor(x2)
    if len(a.shape) != len(b.shape) or any(
        d1 is not None and d2 is not None and d1 != d2
        for d1, d2 in zip(a.shape, b.shape)
    ):
        raise ValueError(
            f"Input shapes {a.shape} and {b.shape} must match for PSNR."
        )
    out_dt = numpy_ops._promote(a, b, force_float=True)
    w_dt = "float32" if out_dt in ("float16", "bfloat16") else out_dt
    diff = numpy_ops.subtract(core.cast(a, w_dt), core.cast(b, w_dt))
    mse = numpy_ops.mean(numpy_ops.square(diff))
    mv = core.cast(
        max_val
        if tracing.is_symbolic(max_val)
        else core.convert_to_tensor(max_val),
        w_dt,
    )
    res = numpy_ops.subtract(
        numpy_ops.multiply(20.0, numpy_ops.log10(mv)),
        numpy_ops.multiply(10.0, numpy_ops.log10(mse)),
    )
    return core.cast(res, out_dt)


def depth_to_space(x, block_size, data_format="channels_last"):
    data_format = standardize_data_format(data_format)
    bs = int(block_size)
    t = x if tracing.is_symbolic(x) else core.convert_to_tensor(x)
    if len(t.shape) != 4:
        raise ValueError(
            f"`depth_to_space` requires a 4D tensor, got shape {t.shape}."
        )
    sh = core.shape(t)
    if data_format == "channels_last":
        n, h, w, c = sh
        new_c = (
            numpy_ops.floor_divide(c, bs * bs)
            if tracing.is_symbolic(c)
            else c // (bs * bs)
        )
        new_h = numpy_ops.multiply(h, bs) if tracing.is_symbolic(h) else h * bs
        new_w = numpy_ops.multiply(w, bs) if tracing.is_symbolic(w) else w * bs
        r = numpy_ops.reshape(t, (n, h, w, bs, bs, new_c))
        tr = numpy_ops.transpose(r, (0, 1, 3, 2, 4, 5))
        return numpy_ops.reshape(tr, (n, new_h, new_w, new_c))
    n, c, h, w = sh
    new_c = (
        numpy_ops.floor_divide(c, bs * bs)
        if tracing.is_symbolic(c)
        else c // (bs * bs)
    )
    new_h = numpy_ops.multiply(h, bs) if tracing.is_symbolic(h) else h * bs
    new_w = numpy_ops.multiply(w, bs) if tracing.is_symbolic(w) else w * bs
    r = numpy_ops.reshape(t, (n, new_c, bs, bs, h, w))
    tr = numpy_ops.transpose(r, (0, 1, 4, 2, 5, 3))
    return numpy_ops.reshape(tr, (n, new_c, new_h, new_w))


def space_to_depth(x, block_size, data_format="channels_last"):
    data_format = standardize_data_format(data_format)
    bs = int(block_size)
    t = x if tracing.is_symbolic(x) else core.convert_to_tensor(x)
    if len(t.shape) != 4:
        raise ValueError(
            f"`space_to_depth` requires a 4D tensor, got shape {t.shape}."
        )
    sh = core.shape(t)
    if data_format == "channels_last":
        n, h, w, c = sh
        new_h = (
            numpy_ops.floor_divide(h, bs) if tracing.is_symbolic(h) else h // bs
        )
        new_w = (
            numpy_ops.floor_divide(w, bs) if tracing.is_symbolic(w) else w // bs
        )
        new_c = (
            numpy_ops.multiply(c, bs * bs)
            if tracing.is_symbolic(c)
            else c * (bs * bs)
        )
        r = numpy_ops.reshape(t, (n, new_h, bs, new_w, bs, c))
        tr = numpy_ops.transpose(r, (0, 1, 3, 2, 4, 5))
        return numpy_ops.reshape(tr, (n, new_h, new_w, new_c))
    n, c, h, w = sh
    new_h = numpy_ops.floor_divide(h, bs) if tracing.is_symbolic(h) else h // bs
    new_w = numpy_ops.floor_divide(w, bs) if tracing.is_symbolic(w) else w // bs
    new_c = (
        numpy_ops.multiply(c, bs * bs)
        if tracing.is_symbolic(c)
        else c * (bs * bs)
    )
    r = numpy_ops.reshape(t, (n, c, new_h, bs, new_w, bs))
    tr = numpy_ops.transpose(r, (0, 1, 3, 5, 2, 4))
    return numpy_ops.reshape(tr, (n, new_c, new_h, new_w))


def unfold(input, kernel_size, dilation=1, padding=0, stride=1):
    """Sliding local blocks of an NCHW tensor, as `(N, C * kH * kW, L)`."""

    def _pair(val):
        return (
            (int(val), int(val))
            if isinstance(val, int)
            else (int(val[0]), int(val[1]))
        )

    kH, kW = _pair(kernel_size)
    dH, dW = _pair(dilation)
    pH, pW = _pair(padding)
    sH, sW = _pair(stride)
    t = input if tracing.is_symbolic(input) else core.convert_to_tensor(input)
    if len(t.shape) != 4:
        raise ValueError(
            f"Input must be a 4D tensor. Received: shape={t.shape}"
        )
    if t.shape[2] is None or t.shape[3] is None:
        raise NotImplementedError(
            "`unfold` with dynamic spatial dimensions is not implemented for "
            "the onnxruntime backend."
        )
    if pH > 0 or pW > 0:
        t = numpy_ops.pad(t, [(0, 0), (0, 0), (pH, pH), (pW, pW)])
    n_b = core.shape(t)[0]
    c_in = t.shape[1] if t.shape[1] is not None else core.shape(t)[1]
    oH = (t.shape[2] - (kH - 1) * dH - 1) // sH + 1
    oW = (t.shape[3] - (kW - 1) * dW - 1) // sW + 1
    blocks = [
        t[
            :,
            :,
            i * dH : i * dH + (oH - 1) * sH + 1 : sH,
            j * dW : j * dW + (oW - 1) * sW + 1 : sW,
        ]
        for i in range(kH)
        for j in range(kW)
    ]
    stacked = numpy_ops.stack(blocks, axis=2)
    ckk = (
        numpy_ops.multiply(c_in, kH * kW)
        if tracing.is_symbolic(c_in)
        else c_in * kH * kW
    )
    return numpy_ops.reshape(stacked, (n_b, ckk, oH * oW))


def fold(x, output_size, kernel_size, dilation=1, padding=0, stride=1):
    def _pair(val):
        return (
            (int(val), int(val))
            if isinstance(val, int)
            else (int(val[0]), int(val[1]))
        )

    oH, oW = _pair(output_size)
    kH, kW = _pair(kernel_size)
    dH, dW = _pair(dilation)
    pH, pW = _pair(padding)
    sH, sW = _pair(stride)
    t = x if tracing.is_symbolic(x) else core.convert_to_tensor(x)
    if len(t.shape) != 3:
        raise ValueError(
            f"Input must be a 3D tensor. Received: shape={t.shape}"
        )
    sh = core.shape(t)
    n_b, ckk = sh[0], sh[1]
    c_out = (
        numpy_ops.floor_divide(ckk, kH * kW)
        if tracing.is_symbolic(ckk)
        else ckk // (kH * kW)
    )
    nH = (oH + 2 * pH - dH * (kH - 1) - 1) // sH + 1
    nW = (oW + 2 * pW - dW * (kW - 1) - 1) // sW + 1
    oH_pad = oH + 2 * pH
    oW_pad = oW + 2 * pW
    patches = numpy_ops.reshape(t, (n_b, c_out, kH, kW, nH, nW))

    def _dilate_2d(plane):
        cur = plane
        if sH > 1 and nH > 1:
            z_h = numpy_ops.zeros((n_b, c_out, nH, sH - 1, nW), dtype=cur.dtype)
            cur = numpy_ops.concatenate(
                [numpy_ops.expand_dims(cur, 3), z_h], axis=3
            )
            cur = numpy_ops.reshape(cur, (n_b, c_out, nH * sH, nW))[
                :, :, : (nH - 1) * sH + 1, :
            ]
        if sW > 1 and nW > 1:
            h_cur = cur.shape[2]
            z_w = numpy_ops.zeros(
                (n_b, c_out, h_cur, nW, sW - 1), dtype=cur.dtype
            )
            cur = numpy_ops.concatenate(
                [numpy_ops.expand_dims(cur, 4), z_w], axis=4
            )
            cur = numpy_ops.reshape(cur, (n_b, c_out, h_cur, nW * sW))[
                :, :, :, : (nW - 1) * sW + 1
            ]
        return cur

    acc = None
    span_h = (nH - 1) * sH + 1
    span_w = (nW - 1) * sW + 1
    for i in range(kH):
        for j in range(kW):
            sub = _dilate_2d(patches[:, :, i, j, :, :])
            top = i * dH
            left = j * dW
            bot = oH_pad - (top + span_h)
            right = oW_pad - (left + span_w)
            padded = numpy_ops.pad(
                sub, [(0, 0), (0, 0), (top, bot), (left, right)]
            )
            acc = padded if acc is None else numpy_ops.add(acc, padded)
    if pH > 0 or pW > 0:
        acc = acc[:, :, pH : oH_pad - pH, pW : oW_pad - pW]
    return acc


def _adaptive_gather_indices(in_len, out_len, big_w):
    starts = np.floor((np.arange(out_len) * in_len) / out_len).astype(np.int32)
    ends = np.ceil((np.arange(1, out_len + 1) * in_len) / out_len).astype(
        np.int32
    )
    is_big = (ends - starts) == big_w
    small_w = big_w - 1
    small_pool_len = in_len - small_w + 1
    return np.where(is_big, starts + small_pool_len, starts).astype(np.int32)


def _adaptive_pool_1d_step(x_3d, out_len, mode):
    in_len = x_3d.shape[1]
    if out_len == 1:
        return (
            numpy_ops.mean(x_3d, axis=1, keepdims=True)
            if mode == "average"
            else numpy_ops.max(x_3d, axis=1, keepdims=True)
        )
    if in_len is not None and in_len == out_len:
        return x_3d
    if in_len is None:
        raise NotImplementedError(
            "Adaptive pooling with dynamic input spatial dimension and "
            "`output_size > 1` is not implemented for the onnxruntime backend."
        )
    small_w, big_w = compute_adaptive_pooling_window_sizes(in_len, out_len)
    gather_idx = _adaptive_gather_indices(in_len, out_len, big_w)
    pool_fn = average_pool if mode == "average" else max_pool
    p_small = pool_fn(
        x_3d,
        pool_size=small_w,
        strides=1,
        padding="valid",
        data_format="channels_last",
    )
    p_big = pool_fn(
        x_3d,
        pool_size=big_w,
        strides=1,
        padding="valid",
        data_format="channels_last",
    )
    combined = numpy_ops.concatenate([p_small, p_big], axis=1)
    return numpy_ops.take(combined, gather_idx, axis=1)


def _adaptive_pool_nd(inputs, output_size, mode, data_format):
    data_format = standardize_data_format(data_format)
    t = (
        inputs
        if tracing.is_symbolic(inputs)
        else core.convert_to_tensor(inputs)
    )
    if mode == "average":
        t = _promote_float_input(t)
    spatial_rank = len(t.shape) - 2
    if spatial_rank not in (1, 2, 3):
        raise ValueError(
            "Adaptive pooling supports 1D/2D/3D inputs, got rank "
            f"{len(t.shape)}."
        )
    out_sizes = standardize_tuple(output_size, spatial_rank, "output_size")
    if data_format == "channels_first":
        perm_in = [0, *range(2, spatial_rank + 2), 1]
        t = numpy_ops.transpose(t, perm_in)

    sh = list(core.shape(t))
    n_b, c_ch = sh[0], sh[-1]
    cur = t
    cur_spatial = sh[1:-1]

    for ax_idx, out_k in enumerate(out_sizes):
        in_k = cur.shape[1 + ax_idx]
        # Move target spatial axis `1 + ax_idx` just before channels
        # (`spatial_rank`)
        other_sp = [1 + i for i in range(spatial_rank) if i != ax_idx]
        perm = [0, *other_sp, 1 + ax_idx, spatial_rank + 1]
        if perm != list(range(spatial_rank + 2)):
            cur = numpy_ops.transpose(cur, perm)
        other_dims = [
            cur_spatial[i] for i in range(spatial_rank) if i != ax_idx
        ]
        cur_3d = numpy_ops.reshape(
            cur, (-1, in_k if in_k is not None else cur_spatial[ax_idx], c_ch)
        )
        pooled_3d = _adaptive_pool_1d_step(cur_3d, out_k, mode)
        cur = numpy_ops.reshape(pooled_3d, (n_b, *other_dims, out_k, c_ch))
        if perm != list(range(spatial_rank + 2)):
            inv_perm = [perm.index(i) for i in range(spatial_rank + 2)]
            cur = numpy_ops.transpose(cur, inv_perm)
        cur_spatial[ax_idx] = out_k

    if data_format == "channels_first":
        perm_out = [0, spatial_rank + 1, *range(1, spatial_rank + 1)]
        cur = numpy_ops.transpose(cur, perm_out)
    return cur


def adaptive_average_pool(inputs, output_size, data_format=None):
    return _adaptive_pool_nd(inputs, output_size, "average", data_format)


def adaptive_max_pool(inputs, output_size, data_format=None):
    return _adaptive_pool_nd(inputs, output_size, "max", data_format)


def ctc_loss(target, output, target_length, output_length, mask_index=0):
    t_lbl = core.cast(
        target
        if tracing.is_symbolic(target)
        else core.convert_to_tensor(target),
        "int32",
    )
    out_raw = (
        output
        if tracing.is_symbolic(output)
        else core.convert_to_tensor(output)
    )
    t_len = core.cast(
        target_length
        if tracing.is_symbolic(target_length)
        else core.convert_to_tensor(target_length),
        "int32",
    )
    o_len = core.cast(
        output_length
        if tracing.is_symbolic(output_length)
        else core.convert_to_tensor(output_length),
        "int32",
    )
    res_dt = standardize_dtype(dtypes.result_type(out_raw.dtype, "float32"))
    out_f = core.cast(out_raw, res_dt)
    sh_o = core.shape(out_f)
    sh_t = core.shape(t_lbl)
    b_sz, max_in_len, num_cls = sh_o[0], sh_o[1], out_f.shape[2]
    max_lbl_len = sh_t[1]
    log_eps = -1e5

    def _paddings(lengths, max_l):
        idx = numpy_ops.reshape(
            numpy_ops.arange(0, max_l, 1, dtype="int32"), (1, -1)
        )
        return core.cast(
            numpy_ops.greater_equal(idx, numpy_ops.expand_dims(lengths, -1)),
            res_dt,
        )

    tgt_pad = _paddings(t_len, max_lbl_len)
    out_pad = _paddings(o_len, max_in_len)
    logprobs = log_softmax(out_f, axis=-1)
    lbl_lens = numpy_ops.subtract(
        core.cast(max_lbl_len, "int32"),
        core.cast(numpy_ops.sum(tgt_pad, axis=1), "int32"),
    )
    rep_eq = core.cast(numpy_ops.equal(t_lbl[:, :-1], t_lbl[:, 1:]), res_dt)
    repeat = numpy_ops.pad(rep_eq, [(0, 0), (0, 1)])
    lp_phi = numpy_ops.transpose(
        logprobs[:, :, int(mask_index) : int(mask_index) + 1], (1, 0, 2)
    )
    oh_tgt = one_hot(t_lbl, num_classes=num_cls, dtype=res_dt)
    lp_emit = numpy_ops.transpose(
        numpy_ops.einsum("btk,bnk->btn", logprobs, oh_tgt), (1, 0, 2)
    )
    max_lbl_p1 = (
        numpy_ops.add(max_lbl_len, 1)
        if tracing.is_symbolic(max_lbl_len)
        else max_lbl_len + 1
    )
    phi_0 = numpy_ops.concatenate(
        [
            numpy_ops.zeros((b_sz, 1), dtype=res_dt),
            numpy_ops.full((b_sz, max_lbl_len), log_eps, dtype=res_dt),
        ],
        axis=1,
    )
    emit_0 = numpy_ops.full((b_sz, max_lbl_len), log_eps, dtype=res_dt)
    out_pad_t = numpy_ops.transpose(out_pad, (1, 0))

    def _upd_phi(phi, score):
        return numpy_ops.concatenate(
            [phi[:, :1], numpy_ops.logaddexp(phi[:, 1:], score)], axis=-1
        )

    def _step(i, state):
        prev_phi, prev_emit = state
        prev_phi_orig = prev_phi
        prev_phi = _upd_phi(
            prev_phi,
            numpy_ops.add(prev_emit, numpy_ops.multiply(log_eps, repeat)),
        )
        lp_e_i = lp_emit[i]
        lp_p_i = lp_phi[i]
        pad_i = numpy_ops.reshape(out_pad_t[i], (b_sz, 1))
        next_emit = numpy_ops.logaddexp(
            numpy_ops.add(prev_phi[:, :-1], lp_e_i),
            numpy_ops.add(prev_emit, lp_e_i),
        )
        next_phi = numpy_ops.add(prev_phi, lp_p_i)
        next_phi = _upd_phi(
            next_phi,
            numpy_ops.add(
                numpy_ops.add(prev_emit, lp_p_i),
                numpy_ops.multiply(log_eps, numpy_ops.subtract(1.0, repeat)),
            ),
        )
        one_m_pad = numpy_ops.subtract(1.0, pad_i)
        next_emit = numpy_ops.add(
            numpy_ops.multiply(pad_i, prev_emit),
            numpy_ops.multiply(one_m_pad, next_emit),
        )
        next_phi = numpy_ops.add(
            numpy_ops.multiply(pad_i, prev_phi_orig),
            numpy_ops.multiply(one_m_pad, next_phi),
        )
        return next_phi, next_emit

    last_phi, last_emit = core.fori_loop(0, max_in_len, _step, (phi_0, emit_0))
    final_phi = _upd_phi(last_phi, last_emit)
    if tracing.is_symbolic(max_lbl_p1):
        cols = numpy_ops.reshape(
            numpy_ops.arange(0, max_lbl_p1, 1, dtype="int32"), (1, -1)
        )
        oh_len = core.cast(
            numpy_ops.equal(cols, numpy_ops.expand_dims(lbl_lens, 1)), res_dt
        )
    else:
        oh_len = one_hot(lbl_lens, num_classes=max_lbl_p1, dtype=res_dt)
    return numpy_ops.negative(
        numpy_ops.sum(numpy_ops.multiply(final_phi, oh_len), axis=-1)
    )


def _ctc_beam_search_eager(
    inputs, sequence_lengths, beam_width=100, top_paths=1, mask_index=0
):
    seq_lens = core.convert_to_tensor(sequence_lengths, dtype="int32")
    batch_size, max_seq_len, num_classes = inputs.shape
    log_p = np.asarray(log_softmax(inputs, axis=-1))
    seqlen_mask = np.arange(max_seq_len)[None, :] >= seq_lens[:, None]
    if mask_index is None:
        mask_index = num_classes - 1
    log_p = np.flip(log_p, axis=2)
    mask_idx = num_classes - int(mask_index) - 1
    pad_val = -1

    init_paths = np.full(
        (batch_size, 2 * beam_width, max_seq_len), pad_val, dtype=np.int32
    )
    num_init = builtins.min(num_classes, beam_width)
    max_cls = np.argsort(log_p[:, 0], axis=1)[:, -num_init:]
    init_paths[:, :num_init, 0] = np.where(
        max_cls == mask_idx, pad_val, max_cls
    )
    init_scores = np.full(
        (batch_size, 2 * beam_width), -np.inf, dtype=log_p.dtype
    )
    init_scores[:, :num_init] = np.take_along_axis(log_p[:, 0], max_cls, axis=1)
    init_masked = init_paths[:, :, 0] == pad_val

    def _merge_scores(u_inv, sc):
        sc_max = np.max(sc)
        if not np.isfinite(sc_max):
            return np.full_like(sc, -np.inf)
        sc_exp = np.exp(sc - sc_max)
        merged = np.zeros_like(sc)
        np.add.at(merged, u_inv, sc_exp)
        with np.errstate(divide="ignore"):
            return np.log(merged) + sc_max

    def _decode_one(paths, scores, masked, x_seq, sm_seq):
        for x_t, is_pad in zip(x_seq[1:], sm_seq[1:]):
            if is_pad:
                continue
            paths = np.repeat(paths, num_classes, axis=0)
            scores = np.repeat(scores, num_classes)
            prev_masked = np.repeat(masked, num_classes)
            tail_idx = np.argmax(paths == pad_val, axis=1)
            p_rng = np.arange(2 * beam_width * num_classes)
            tails = np.where(tail_idx == 0, pad_val, paths[p_rng, tail_idx - 1])
            cls = np.arange(num_classes)
            cls[mask_idx] = pad_val
            cls = np.tile(cls, 2 * beam_width)
            masked = cls == pad_val
            cls = np.where((~prev_masked) & (tails == cls), pad_val, cls)
            paths[p_rng, tail_idx] = cls
            scores = scores + np.tile(x_t, 2 * beam_width)

            paths, u_inv = np.unique(paths, return_inverse=True, axis=0)
            pad_sz = (2 * num_classes * beam_width) - len(paths)
            if pad_sz > 0:
                paths = np.pad(
                    paths, [[0, pad_sz], [0, 0]], constant_values=pad_val
                )
            paths = paths[: 2 * num_classes * beam_width]
            u_inv = np.reshape(u_inv, (-1,))
            e_sc = _merge_scores(u_inv, np.where(masked, -np.inf, scores))
            m_sc = _merge_scores(u_inv, np.where(masked, scores, -np.inf))
            tot = np.logaddexp(e_sc, m_sc)
            top_i = np.argsort(tot, kind="stable")[-beam_width:]
            paths = np.tile(paths[top_i], (2, 1))
            scores = np.concatenate([e_sc[top_i], m_sc[top_i]])
            masked = np.concatenate(
                [np.zeros(beam_width, bool), np.ones(beam_width, bool)]
            )

        paths, u_inv = np.unique(paths, return_inverse=True, axis=0)
        pad_sz = (2 * num_classes * beam_width) - len(paths)
        if pad_sz > 0:
            paths = np.pad(
                paths, [[0, pad_sz], [0, 0]], constant_values=pad_val
            )
        paths = paths[: 2 * num_classes * beam_width]
        u_inv = np.reshape(u_inv, (-1,))
        scores = _merge_scores(u_inv, scores)
        top_i = np.argsort(scores)[-top_paths:][::-1]
        return paths[top_i], scores[top_i]

    decoded = [
        _decode_one(p, s, m, i_s, sm_s)
        for p, s, m, i_s, sm_s in zip(
            init_paths, init_scores, init_masked, log_p, seqlen_mask
        )
    ]
    paths_out = np.stack([r[0] for r in decoded])
    scores_out = np.stack([r[1] for r in decoded])
    paths_out = np.where(
        paths_out == pad_val, pad_val, num_classes - paths_out - 1
    )
    return np.transpose(paths_out, (1, 0, 2)), scores_out


def ctc_decode(
    inputs,
    sequence_lengths,
    strategy="greedy",
    beam_width=100,
    top_paths=1,
    merge_repeated=True,
    mask_index=0,
):
    inp_raw = (
        inputs
        if tracing.is_symbolic(inputs)
        else core.convert_to_tensor(inputs)
    )
    res_dt = standardize_dtype(dtypes.result_type(inp_raw.dtype, "float32"))
    inp = core.cast(inp_raw, res_dt)
    seq_lens = core.cast(
        sequence_lengths
        if tracing.is_symbolic(sequence_lengths)
        else core.convert_to_tensor(sequence_lengths),
        "int32",
    )
    if strategy == "greedy":
        sh = core.shape(inp)
        b_sz, max_len, num_cls = sh[0], sh[1], sh[2]
        m_idx = (
            numpy_ops.subtract(core.cast(num_cls, "int32"), 1)
            if mask_index is None
            else int(mask_index)
        )
        indices = core.cast(numpy_ops.argmax(inp, axis=-1), "int32")
        scores = numpy_ops.max(inp, axis=-1)
        t_pos = numpy_ops.reshape(
            numpy_ops.arange(0, max_len, 1, dtype="int32"), (1, -1)
        )
        seq_mask = numpy_ops.greater_equal(
            t_pos, numpy_ops.expand_dims(seq_lens, -1)
        )
        indices = numpy_ops.where(seq_mask, m_idx, indices)
        scores = numpy_ops.where(seq_mask, 0.0, scores)
        if merge_repeated:
            rep_mask = numpy_ops.equal(indices[:, 1:], indices[:, :-1])
            rep_mask = numpy_ops.pad(rep_mask, [(0, 0), (1, 0)])
            indices = numpy_ops.where(rep_mask, m_idx, indices)
        inv_mask = numpy_ops.equal(indices, m_idx)
        indices = numpy_ops.where(inv_mask, -1, indices)
        max_len_i32 = core.cast(max_len, "int32")
        order = numpy_ops.broadcast_to(t_pos, (b_sz, max_len))
        order = numpy_ops.where(inv_mask, max_len_i32, order)
        sort_idx = numpy_ops.argsort(order, axis=-1)
        indices = numpy_ops.take_along_axis(indices, sort_idx, axis=-1)
        neg_sum = numpy_ops.expand_dims(
            numpy_ops.negative(numpy_ops.sum(scores, axis=1)), -1
        )
        return numpy_ops.expand_dims(indices, 0), core.cast(neg_sum, res_dt)
    if strategy == "beam_search":
        if tracing.any_symbolic(inp, seq_lens):
            raise NotImplementedError(
                "Symbolic `ctc_decode` with `strategy='beam_search'` is not "
                "implemented yet in the onnxruntime backend."
            )
        return _ctc_beam_search_eager(
            inp,
            seq_lens,
            beam_width=int(beam_width),
            top_paths=int(top_paths),
            mask_index=mask_index,
        )
    raise ValueError(
        f"Invalid strategy {strategy}. Supported values are 'greedy' and "
        "'beam_search'."
    )
