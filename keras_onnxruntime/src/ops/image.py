import itertools

import ml_dtypes
import numpy as np

from keras.src.backend.common import dtypes
from keras.src.backend.common import is_float_dtype
from keras.src.backend.common import is_int_dtype
from keras.src.backend.common import standardize_data_format
from keras.src.backend.common import standardize_dtype
from keras.src.random.seed_generator import draw_seed
from keras_onnxruntime.src import random as random_ops
from keras_onnxruntime.src.compiler import build_session
from keras_onnxruntime.src.compiler import placeholder
from keras_onnxruntime.src.compiler import run_session
from keras_onnxruntime.src.compiler import tracing
from keras_onnxruntime.src.ops import core
from keras_onnxruntime.src.ops import nn as nn_ops
from keras_onnxruntime.src.ops import numpy as numpy_ops

RESIZE_INTERPOLATIONS = (
    "bilinear",
    "nearest",
    "lanczos3",
    "lanczos5",
    "bicubic",
)
AFFINE_TRANSFORM_INTERPOLATIONS = {"nearest": 0, "bilinear": 1}
FILL_MODES = {"constant", "nearest", "wrap", "mirror", "reflect"}
AFFINE_TRANSFORM_FILL_MODES = FILL_MODES
SCALE_AND_TRANSLATE_METHODS = {
    "linear",
    "bilinear",
    "trilinear",
    "triangle",
    "cubic",
    "bicubic",
    "tricubic",
    "lanczos3",
    "lanczos5",
}


def _validate_images_rank_3_or_4(img_shape):
    if len(img_shape) not in (3, 4):
        raise ValueError(
            "Invalid images rank: expected rank 3 (single image) "
            "or rank 4 (batch of images). Received input with shape: "
            f"images.shape={img_shape}"
        )


def rgb_to_grayscale(images, data_format=None):
    data_format = standardize_data_format(data_format)
    channels_axis = -1 if data_format == "channels_last" else -3
    is_sym = tracing.is_symbolic(images)
    img = images if is_sym else core.convert_to_tensor(images)
    _validate_images_rank_3_or_4(img.shape)
    c = img.shape[channels_axis]
    if c is not None and c not in (1, 3):
        raise ValueError(
            "Invalid channel size: expected 3 (RGB) or 1 (Grayscale). "
            f"Received input with shape: images.shape={img.shape}"
        )
    if c == 1:
        return img if is_sym else img.copy()

    orig_dt = standardize_dtype(img.dtype)
    comp_dt = standardize_dtype(dtypes.result_type(orig_dt, "float32"))
    weights = np.array([0.2989, 0.5870, 0.1140], dtype=comp_dt)
    if is_sym:
        x = core.cast(img, comp_dt)
        if data_format == "channels_first":
            weights = weights.reshape((3, 1, 1))
        gray = numpy_ops.sum(
            numpy_ops.multiply(x, weights), axis=channels_axis, keepdims=True
        )
        if is_int_dtype(orig_dt):
            gray = numpy_ops.round(gray)
        return core.cast(gray, orig_dt)

    x = img.astype(comp_dt)
    gray = np.tensordot(x, weights, axes=([channels_axis], [-1]))
    gray = np.expand_dims(gray, axis=channels_axis)
    if is_int_dtype(orig_dt):
        gray = np.round(gray)
    return gray.astype(tracing.to_numpy_dtype(orig_dt))


def rgb_to_hsv(images, data_format=None):
    data_format = standardize_data_format(data_format)
    channels_axis = -1 if data_format == "channels_last" else -3
    is_sym = tracing.is_symbolic(images)
    img = images if is_sym else core.convert_to_tensor(images)
    orig_dt = standardize_dtype(img.dtype)
    _validate_images_rank_3_or_4(img.shape)
    if not is_float_dtype(orig_dt):
        raise ValueError(
            "Invalid images dtype: expected float dtype. "
            f"Received: images.dtype={orig_dt}"
        )
    c = img.shape[channels_axis]
    if c is not None and c != 3:
        raise ValueError(
            "Invalid channel size for `rgb_to_hsv`: expected 3, "
            f"got images.shape={img.shape}"
        )
    eps = float(ml_dtypes.finfo(tracing.to_numpy_dtype(orig_dt)).eps)
    comp_dt = "float32" if orig_dt in ("float16", "bfloat16") else orig_dt

    if is_sym:
        x = core.cast(img, comp_dt)
        zero_c = tracing.constant(0.0, comp_dt)
        one_c = tracing.constant(1.0, comp_dt)
        x = numpy_ops.where(
            numpy_ops.less(numpy_ops.abs(x), tracing.constant(eps, comp_dt)),
            zero_c,
            x,
        )
        r, g, b = [
            numpy_ops.squeeze(p, axis=channels_axis)
            for p in numpy_ops.split(x, 3, axis=channels_axis)
        ]
        val = numpy_ops.maximum(numpy_ops.maximum(r, g), b)
        minimum = numpy_ops.minimum(numpy_ops.minimum(r, g), b)
        rng = numpy_ops.subtract(val, minimum)
        val_pos = numpy_ops.greater(val, zero_c)
        rng_pos = numpy_ops.greater(rng, zero_c)
        safe_val = numpy_ops.where(val_pos, val, one_c)
        safe_rng = numpy_ops.where(rng_pos, rng, one_c)
        sat = numpy_ops.where(val_pos, numpy_ops.divide(rng, safe_val), zero_c)
        norm = numpy_ops.divide(
            one_c, numpy_ops.multiply(tracing.constant(6.0, comp_dt), safe_rng)
        )
        hue = numpy_ops.where(
            numpy_ops.equal(val, g),
            numpy_ops.add(
                numpy_ops.multiply(norm, numpy_ops.subtract(b, r)),
                tracing.constant(2.0 / 6.0, comp_dt),
            ),
            numpy_ops.add(
                numpy_ops.multiply(norm, numpy_ops.subtract(r, g)),
                tracing.constant(4.0 / 6.0, comp_dt),
            ),
        )
        hue = numpy_ops.where(
            numpy_ops.equal(val, r),
            numpy_ops.multiply(norm, numpy_ops.subtract(g, b)),
            hue,
        )
        hue = numpy_ops.where(rng_pos, hue, zero_c)
        hue = numpy_ops.add(
            hue, core.cast(numpy_ops.less(hue, zero_c), comp_dt)
        )
        out = numpy_ops.stack([hue, sat, val], axis=channels_axis)
        return out if comp_dt == orig_dt else core.cast(out, orig_dt)

    np_comp = np.float64 if orig_dt == "float64" else np.float32
    x = img.astype(np_comp, copy=False)
    x = np.where(np.abs(x) < eps, np_comp(0.0), x)
    r, g, b = [
        np.squeeze(p, axis=channels_axis)
        for p in np.split(x, 3, axis=channels_axis)
    ]
    val = np.maximum(np.maximum(r, g), b)
    minimum = np.minimum(np.minimum(r, g), b)
    rng = val - minimum
    safe_val = np.where(val > 0, val, np_comp(1.0))
    safe_rng = np.where(rng > 0, rng, np_comp(1.0))
    sat = np.where(val > 0, rng / safe_val, np_comp(0.0))
    norm = np_comp(1.0) / (np_comp(6.0) * safe_rng)
    hue = np.where(
        val == g,
        norm * (b - r) + np_comp(2.0 / 6.0),
        norm * (r - g) + np_comp(4.0 / 6.0),
    )
    hue = np.where(val == r, norm * (g - b), hue)
    hue = np.where(rng > 0, hue, np_comp(0.0)) + (hue < 0.0).astype(np_comp)
    out = np.stack([hue, sat, val], axis=channels_axis)
    return out.astype(tracing.to_numpy_dtype(orig_dt))


def hsv_to_rgb(images, data_format=None):
    data_format = standardize_data_format(data_format)
    channels_axis = -1 if data_format == "channels_last" else -3
    is_sym = tracing.is_symbolic(images)
    img = images if is_sym else core.convert_to_tensor(images)
    orig_dt = standardize_dtype(img.dtype)
    _validate_images_rank_3_or_4(img.shape)
    if not is_float_dtype(orig_dt):
        raise ValueError(
            "Invalid images dtype: expected float dtype. "
            f"Received: images.dtype={orig_dt}"
        )
    c = img.shape[channels_axis]
    if c is not None and c != 3:
        raise ValueError(
            "Invalid channel size for `hsv_to_rgb`: expected 3, "
            f"got images.shape={img.shape}"
        )
    comp_dt = "float32" if orig_dt in ("float16", "bfloat16") else orig_dt

    if is_sym:
        x = core.cast(img, comp_dt)
        h, s, v = [
            numpy_ops.squeeze(p, axis=channels_axis)
            for p in numpy_ops.split(x, 3, axis=channels_axis)
        ]
        dh = numpy_ops.multiply(
            numpy_ops.mod(h, tracing.constant(1.0, comp_dt)),
            tracing.constant(6.0, comp_dt),
        )
        dr = numpy_ops.clip(
            numpy_ops.subtract(
                numpy_ops.abs(
                    numpy_ops.subtract(dh, tracing.constant(3.0, comp_dt))
                ),
                tracing.constant(1.0, comp_dt),
            ),
            0.0,
            1.0,
        )
        dg = numpy_ops.clip(
            numpy_ops.subtract(
                tracing.constant(2.0, comp_dt),
                numpy_ops.abs(
                    numpy_ops.subtract(dh, tracing.constant(2.0, comp_dt))
                ),
            ),
            0.0,
            1.0,
        )
        db = numpy_ops.clip(
            numpy_ops.subtract(
                tracing.constant(2.0, comp_dt),
                numpy_ops.abs(
                    numpy_ops.subtract(dh, tracing.constant(4.0, comp_dt))
                ),
            ),
            0.0,
            1.0,
        )
        oms = numpy_ops.subtract(tracing.constant(1.0, comp_dt), s)
        r = numpy_ops.multiply(v, numpy_ops.add(oms, numpy_ops.multiply(s, dr)))
        g = numpy_ops.multiply(v, numpy_ops.add(oms, numpy_ops.multiply(s, dg)))
        b = numpy_ops.multiply(v, numpy_ops.add(oms, numpy_ops.multiply(s, db)))
        out = numpy_ops.stack([r, g, b], axis=channels_axis)
        return out if comp_dt == orig_dt else core.cast(out, orig_dt)

    np_comp = np.float64 if orig_dt == "float64" else np.float32
    x = img.astype(np_comp, copy=False)
    h, s, v = [
        np.squeeze(p, axis=channels_axis)
        for p in np.split(x, 3, axis=channels_axis)
    ]
    dh = np.mod(h, np_comp(1.0)) * np_comp(6.0)
    dr = np.clip(np.abs(dh - np_comp(3.0)) - np_comp(1.0), 0.0, 1.0)
    dg = np.clip(np_comp(2.0) - np.abs(dh - np_comp(2.0)), 0.0, 1.0)
    db = np.clip(np_comp(2.0) - np.abs(dh - np_comp(4.0)), 0.0, 1.0)
    oms = np_comp(1.0) - s
    out = np.stack(
        [v * (oms + s * dr), v * (oms + s * dg), v * (oms + s * db)],
        axis=channels_axis,
    )
    return out.astype(tracing.to_numpy_dtype(orig_dt))


def _fill_triangle_kernel(x):
    return np.maximum(0.0, 1.0 - np.abs(x))


def _fill_keys_cubic_kernel(x):
    out = ((1.5 * x - 2.5) * x) * x + 1.0
    out = np.where(x >= 1.0, ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0, out)
    return np.where(x >= 2.0, 0.0, out)


def _fill_lanczos_kernel(radius, x):
    y = radius * np.sin(np.pi * x) * np.sin(np.pi * x / radius)
    out = np.where(
        x > 1e-3,
        np.divide(y, np.where(x != 0, (np.pi**2) * (x**2), 1.0)),
        1.0,
    )
    return np.where(x > radius, 0.0, out)


_KERNELS = {
    "linear": _fill_triangle_kernel,
    "bilinear": _fill_triangle_kernel,
    "cubic": _fill_keys_cubic_kernel,
    "bicubic": _fill_keys_cubic_kernel,
    "lanczos3": lambda x: _fill_lanczos_kernel(3.0, x),
    "lanczos5": lambda x: _fill_lanczos_kernel(5.0, x),
}


def _compute_weight_mat_np(
    input_size,
    output_size,
    scale,
    translation,
    kernel_name,
    antialias,
    dtype=None,
):
    if dtype is not None:
        dt = np.float64 if dtype in ("float64", np.float64) else np.float32
    else:
        dt = np.result_type(scale, translation, np.float32)
        if dt not in (np.float32, np.float64):
            dt = np.float32
    inv_scale = np.asarray(1.0, dtype=dt) / np.asarray(scale, dtype=dt)
    kernel_scale = (
        np.maximum(inv_scale, 1.0) if antialias else np.asarray(1.0, dtype=dt)
    )
    sample_f = (
        (np.arange(output_size, dtype=dt) + 0.5) * inv_scale
        - np.asarray(translation, dtype=dt) * inv_scale
        - 0.5
    )
    x = (
        np.abs(
            sample_f[np.newaxis, :]
            - np.arange(input_size, dtype=dt)[:, np.newaxis]
        )
        / kernel_scale
    )
    weights = _KERNELS[kernel_name](x)
    total_sum = np.sum(weights, axis=0, keepdims=True)
    eps = 1000.0 * float(np.finfo(np.float32).eps)
    weights = np.where(
        np.abs(total_sum) > eps,
        np.divide(weights, np.where(total_sum != 0, total_sum, 1.0)),
        0.0,
    )
    in_minus = input_size - 0.5
    return np.where(
        np.logical_and(sample_f >= -0.5, sample_f <= in_minus)[np.newaxis, :],
        weights,
        0.0,
    )


def _axis_iota_i64(dim_static, dim_rt):
    if dim_static is not None:
        return tracing.constant(np.arange(dim_static, dtype="int64"), "int64")
    return tracing.emit(
        "Range",
        [
            tracing.constant(0, "int64"),
            tracing.as_input(dim_rt, "int64"),
            tracing.constant(1, "int64"),
        ],
        tracing.ONNXKerasTensor((None,), "int64"),
    )


def _compute_weight_mat_symbolic(
    in_size_sym, out_size, scale_sym, trans_sym, kernel_name, antialias, comp_dt
):
    one = tracing.constant(1.0, comp_dt)
    half = tracing.constant(0.5, comp_dt)
    zero = tracing.constant(0.0, comp_dt)
    scale_f = core.cast(scale_sym, comp_dt)
    trans_f = core.cast(trans_sym, comp_dt)
    inv_scale = numpy_ops.divide(one, scale_f)
    kernel_scale = numpy_ops.maximum(inv_scale, one) if antialias else one

    out_pos = tracing.constant(
        np.arange(
            out_size, dtype=np.float64 if comp_dt == "float64" else np.float32
        ),
        comp_dt,
    )
    sample_f = numpy_ops.subtract(
        numpy_ops.subtract(
            numpy_ops.multiply(numpy_ops.add(out_pos, half), inv_scale),
            numpy_ops.multiply(trans_f, inv_scale),
        ),
        half,
    )
    in_pos_i64 = _axis_iota_i64(
        in_size_sym if isinstance(in_size_sym, int) else None, in_size_sym
    )
    in_pos = core.cast(in_pos_i64, comp_dt)
    dist = numpy_ops.divide(
        numpy_ops.abs(
            numpy_ops.subtract(
                numpy_ops.reshape(sample_f, (1, out_size)),
                numpy_ops.reshape(in_pos, (-1, 1)),
            )
        ),
        kernel_scale,
    )
    if kernel_name in ("linear", "bilinear"):
        weights = numpy_ops.maximum(zero, numpy_ops.subtract(one, dist))
    elif kernel_name in ("cubic", "bicubic"):
        p1 = numpy_ops.add(
            numpy_ops.multiply(
                numpy_ops.multiply(
                    numpy_ops.subtract(
                        numpy_ops.multiply(
                            tracing.constant(1.5, comp_dt), dist
                        ),
                        tracing.constant(2.5, comp_dt),
                    ),
                    dist,
                ),
                dist,
            ),
            one,
        )
        p2 = numpy_ops.add(
            numpy_ops.multiply(
                numpy_ops.subtract(
                    numpy_ops.multiply(
                        numpy_ops.add(
                            numpy_ops.multiply(
                                tracing.constant(-0.5, comp_dt), dist
                            ),
                            tracing.constant(2.5, comp_dt),
                        ),
                        dist,
                    ),
                    tracing.constant(4.0, comp_dt),
                ),
                dist,
            ),
            tracing.constant(2.0, comp_dt),
        )
        weights = numpy_ops.where(numpy_ops.greater_equal(dist, one), p2, p1)
        weights = numpy_ops.where(
            numpy_ops.greater_equal(dist, tracing.constant(2.0, comp_dt)),
            zero,
            weights,
        )
    else:
        radius = 3.0 if kernel_name == "lanczos3" else 5.0
        pi_c = tracing.constant(float(np.pi), comp_dt)
        rad_c = tracing.constant(radius, comp_dt)
        pi_x = numpy_ops.multiply(pi_c, dist)
        num = numpy_ops.multiply(
            rad_c,
            numpy_ops.multiply(
                numpy_ops.sin(pi_x),
                numpy_ops.sin(numpy_ops.divide(pi_x, rad_c)),
            ),
        )
        den = numpy_ops.multiply(pi_x, pi_x)
        safe_den = numpy_ops.where(numpy_ops.not_equal(dist, zero), den, one)
        weights = numpy_ops.where(
            numpy_ops.greater(dist, tracing.constant(1e-3, comp_dt)),
            numpy_ops.divide(num, safe_den),
            one,
        )
        weights = numpy_ops.where(numpy_ops.greater(dist, rad_c), zero, weights)

    total_sum = numpy_ops.sum(weights, axis=0, keepdims=True)
    eps_c = tracing.constant(1000.0 * float(np.finfo(np.float32).eps), comp_dt)
    safe_sum = numpy_ops.where(
        numpy_ops.not_equal(total_sum, zero), total_sum, one
    )
    weights = numpy_ops.where(
        numpy_ops.greater(numpy_ops.abs(total_sum), eps_c),
        numpy_ops.divide(weights, safe_sum),
        zero,
    )
    in_minus = numpy_ops.subtract(core.cast(in_size_sym, comp_dt), half)
    valid_mask = numpy_ops.reshape(
        numpy_ops.logical_and(
            numpy_ops.greater_equal(sample_f, tracing.constant(-0.5, comp_dt)),
            numpy_ops.less_equal(sample_f, in_minus),
        ),
        (1, out_size),
    )
    return numpy_ops.where(valid_mask, weights, zero)


def _crop_or_pad_aspect_symbolic(
    x_nchw, target_h, target_w, crop, pad, fill_value, comp_dt
):
    h_static, w_static = x_nchw.shape[2], x_nchw.shape[3]
    if crop:
        if h_static is not None and w_static is not None:
            ch = max(
                min(h_static, int(float(w_static * target_h) / target_w)), 1
            )
            cw = max(
                min(w_static, int(float(h_static * target_w) / target_h)), 1
            )
            hs = int(float(h_static - ch) / 2)
            ws = int(float(w_static - cw) / 2)
            return x_nchw[:, :, hs : hs + ch, ws : ws + cw]
        sh = core.shape(x_nchw)
        h_i, w_i = sh[2], sh[3]
        ch_raw = tracing.as_input(
            numpy_ops.divide(
                numpy_ops.multiply(core.cast(w_i, "float32"), float(target_h)),
                float(target_w),
            ),
            "int64",
        )
        cw_raw = tracing.as_input(
            numpy_ops.divide(
                numpy_ops.multiply(core.cast(h_i, "float32"), float(target_w)),
                float(target_h),
            ),
            "int64",
        )
        one_i = tracing.constant(1, "int64")
        ch = numpy_ops.maximum(numpy_ops.minimum(h_i, ch_raw), one_i)
        cw = numpy_ops.maximum(numpy_ops.minimum(w_i, cw_raw), one_i)
        hs = tracing.as_input(
            numpy_ops.divide(
                core.cast(numpy_ops.subtract(h_i, ch), "float32"), 2.0
            ),
            "int64",
        )
        ws = tracing.as_input(
            numpy_ops.divide(
                core.cast(numpy_ops.subtract(w_i, cw), "float32"), 2.0
            ),
            "int64",
        )
        return x_nchw[
            :, :, hs : numpy_ops.add(hs, ch), ws : numpy_ops.add(ws, cw)
        ]

    if pad:
        if h_static is not None and w_static is not None:
            ph = max(h_static, int(float(w_static * target_h) / target_w))
            pw = max(w_static, int(float(h_static * target_w) / target_h))
            hs = int(float(ph - h_static) / 2)
            ws = int(float(pw - w_static) / 2)
            if hs > 0:
                return numpy_ops.pad(
                    x_nchw,
                    [(0, 0), (0, 0), (hs, hs), (0, 0)],
                    constant_values=fill_value,
                )
            if ws > 0:
                return numpy_ops.pad(
                    x_nchw,
                    [(0, 0), (0, 0), (0, 0), (ws, ws)],
                    constant_values=fill_value,
                )
            return x_nchw
        sh = core.shape(x_nchw)
        h_i, w_i = sh[2], sh[3]
        ph_raw = tracing.as_input(
            numpy_ops.divide(
                numpy_ops.multiply(core.cast(w_i, "float32"), float(target_h)),
                float(target_w),
            ),
            "int64",
        )
        pw_raw = tracing.as_input(
            numpy_ops.divide(
                numpy_ops.multiply(core.cast(h_i, "float32"), float(target_w)),
                float(target_h),
            ),
            "int64",
        )
        ph = numpy_ops.maximum(h_i, ph_raw)
        pw = numpy_ops.maximum(w_i, pw_raw)
        hs = tracing.as_input(
            numpy_ops.divide(
                core.cast(numpy_ops.subtract(ph, h_i), "float32"), 2.0
            ),
            "int64",
        )
        ws_raw = tracing.as_input(
            numpy_ops.divide(
                core.cast(numpy_ops.subtract(pw, w_i), "float32"), 2.0
            ),
            "int64",
        )
        zero_i = tracing.constant(0, "int64")
        ws = numpy_ops.where(numpy_ops.greater(hs, zero_i), zero_i, ws_raw)
        pads_8 = numpy_ops._shape_tensor([0, 0, hs, ws, 0, 0, hs, ws])
        return tracing.emit(
            "Pad",
            [x_nchw, pads_8, tracing.constant(fill_value, comp_dt)],
            tracing.ONNXKerasTensor(
                (x_nchw.shape[0], x_nchw.shape[1], None, None), comp_dt
            ),
            mode="constant",
        )
    return x_nchw


def _resize_symbolic(
    images,
    size,
    interpolation,
    antialias,
    crop_to_aspect_ratio,
    pad_to_aspect_ratio,
    fill_value,
    data_format,
):
    target_h, target_w = int(size[0]), int(size[1])
    was_3d = images.ndim == 3
    x = numpy_ops.expand_dims(images, 0) if was_3d else images
    if data_format == "channels_last":
        x = numpy_ops.transpose(x, (0, 3, 1, 2))

    orig_dt = standardize_dtype(x.dtype)
    comp_dt = (
        orig_dt if orig_dt in ("float16", "float32", "float64") else "float32"
    )
    if (
        interpolation in ("bicubic", "lanczos3", "lanczos5") or antialias
    ) and comp_dt == "float16":
        comp_dt = "float32"
    x_f = core.cast(x, comp_dt)
    x_f = _crop_or_pad_aspect_symbolic(
        x_f,
        target_h,
        target_w,
        crop_to_aspect_ratio,
        pad_to_aspect_ratio,
        fill_value,
        comp_dt,
    )

    b_dim, c_dim = core.shape(x_f)[0], core.shape(x_f)[1]
    out_spec = tracing.ONNXKerasTensor(
        (x_f.shape[0], x_f.shape[1], target_h, target_w), comp_dt
    )
    empty_roi = tracing.constant(np.array([], dtype="float32"), "float32")
    empty_scales = tracing.constant(np.array([], dtype="float32"), "float32")

    if interpolation == "nearest" and comp_dt != "float64":
        sizes_tensor = numpy_ops._shape_tensor(
            [b_dim, c_dim, target_h, target_w]
        )
        resized = tracing.emit(
            "Resize",
            [x_f, empty_roi, empty_scales, sizes_tensor],
            out_spec,
            mode="nearest",
            coordinate_transformation_mode="half_pixel",
            nearest_mode="round_prefer_ceil",
        )
    elif interpolation == "nearest":
        cur = x_f
        for ax, out_n in ((2, target_h), (3, target_w)):
            in_s = cur.shape[ax]
            if in_s == out_n:
                continue
            if in_s is not None:
                idx_np = np.clip(
                    np.floor(
                        (np.arange(out_n, dtype=np.float64) + 0.5)
                        * (float(in_s) / float(out_n))
                    ).astype(np.int64),
                    0,
                    max(in_s - 1, 0),
                )
                idx_1d = tracing.constant(idx_np, "int64")
            else:
                in_rt = core.shape(cur)[ax]
                pos = tracing.constant(
                    np.arange(out_n, dtype=np.float64) + 0.5, "float64"
                )
                coord = numpy_ops.multiply(
                    pos,
                    numpy_ops.divide(
                        tracing.as_input(in_rt, "float64"),
                        tracing.constant(float(out_n), "float64"),
                    ),
                )
                max_i = numpy_ops.maximum(
                    tracing.constant(0, "int64"),
                    numpy_ops.subtract(
                        tracing.as_input(in_rt, "int64"),
                        tracing.constant(1, "int64"),
                    ),
                )
                idx_1d = numpy_ops.clip(
                    tracing.as_input(numpy_ops.floor(coord), "int64"),
                    tracing.constant(0, "int64"),
                    max_i,
                )
            new_sh = cur.shape[:ax] + (out_n,) + cur.shape[ax + 1 :]
            cur = tracing.emit(
                "Gather",
                [cur, tracing.as_input(idx_1d, "int64")],
                tracing.ONNXKerasTensor(new_sh, comp_dt),
                axis=ax,
            )
        resized = cur
    elif interpolation == "bilinear" and not antialias and comp_dt != "float64":
        sizes_tensor = numpy_ops._shape_tensor(
            [b_dim, c_dim, target_h, target_w]
        )
        resized = tracing.emit(
            "Resize",
            [x_f, empty_roi, empty_scales, sizes_tensor],
            out_spec,
            mode="linear",
            coordinate_transformation_mode="half_pixel",
        )
    else:
        # Separable bicubic / Lanczos3 / Lanczos5 / antialias / float64
        # resampling along H then W.
        cur = x_f
        h_in, w_in = cur.shape[2], cur.shape[3]
        if h_in != target_h:
            if h_in is not None:
                sc_h = float(target_h) / float(h_in) if h_in != 0 else 1.0
                w_mat_h = tracing.constant(
                    _compute_weight_mat_np(
                        h_in,
                        target_h,
                        sc_h,
                        0.0,
                        interpolation,
                        antialias,
                        dtype=comp_dt,
                    ),
                    comp_dt,
                )
            else:
                h_rt = core.shape(cur)[2]
                sc_h = numpy_ops.where(
                    numpy_ops.greater(h_rt, tracing.constant(0, "int64")),
                    numpy_ops.divide(
                        tracing.constant(float(target_h), comp_dt),
                        core.cast(h_rt, comp_dt),
                    ),
                    tracing.constant(1.0, comp_dt),
                )
                w_mat_h = _compute_weight_mat_symbolic(
                    h_rt, target_h, sc_h, 0.0, interpolation, antialias, comp_dt
                )
            cur_t = numpy_ops.transpose(cur, (0, 1, 3, 2))
            cur_h = numpy_ops.matmul(cur_t, w_mat_h)
            cur = numpy_ops.transpose(cur_h, (0, 1, 3, 2))
        if w_in != target_w:
            if w_in is not None:
                sc_w = float(target_w) / float(w_in) if w_in != 0 else 1.0
                w_mat_w = tracing.constant(
                    _compute_weight_mat_np(
                        w_in,
                        target_w,
                        sc_w,
                        0.0,
                        interpolation,
                        antialias,
                        dtype=comp_dt,
                    ),
                    comp_dt,
                )
            else:
                w_rt = core.shape(cur)[3]
                sc_w = numpy_ops.where(
                    numpy_ops.greater(w_rt, tracing.constant(0, "int64")),
                    numpy_ops.divide(
                        tracing.constant(float(target_w), comp_dt),
                        core.cast(w_rt, comp_dt),
                    ),
                    tracing.constant(1.0, comp_dt),
                )
                w_mat_w = _compute_weight_mat_symbolic(
                    w_rt, target_w, sc_w, 0.0, interpolation, antialias, comp_dt
                )
            cur = numpy_ops.matmul(cur, w_mat_w)
        resized = cur

    if data_format == "channels_last":
        resized = numpy_ops.transpose(resized, (0, 2, 3, 1))
    if was_3d:
        resized = numpy_ops.squeeze(resized, axis=0)
    if is_int_dtype(orig_dt):
        info = np.iinfo(tracing.to_numpy_dtype(orig_dt))
        resized = numpy_ops.clip(
            numpy_ops.round(resized), float(info.min), float(info.max)
        )
    return core.cast(resized, orig_dt)


def resize(
    images,
    size,
    interpolation="bilinear",
    antialias=False,
    crop_to_aspect_ratio=False,
    pad_to_aspect_ratio=False,
    fill_mode="constant",
    fill_value=0.0,
    data_format=None,
):
    data_format = standardize_data_format(data_format)
    if interpolation not in RESIZE_INTERPOLATIONS:
        raise ValueError(
            "Invalid value for argument `interpolation`. Expected one of "
            f"{RESIZE_INTERPOLATIONS}. Received: interpolation={interpolation}"
        )
    if fill_mode != "constant":
        raise ValueError(
            "Invalid value for argument `fill_mode`. Only `'constant'` "
            f"is supported. Received: fill_mode={fill_mode}"
        )
    if pad_to_aspect_ratio and crop_to_aspect_ratio:
        raise ValueError(
            "Only one of `pad_to_aspect_ratio` & `crop_to_aspect_ratio` "
            "can be `True`."
        )
    if len(size) != 2:
        raise ValueError(
            "Argument `size` must be a tuple of two elements "
            f"(height, width). Received: size={size}"
        )
    img_t = (
        images
        if tracing.is_symbolic(images)
        else core.convert_to_tensor(images)
    )
    _validate_images_rank_3_or_4(img_t.shape)
    if tracing.is_symbolic(images):
        return _resize_symbolic(
            images,
            size,
            interpolation,
            antialias,
            crop_to_aspect_ratio,
            pad_to_aspect_ratio,
            fill_value,
            data_format,
        )

    ph = placeholder(img_t.shape, standardize_dtype(img_t.dtype))
    sym_out = _resize_symbolic(
        ph,
        size,
        interpolation,
        antialias,
        crop_to_aspect_ratio,
        pad_to_aspect_ratio,
        fill_value,
        data_format,
    )
    sess, in_names = build_session([ph], [sym_out])
    return run_session(sess, in_names, [img_t])[0]


def _boundary_index_symbolic(idx_i64, dim_i64, fill_mode):
    zero = tracing.constant(0, "int64")
    one = tracing.constant(1, "int64")
    dim_m1 = numpy_ops.maximum(zero, numpy_ops.subtract(dim_i64, one))
    if fill_mode == "constant":
        in_b = numpy_ops.logical_and(
            numpy_ops.greater_equal(idx_i64, zero),
            numpy_ops.less(idx_i64, dim_i64),
        )
        safe = numpy_ops.minimum(numpy_ops.maximum(idx_i64, zero), dim_m1)
        return safe, in_b
    if fill_mode == "nearest":
        return numpy_ops.minimum(numpy_ops.maximum(idx_i64, zero), dim_m1), None
    if fill_mode == "wrap":
        safe_d = numpy_ops.maximum(one, dim_i64)
        wrapped = numpy_ops.mod(idx_i64, safe_d)
        return (
            numpy_ops.where(
                numpy_ops.less(dim_i64, tracing.constant(2, "int64")),
                zero,
                wrapped,
            ),
            None,
        )
    if fill_mode == "mirror":
        two_d_m2 = numpy_ops.maximum(
            one,
            numpy_ops.subtract(
                numpy_ops.multiply(tracing.constant(2, "int64"), dim_i64),
                tracing.constant(2, "int64"),
            ),
        )
        m = numpy_ops.mod(idx_i64, two_d_m2)
        refl = numpy_ops.where(
            numpy_ops.less(m, dim_i64), m, numpy_ops.subtract(two_d_m2, m)
        )
        return (
            numpy_ops.where(
                numpy_ops.less(dim_i64, tracing.constant(2, "int64")),
                zero,
                refl,
            ),
            None,
        )
    # fill_mode == "reflect" (d c b a | a b c d, period 2 * L)
    two_d = numpy_ops.maximum(
        one, numpy_ops.multiply(tracing.constant(2, "int64"), dim_i64)
    )
    m = numpy_ops.mod(idx_i64, two_d)
    two_d_m1 = numpy_ops.subtract(two_d, one)
    return (
        numpy_ops.where(
            numpy_ops.less(m, dim_i64), m, numpy_ops.subtract(two_d_m1, m)
        ),
        None,
    )


def map_coordinates(
    inputs, coordinates, order, fill_mode="constant", fill_value=0.0
):
    if fill_mode not in FILL_MODES:
        raise ValueError(
            "Invalid value for argument `fill_mode`. Expected one of "
            f"{FILL_MODES}. Received: fill_mode={fill_mode}"
        )
    if order not in (0, 1):
        raise ValueError(
            "Invalid value for argument `order`. Expected one of [0, 1]. "
            f"Received: order={order}"
        )
    any_sym = tracing.any_symbolic(inputs, coordinates)
    in_t = (
        inputs
        if tracing.is_symbolic(inputs)
        else core.convert_to_tensor(inputs)
    )
    if isinstance(coordinates, (list, tuple)) and not tracing.is_symbolic(
        coordinates
    ):
        if any(tracing.is_symbolic(c) for c in coordinates):
            any_sym = True
            coord_t = numpy_ops.stack(list(coordinates), axis=0)
        else:
            coord_t = core.convert_to_tensor(np.stack(coordinates, axis=0))
    else:
        coord_t = (
            coordinates
            if tracing.is_symbolic(coordinates)
            else core.convert_to_tensor(coordinates)
        )

    if len(coord_t.shape) < 2:
        raise ValueError(
            "Invalid coordinates rank: expected at least rank 2. "
            f"Received: {coord_t.shape}"
        )
    if coord_t.shape[0] is not None and coord_t.shape[0] != len(in_t.shape):
        raise ValueError(
            "First dim of `coordinates` must be the same as the rank of "
            f"`inputs`. Received inputs {in_t.shape} and coordinates "
            f"{coord_t.shape}"
        )

    orig_dt = standardize_dtype(in_t.dtype)
    if any_sym:
        k_ndim = len(in_t.shape)
        comp_dt = "float64" if orig_dt == "float64" else "float32"
        in_work = (
            core.cast(in_t, comp_dt)
            if is_float_dtype(orig_dt) or order == 1
            else in_t
        )
        work_dt = standardize_dtype(in_work.dtype)
        c_f = core.cast(coord_t, comp_dt)
        coord_slices = core.unstack(c_f, num=k_ndim, axis=0)
        out_shape = coord_t.shape[1:]
        dims_i64 = [
            tracing.constant(in_t.shape[ax], "int64")
            if in_t.shape[ax] is not None
            else core.shape(in_t)[ax]
            for ax in range(k_ndim)
        ]
        fill_const = tracing.constant(fill_value, work_dt)

        if order == 0:
            safe_list = []
            valid_mask = None
            for ax in range(k_ndim):
                idx_ax = tracing.as_input(
                    numpy_ops.round(coord_slices[ax]), "int64"
                )
                s_ax, v_ax = _boundary_index_symbolic(
                    idx_ax, dims_i64[ax], fill_mode
                )
                safe_list.append(s_ax)
                if v_ax is not None:
                    valid_mask = (
                        v_ax
                        if valid_mask is None
                        else numpy_ops.logical_and(valid_mask, v_ax)
                    )
            coords_nd = numpy_ops.stack(safe_list, axis=-1)
            gathered = tracing.emit(
                "GatherND",
                [in_work, tracing.as_input(coords_nd, "int64")],
                tracing.ONNXKerasTensor(out_shape, work_dt),
            )
            if valid_mask is not None:
                gathered = numpy_ops.where(valid_mask, gathered, fill_const)
            return (
                gathered if work_dt == orig_dt else core.cast(gathered, orig_dt)
            )

        floors_i64 = []
        fracs = []
        one_f = tracing.constant(1.0, comp_dt)
        one_i = tracing.constant(1, "int64")
        for ax in range(k_ndim):
            fl_f = numpy_ops.floor(coord_slices[ax])
            floors_i64.append(tracing.as_input(fl_f, "int64"))
            fracs.append(numpy_ops.subtract(coord_slices[ax], fl_f))

        total = None
        for bits in itertools.product((0, 1), repeat=k_ndim):
            safe_list = []
            valid_mask = None
            w_prod = None
            for ax, bit in enumerate(bits):
                idx_ax = (
                    numpy_ops.add(floors_i64[ax], one_i)
                    if bit == 1
                    else floors_i64[ax]
                )
                w_ax = (
                    fracs[ax]
                    if bit == 1
                    else numpy_ops.subtract(one_f, fracs[ax])
                )
                w_prod = (
                    w_ax if w_prod is None else numpy_ops.multiply(w_prod, w_ax)
                )
                s_ax, v_ax = _boundary_index_symbolic(
                    idx_ax, dims_i64[ax], fill_mode
                )
                safe_list.append(s_ax)
                if v_ax is not None:
                    valid_mask = (
                        v_ax
                        if valid_mask is None
                        else numpy_ops.logical_and(valid_mask, v_ax)
                    )
            coords_nd = numpy_ops.stack(safe_list, axis=-1)
            val_corner = tracing.emit(
                "GatherND",
                [in_work, tracing.as_input(coords_nd, "int64")],
                tracing.ONNXKerasTensor(out_shape, work_dt),
            )
            if valid_mask is not None:
                val_corner = numpy_ops.where(valid_mask, val_corner, fill_const)
            term = numpy_ops.multiply(val_corner, w_prod)
            total = term if total is None else numpy_ops.add(total, term)

        if is_int_dtype(orig_dt):
            total = numpy_ops.round(total)
        return total if work_dt == orig_dt else core.cast(total, orig_dt)

    import scipy.ndimage

    coord_dt = standardize_dtype(coord_t.dtype)
    coord_arr = np.asarray(
        coord_t,
        dtype=np.float32 if coord_dt in ("float16", "bfloat16") else None,
    )
    padding = [
        (
            max(-int(np.floor(np.min(c))) + 1, 0) if c.size > 0 else 0,
            max(int(np.ceil(np.max(c))) + 1 - sz, 0) if c.size > 0 else 0,
        )
        for c, sz in zip(coord_arr, in_t.shape)
    ]
    # Match Keras NumPy backend `np.int64` shift promotion when `p[0] > 0`
    # so float32 coordinates keep full precision during scipy interpolation.
    shifted = [
        c + (np.int64(p[0]) if p[0] else 0) for p, c in zip(padding, coord_arr)
    ]
    pad_mode = {
        "nearest": "edge",
        "mirror": "reflect",
        "reflect": "symmetric",
    }.get(fill_mode, fill_mode)
    np_work_dt = (
        np.float64
        if orig_dt == "float64"
        else (
            np.float32
            if is_float_dtype(orig_dt)
            else tracing.to_numpy_dtype(orig_dt)
        )
    )
    in_arr = np.asarray(in_t, dtype=np_work_dt)
    if fill_mode == "constant":
        padded = np.pad(
            in_arr, padding, mode=pad_mode, constant_values=fill_value
        )
    else:
        padded = np.pad(in_arr, padding, mode=pad_mode)
    res = scipy.ndimage.map_coordinates(
        padded, shifted, order=order, mode=fill_mode, cval=fill_value
    )
    return res.astype(tracing.to_numpy_dtype(orig_dt))


def _sample_bhwc_2d_symbolic(
    images_bhwc, y_bhw, x_bhw, order, fill_mode, fill_value, comp_dt
):
    b_s, h_s, w_s, c_s = images_bhwc.shape
    sh = core.shape(images_bhwc)
    h_i64 = tracing.constant(h_s, "int64") if h_s is not None else sh[1]
    w_i64 = tracing.constant(w_s, "int64") if w_s is not None else sh[2]
    out_spec = tracing.ONNXKerasTensor((b_s, h_s, w_s, c_s), comp_dt)
    fill_c = tracing.constant(fill_value, comp_dt)

    if order == 0:
        yi = tracing.as_input(numpy_ops.round(y_bhw), "int64")
        xi = tracing.as_input(numpy_ops.round(x_bhw), "int64")
        sy, vy = _boundary_index_symbolic(yi, h_i64, fill_mode)
        sx, vx = _boundary_index_symbolic(xi, w_i64, fill_mode)
        coords = numpy_ops.stack([sy, sx], axis=-1)
        got = tracing.emit(
            "GatherND",
            [images_bhwc, tracing.as_input(coords, "int64")],
            out_spec,
            batch_dims=1,
        )
        if vy is not None and vx is not None:
            valid = numpy_ops.expand_dims(numpy_ops.logical_and(vy, vx), -1)
            got = numpy_ops.where(valid, got, fill_c)
        return got

    fy_f = numpy_ops.floor(y_bhw)
    fx_f = numpy_ops.floor(x_bhw)
    fy_i = tracing.as_input(fy_f, "int64")
    fx_i = tracing.as_input(fx_f, "int64")
    wy1 = numpy_ops.subtract(y_bhw, fy_f)
    wx1 = numpy_ops.subtract(x_bhw, fx_f)
    one_f = tracing.constant(1.0, comp_dt)
    one_i = tracing.constant(1, "int64")
    wy0 = numpy_ops.subtract(one_f, wy1)
    wx0 = numpy_ops.subtract(one_f, wx1)

    total = None
    for by, wy in ((0, wy0), (1, wy1)):
        yi = numpy_ops.add(fy_i, one_i) if by == 1 else fy_i
        sy, vy = _boundary_index_symbolic(yi, h_i64, fill_mode)
        for bx, wx in ((0, wx0), (1, wx1)):
            xi = numpy_ops.add(fx_i, one_i) if bx == 1 else fx_i
            sx, vx = _boundary_index_symbolic(xi, w_i64, fill_mode)
            coords = numpy_ops.stack([sy, sx], axis=-1)
            val = tracing.emit(
                "GatherND",
                [images_bhwc, tracing.as_input(coords, "int64")],
                out_spec,
                batch_dims=1,
            )
            if vy is not None and vx is not None:
                valid = numpy_ops.expand_dims(numpy_ops.logical_and(vy, vx), -1)
                val = numpy_ops.where(valid, val, fill_c)
            w_2d = numpy_ops.expand_dims(numpy_ops.multiply(wy, wx), -1)
            term = numpy_ops.multiply(val, w_2d)
            total = term if total is None else numpy_ops.add(total, term)
    return total


def affine_transform(
    images,
    transform,
    interpolation="bilinear",
    fill_mode="constant",
    fill_value=0,
    data_format=None,
):
    data_format = standardize_data_format(data_format)
    if interpolation not in AFFINE_TRANSFORM_INTERPOLATIONS:
        raise ValueError(
            "Invalid value for argument `interpolation`. Expected one of "
            f"{set(AFFINE_TRANSFORM_INTERPOLATIONS)}. Received: {interpolation}"
        )
    if fill_mode not in FILL_MODES:
        raise ValueError(
            "Invalid value for argument `fill_mode`. Expected one of "
            f"{FILL_MODES}. Received: {fill_mode}"
        )
    any_sym = tracing.any_symbolic(images, transform)
    img_t = (
        images
        if tracing.is_symbolic(images)
        else core.convert_to_tensor(images)
    )
    tr_t = (
        transform
        if tracing.is_symbolic(transform)
        else core.convert_to_tensor(transform)
    )
    _validate_images_rank_3_or_4(img_t.shape)
    if len(tr_t.shape) not in (1, 2):
        raise ValueError(
            "Invalid transform rank: expected rank 1 (single transform) "
            "or rank 2 (batch of transforms). Received input with shape: "
            f"transform.shape={tr_t.shape}"
        )
    if tr_t.shape[-1] is not None and tr_t.shape[-1] != 8:
        raise ValueError(
            "Invalid transform shape: expected the last dimension to be 8. "
            f"Received: transform.shape={tr_t.shape}"
        )

    orig_dt = standardize_dtype(img_t.dtype)
    comp_dt = "float64" if orig_dt == "float64" else "float32"
    order = AFFINE_TRANSFORM_INTERPOLATIONS[interpolation]

    if any_sym:
        was_3d = img_t.ndim == 3
        x = numpy_ops.expand_dims(img_t, 0) if was_3d else img_t
        if data_format == "channels_first":
            x = numpy_ops.transpose(x, (0, 2, 3, 1))
        x_f = core.cast(x, comp_dt)
        tr_2d = (
            numpy_ops.expand_dims(core.cast(tr_t, comp_dt), 0)
            if tr_t.ndim == 1
            else core.cast(tr_t, comp_dt)
        )
        sh = core.shape(x_f)
        b_rt, h_rt, w_rt, c_rt = sh[0], sh[1], sh[2], sh[3]
        if tr_2d.shape[0] == 1 and x_f.shape[0] != 1:
            tr_2d = numpy_ops.broadcast_to(tr_2d, (b_rt, 8))

        ys_i64 = _axis_iota_i64(x_f.shape[1], h_rt)
        xs_i64 = _axis_iota_i64(x_f.shape[2], w_rt)
        cs_i64 = _axis_iota_i64(x_f.shape[3], c_rt)
        yy = numpy_ops.reshape(core.cast(ys_i64, comp_dt), (1, -1, 1, 1))
        xx = numpy_ops.reshape(core.cast(xs_i64, comp_dt), (1, 1, -1, 1))
        cc = numpy_ops.reshape(core.cast(cs_i64, comp_dt), (1, 1, 1, -1))
        a0, a1, a2, b0, b1, b2, c0, c1 = [
            numpy_ops.reshape(col, (-1, 1, 1, 1))
            for col in core.unstack(tr_2d, num=8, axis=-1)
        ]
        # Matches keras/src/backend/numpy/ops/image.py:621-641:
        # coord_y = t4 * y + t3 * x + t6 * c + t5
        # coord_x = t1 * y + t0 * x + t7 * c + t2
        # coord_c = c
        bcast_grid = numpy_ops.zeros((b_rt, h_rt, w_rt, c_rt), dtype=comp_dt)
        y_bhwc = numpy_ops.add(
            numpy_ops.add(
                numpy_ops.add(
                    numpy_ops.multiply(b1, yy), numpy_ops.multiply(b0, xx)
                ),
                numpy_ops.add(numpy_ops.multiply(c0, cc), b2),
            ),
            bcast_grid,
        )
        x_bhwc = numpy_ops.add(
            numpy_ops.add(
                numpy_ops.add(
                    numpy_ops.multiply(a1, yy), numpy_ops.multiply(a0, xx)
                ),
                numpy_ops.add(numpy_ops.multiply(c1, cc), a2),
            ),
            bcast_grid,
        )
        c_i64_grid = numpy_ops.add(
            numpy_ops.reshape(cs_i64, (1, 1, 1, -1)),
            numpy_ops.zeros((b_rt, h_rt, w_rt, c_rt), dtype="int64"),
        )
        out_spec = tracing.ONNXKerasTensor(x_f.shape, comp_dt)
        fill_c = tracing.constant(fill_value, comp_dt)

        if order == 0:
            yi = tracing.as_input(numpy_ops.round(y_bhwc), "int64")
            xi = tracing.as_input(numpy_ops.round(x_bhwc), "int64")
            sy, vy = _boundary_index_symbolic(yi, h_rt, fill_mode)
            sx, vx = _boundary_index_symbolic(xi, w_rt, fill_mode)
            coords = numpy_ops.stack([sy, sx, c_i64_grid], axis=-1)
            warped = tracing.emit(
                "GatherND",
                [x_f, tracing.as_input(coords, "int64")],
                out_spec,
                batch_dims=1,
            )
            if vy is not None and vx is not None:
                warped = numpy_ops.where(
                    numpy_ops.logical_and(vy, vx), warped, fill_c
                )
        else:
            fy_f = numpy_ops.floor(y_bhwc)
            fx_f = numpy_ops.floor(x_bhwc)
            fy_i = tracing.as_input(fy_f, "int64")
            fx_i = tracing.as_input(fx_f, "int64")
            wy1 = numpy_ops.subtract(y_bhwc, fy_f)
            wx1 = numpy_ops.subtract(x_bhwc, fx_f)
            one_f = tracing.constant(1.0, comp_dt)
            one_i = tracing.constant(1, "int64")
            wy0 = numpy_ops.subtract(one_f, wy1)
            wx0 = numpy_ops.subtract(one_f, wx1)
            warped = None
            for by, wy in ((0, wy0), (1, wy1)):
                yi = numpy_ops.add(fy_i, one_i) if by == 1 else fy_i
                sy, vy = _boundary_index_symbolic(yi, h_rt, fill_mode)
                for bx, wx in ((0, wx0), (1, wx1)):
                    xi = numpy_ops.add(fx_i, one_i) if bx == 1 else fx_i
                    sx, vx = _boundary_index_symbolic(xi, w_rt, fill_mode)
                    coords = numpy_ops.stack([sy, sx, c_i64_grid], axis=-1)
                    val = tracing.emit(
                        "GatherND",
                        [x_f, tracing.as_input(coords, "int64")],
                        out_spec,
                        batch_dims=1,
                    )
                    if vy is not None and vx is not None:
                        val = numpy_ops.where(
                            numpy_ops.logical_and(vy, vx), val, fill_c
                        )
                    term = numpy_ops.multiply(val, numpy_ops.multiply(wy, wx))
                    warped = (
                        term if warped is None else numpy_ops.add(warped, term)
                    )
        if data_format == "channels_first":
            warped = numpy_ops.transpose(warped, (0, 3, 1, 2))
        if was_3d:
            warped = numpy_ops.squeeze(warped, axis=0)
        if is_int_dtype(orig_dt):
            warped = numpy_ops.round(warped)
        return warped if comp_dt == orig_dt else core.cast(warped, orig_dt)

    # Eager path matching keras/src/backend/numpy/ops/image.py:593-662
    # (including c0, c1 channel terms).
    np_comp = np.float64 if orig_dt == "float64" else np.float32
    imgs = np.asarray(img_t, dtype=np_comp)
    tr = np.array(tr_t, dtype=np_comp, copy=True)
    need_squeeze = False
    if imgs.ndim == 3:
        imgs = np.expand_dims(imgs, axis=0)
        need_squeeze = True
    if tr.ndim == 1:
        tr = np.expand_dims(tr, axis=0)
    if data_format == "channels_first":
        imgs = np.transpose(imgs, (0, 2, 3, 1))
    bsz = imgs.shape[0]
    if tr.shape[0] == 1 and bsz > 1:
        tr = np.tile(tr, (bsz, 1))

    meshgrid = np.meshgrid(
        *[np.arange(sz) for sz in imgs.shape[1:]], indexing="ij"
    )
    indices = np.concatenate(
        [np.expand_dims(m, axis=-1) for m in meshgrid], axis=-1
    )
    indices = np.tile(indices, (bsz, 1, 1, 1, 1))
    a0 = tr[:, 0].copy()
    a2 = tr[:, 2].copy()
    b1 = tr[:, 4].copy()
    b2 = tr[:, 5].copy()
    tr[:, 0] = b1
    tr[:, 2] = b2
    tr[:, 4] = a0
    tr[:, 5] = a2
    tr = np.pad(tr, pad_width=[[0, 0], [0, 1]], constant_values=1)
    tr = np.reshape(tr, (bsz, 3, 3))
    offset = np.pad(tr[:, 0:2, 2].copy(), pad_width=[[0, 0], [0, 1]])
    tr[:, 0:2, 2] = 0
    coords = np.einsum("Bhwij,Bjk->Bhwik", indices, tr)
    coords = np.moveaxis(coords, source=-1, destination=1)
    coords += np.reshape(offset, (*offset.shape, 1, 1, 1))
    affined = np.stack(
        [
            map_coordinates(
                imgs[i],
                coords[i],
                order=order,
                fill_mode=fill_mode,
                fill_value=fill_value,
            )
            for i in range(bsz)
        ],
        axis=0,
    )
    if data_format == "channels_first":
        affined = np.transpose(affined, (0, 3, 1, 2))
    if need_squeeze:
        affined = np.squeeze(affined, axis=0)
    if is_int_dtype(orig_dt):
        affined = np.rint(affined)
    return affined.astype(tracing.to_numpy_dtype(orig_dt))


def _solve_8x8_symbolic(mat_b88, rhs_b81, comp_dt):
    """Batched 8x8 Gauss-Jordan linear solver in pure ONNX ops.

    Uses partial pivoting.
    """
    aug = numpy_ops.concatenate([mat_b88, rhs_b81], axis=-1)
    eps = tracing.constant(1e-12, comp_dt)
    row_idx = tracing.constant(
        np.arange(8, dtype="int64").reshape(1, 8, 1), "int64"
    )
    for k in range(8):
        col_k = aug[:, :, k]
        abs_col = numpy_ops.abs(col_k)
        valid_rows = tracing.constant((np.arange(8) >= k).reshape(1, 8), "bool")
        masked_abs = numpy_ops.where(
            valid_rows, abs_col, tracing.constant(-1.0, comp_dt)
        )
        piv_i = tracing.as_input(
            numpy_ops.argmax(masked_abs, axis=1, keepdims=True), "int64"
        )
        piv_3d = numpy_ops.expand_dims(piv_i, -1)
        row_k = aug[:, k : k + 1, :]
        row_piv = tracing.emit(
            "GatherND",
            [aug, tracing.as_input(piv_3d, "int64")],
            tracing.ONNXKerasTensor((aug.shape[0], 1, 9), comp_dt),
            batch_dims=1,
        )
        k_c = tracing.constant(k, "int64")
        aug = numpy_ops.where(
            numpy_ops.equal(row_idx, k_c),
            row_piv,
            numpy_ops.where(numpy_ops.equal(row_idx, piv_3d), row_k, aug),
        )
        piv_row = aug[:, k : k + 1, :]
        piv_val = piv_row[:, :, k : k + 1]
        safe_piv = numpy_ops.where(
            numpy_ops.less(numpy_ops.abs(piv_val), eps), eps, piv_val
        )
        norm_row = numpy_ops.divide(piv_row, safe_piv)
        factors = aug[:, :, k : k + 1]
        elim = numpy_ops.subtract(aug, numpy_ops.multiply(factors, norm_row))
        aug = numpy_ops.where(numpy_ops.equal(row_idx, k_c), norm_row, elim)
    return aug[:, :, 8]


def _compute_homography_symbolic(start_pts, end_pts, comp_dt):
    sp = core.cast(start_pts, comp_dt)
    ep = core.cast(end_pts, comp_dt)
    sx = [sp[:, i, 0] for i in range(4)]
    sy = [sp[:, i, 1] for i in range(4)]
    ex = [ep[:, i, 0] for i in range(4)]
    ey = [ep[:, i, 1] for i in range(4)]
    ones = numpy_ops.ones_like(ex[0])
    zeros = numpy_ops.zeros_like(ex[0])
    rows = []
    rhs = []
    for i in range(4):
        rows.append(
            numpy_ops.stack(
                [
                    ex[i],
                    ey[i],
                    ones,
                    zeros,
                    zeros,
                    zeros,
                    numpy_ops.negative(numpy_ops.multiply(sx[i], ex[i])),
                    numpy_ops.negative(numpy_ops.multiply(sx[i], ey[i])),
                ],
                axis=-1,
            )
        )
        rows.append(
            numpy_ops.stack(
                [
                    zeros,
                    zeros,
                    zeros,
                    ex[i],
                    ey[i],
                    ones,
                    numpy_ops.negative(numpy_ops.multiply(sy[i], ex[i])),
                    numpy_ops.negative(numpy_ops.multiply(sy[i], ey[i])),
                ],
                axis=-1,
            )
        )
        rhs.extend([sx[i], sy[i]])
    mat = numpy_ops.stack(rows, axis=1)
    vec = numpy_ops.expand_dims(numpy_ops.stack(rhs, axis=-1), -1)
    return _solve_8x8_symbolic(mat, vec, comp_dt)


def compute_homography_matrix(start_points, end_points):
    sp = core.convert_to_tensor(start_points)
    ep = core.convert_to_tensor(end_points)
    dt = standardize_dtype(dtypes.result_type(sp.dtype, ep.dtype, "float32"))
    work_dt = np.float64 if dt == "float64" else np.float32
    sp = sp.astype(work_dt)
    ep = ep.astype(work_dt)
    sx = [sp[:, i, 0] for i in range(4)]
    sy = [sp[:, i, 1] for i in range(4)]
    ex = [ep[:, i, 0] for i in range(4)]
    ey = [ep[:, i, 1] for i in range(4)]
    ones = np.ones_like(ex[0])
    zeros = np.zeros_like(ex[0])
    rows = []
    rhs = []
    for i in range(4):
        rows.append(
            np.stack(
                [
                    ex[i],
                    ey[i],
                    ones,
                    zeros,
                    zeros,
                    zeros,
                    -sx[i] * ex[i],
                    -sx[i] * ey[i],
                ],
                axis=-1,
            )
        )
        rows.append(
            np.stack(
                [
                    zeros,
                    zeros,
                    zeros,
                    ex[i],
                    ey[i],
                    ones,
                    -sy[i] * ex[i],
                    -sy[i] * ey[i],
                ],
                axis=-1,
            )
        )
        rhs.extend([sx[i], sy[i]])
    coeff = np.stack(rows, axis=1)
    target = np.expand_dims(np.stack(rhs, axis=-1), axis=-1)
    sol = np.linalg.solve(coeff, target).reshape([-1, 8])
    return sol.astype(tracing.to_numpy_dtype(dt))


def perspective_transform(
    images,
    start_points,
    end_points,
    interpolation="bilinear",
    fill_value=0,
    data_format=None,
):
    data_format = standardize_data_format(data_format)
    if interpolation not in AFFINE_TRANSFORM_INTERPOLATIONS:
        raise ValueError(
            "Invalid value for argument `interpolation`. Expected one of "
            f"{set(AFFINE_TRANSFORM_INTERPOLATIONS)}. Received: {interpolation}"
        )
    any_sym = tracing.any_symbolic(images, start_points, end_points)
    img_t = (
        images
        if tracing.is_symbolic(images)
        else core.convert_to_tensor(images)
    )
    sp_t = (
        start_points
        if tracing.is_symbolic(start_points)
        else core.convert_to_tensor(start_points)
    )
    ep_t = (
        end_points
        if tracing.is_symbolic(end_points)
        else core.convert_to_tensor(end_points)
    )
    _validate_images_rank_3_or_4(img_t.shape)
    if (
        sp_t.ndim not in (2, 3)
        or (sp_t.shape[-2] is not None and sp_t.shape[-2] != 4)
        or (sp_t.shape[-1] is not None and sp_t.shape[-1] != 2)
    ):
        raise ValueError(
            "Invalid start_points shape: expected (4,2) for a single image"
            f" or (N,4,2) for a batch. Received shape: {sp_t.shape}"
        )
    if (
        ep_t.ndim not in (2, 3)
        or (ep_t.shape[-2] is not None and ep_t.shape[-2] != 4)
        or (ep_t.shape[-1] is not None and ep_t.shape[-1] != 2)
    ):
        raise ValueError(
            "Invalid end_points shape: expected (4,2) for a single image"
            f" or (N,4,2) for a batch. Received shape: {ep_t.shape}"
        )
    if len(sp_t.shape) != len(ep_t.shape) or any(
        d1 is not None and d2 is not None and d1 != d2
        for d1, d2 in zip(sp_t.shape, ep_t.shape)
    ):
        raise ValueError(
            "start_points and end_points must have the same shape."
            f" Received start_points.shape={sp_t.shape}, "
            f"end_points.shape={ep_t.shape}"
        )

    orig_dt = standardize_dtype(img_t.dtype)
    comp_dt = "float64" if orig_dt == "float64" else "float32"
    order = AFFINE_TRANSFORM_INTERPOLATIONS[interpolation]

    if any_sym:
        was_3d = img_t.ndim == 3
        x = numpy_ops.expand_dims(img_t, 0) if was_3d else img_t
        if data_format == "channels_first":
            x = numpy_ops.transpose(x, (0, 2, 3, 1))
        x_f = core.cast(x, comp_dt)
        sp_3d = numpy_ops.expand_dims(sp_t, 0) if sp_t.ndim == 2 else sp_t
        ep_3d = numpy_ops.expand_dims(ep_t, 0) if ep_t.ndim == 2 else ep_t
        if tracing.any_symbolic(sp_3d, ep_3d):
            tr_2d = _compute_homography_symbolic(sp_3d, ep_3d, comp_dt)
        else:
            tr_2d = tracing.constant(
                compute_homography_matrix(sp_3d, ep_3d), comp_dt
            )
        sh = core.shape(x_f)
        b_rt, h_rt, w_rt = sh[0], sh[1], sh[2]
        if tr_2d.shape[0] == 1 and x_f.shape[0] != 1:
            tr_2d = numpy_ops.broadcast_to(tr_2d, (b_rt, 8))

        ys_i64 = _axis_iota_i64(x_f.shape[1], h_rt)
        xs_i64 = _axis_iota_i64(x_f.shape[2], w_rt)
        yy = numpy_ops.reshape(core.cast(ys_i64, comp_dt), (1, -1, 1))
        xx = numpy_ops.reshape(core.cast(xs_i64, comp_dt), (1, 1, -1))
        a0, a1, a2, a3, a4, a5, a6, a7 = [
            numpy_ops.reshape(c, (-1, 1, 1))
            for c in core.unstack(tr_2d, num=8, axis=-1)
        ]
        denom = numpy_ops.add(
            numpy_ops.add(
                numpy_ops.multiply(a6, xx), numpy_ops.multiply(a7, yy)
            ),
            tracing.constant(1.0, comp_dt),
        )
        x_in = numpy_ops.divide(
            numpy_ops.add(
                numpy_ops.add(
                    numpy_ops.multiply(a0, xx), numpy_ops.multiply(a1, yy)
                ),
                a2,
            ),
            denom,
        )
        y_in = numpy_ops.divide(
            numpy_ops.add(
                numpy_ops.add(
                    numpy_ops.multiply(a3, xx), numpy_ops.multiply(a4, yy)
                ),
                a5,
            ),
            denom,
        )
        bcast_grid = numpy_ops.zeros((b_rt, h_rt, w_rt), dtype=comp_dt)
        y_bhw = numpy_ops.add(y_in, bcast_grid)
        x_bhw = numpy_ops.add(x_in, bcast_grid)
        warped = _sample_bhwc_2d_symbolic(
            x_f, y_bhw, x_bhw, order, "constant", fill_value, comp_dt
        )
        if data_format == "channels_first":
            warped = numpy_ops.transpose(warped, (0, 3, 1, 2))
        if was_3d:
            warped = numpy_ops.squeeze(warped, axis=0)
        if is_int_dtype(orig_dt):
            warped = numpy_ops.round(warped)
        return warped if comp_dt == orig_dt else core.cast(warped, orig_dt)

    ph_img = placeholder(img_t.shape, orig_dt)
    sym_out = perspective_transform(
        ph_img,
        sp_t,
        ep_t,
        interpolation=interpolation,
        fill_value=fill_value,
        data_format=data_format,
    )
    sess, in_names = build_session([ph_img], [sym_out])
    return run_session(sess, in_names, [img_t])[0]


def gaussian_blur(
    images, kernel_size=(3, 3), sigma=(1.0, 1.0), data_format=None
):
    data_format = standardize_data_format(data_format)
    is_sym = tracing.any_symbolic(images, kernel_size, sigma)
    img_t = (
        images
        if tracing.is_symbolic(images)
        else core.convert_to_tensor(images)
    )
    _validate_images_rank_3_or_4(img_t.shape)
    if isinstance(kernel_size, (int, np.integer)):
        kh = kw = int(kernel_size)
    else:
        ks = core.convert_to_tensor(kernel_size)
        kh, kw = int(ks[0]), int(ks[1])
    orig_dt = standardize_dtype(img_t.dtype)
    comp_dt = (
        "float32"
        if is_sym
        else ("float64" if orig_dt == "float64" else "float32")
    )

    was_3d = img_t.ndim == 3
    channels_axis = -1 if data_format == "channels_last" else -3
    num_ch = img_t.shape[channels_axis]
    if num_ch is None:
        raise ValueError(
            "Channel dimension must be statically known for `gaussian_blur`."
        )

    def _gauss_1d(sz, sig_val):
        coords = (
            np.arange(
                sz, dtype=np.float64 if comp_dt == "float64" else np.float32
            )
            - (sz - 1) / 2.0
        )
        if tracing.is_symbolic(sig_val):
            c_t = tracing.constant(coords, comp_dt)
            s_t = core.cast(sig_val, comp_dt)
            k1 = numpy_ops.exp(
                numpy_ops.multiply(
                    tracing.constant(-0.5, comp_dt),
                    numpy_ops.square(numpy_ops.divide(c_t, s_t)),
                )
            )
            return numpy_ops.divide(k1, numpy_ops.sum(k1))
        s_f = float(sig_val)
        k1 = np.exp(-0.5 * (coords / s_f) ** 2)
        return k1 / np.sum(k1)

    if isinstance(sigma, (int, float, np.floating, np.integer)):
        sig_h = sig_w = sigma
    elif tracing.is_symbolic(sigma):
        sig_h, sig_w = sigma[0], sigma[1]
    else:
        sig_arr = np.asarray(sigma)
        sig_h, sig_w = sig_arr[0], sig_arr[1]

    k1_h = _gauss_1d(kh, sig_h)
    k1_w = _gauss_1d(kw, sig_w)
    if tracing.any_symbolic(k1_h, k1_w):
        k2d = numpy_ops.multiply(
            numpy_ops.reshape(k1_h, (kh, 1)), numpy_ops.reshape(k1_w, (1, kw))
        )
        if orig_dt in ("float16", "bfloat16"):
            k2d = core.cast(core.cast(k2d, orig_dt), comp_dt)
        dw_kernel = numpy_ops.broadcast_to(
            numpy_ops.reshape(k2d, (kh, kw, 1, 1)), (kh, kw, num_ch, 1)
        )
    else:
        k2d = np.outer(k1_h, k1_w)
        if orig_dt in ("float16", "bfloat16"):
            k2d = k2d.astype(tracing.to_numpy_dtype(orig_dt)).astype(np.float32)
        dw_kernel = np.tile(k2d[:, :, None, None], (1, 1, num_ch, 1)).astype(
            np.float64 if comp_dt == "float64" else np.float32
        )

    pad_h = (kh - 1) // 2
    pad_h_after = kh - 1 - pad_h
    pad_w = (kw - 1) // 2
    pad_w_after = kw - 1 - pad_w

    if is_sym:
        x = numpy_ops.expand_dims(img_t, 0) if was_3d else img_t
        x_f = core.cast(x, comp_dt)
        if data_format == "channels_last":
            x_pad = numpy_ops.pad(
                x_f,
                [(0, 0), (pad_h, pad_h_after), (pad_w, pad_w_after), (0, 0)],
            )
        else:
            x_pad = numpy_ops.pad(
                x_f,
                [(0, 0), (0, 0), (pad_h, pad_h_after), (pad_w, pad_w_after)],
            )
        blurred = nn_ops.depthwise_conv(
            x_pad,
            dw_kernel,
            strides=(1, 1),
            padding="valid",
            data_format=data_format,
        )
        if was_3d:
            blurred = numpy_ops.squeeze(blurred, axis=0)
        if is_int_dtype(orig_dt):
            blurred = numpy_ops.round(blurred)
        return blurred if comp_dt == orig_dt else core.cast(blurred, orig_dt)

    x = np.expand_dims(img_t, 0) if was_3d else img_t
    x_f = x.astype(
        np.float64 if comp_dt == "float64" else np.float32, copy=False
    )
    if data_format == "channels_last":
        x_pad = np.pad(
            x_f, [(0, 0), (pad_h, pad_h_after), (pad_w, pad_w_after), (0, 0)]
        )
    else:
        x_pad = np.pad(
            x_f, [(0, 0), (0, 0), (pad_h, pad_h_after), (pad_w, pad_w_after)]
        )
    blurred = nn_ops.depthwise_conv(
        x_pad,
        dw_kernel,
        strides=(1, 1),
        padding="valid",
        data_format=data_format,
    )
    if was_3d:
        blurred = np.squeeze(blurred, axis=0)
    if is_int_dtype(orig_dt):
        blurred = np.rint(blurred)
    return blurred.astype(tracing.to_numpy_dtype(orig_dt))


def _split_elastic_seeds(seed):
    if (
        seed is None
        or isinstance(seed, random_ops.SeedGenerator)
        or tracing.is_symbolic(seed)
    ):
        return seed, seed
    if isinstance(seed, (int, np.integer)):
        return seed, int(random_ops._mix_seed_24bit(int(seed), 1))
    arr = np.asarray(seed).reshape(-1)
    if arr.size == 0:
        return None, None
    return seed, int(random_ops._mix_seed_24bit(int(arr[0]), int(arr[-1]) + 1))


def elastic_transform(
    images,
    alpha=20.0,
    sigma=5.0,
    interpolation="bilinear",
    fill_mode="reflect",
    fill_value=0.0,
    seed=None,
    data_format=None,
):
    data_format = standardize_data_format(data_format)
    if interpolation not in AFFINE_TRANSFORM_INTERPOLATIONS:
        raise ValueError(
            "Invalid value for argument `interpolation`. Expected one of "
            f"{set(AFFINE_TRANSFORM_INTERPOLATIONS)}. Received: {interpolation}"
        )
    if fill_mode not in FILL_MODES:
        raise ValueError(
            "Invalid value for argument `fill_mode`. Expected one of "
            f"{FILL_MODES}. Received: {fill_mode}"
        )
    any_sym = tracing.any_symbolic(images, alpha, sigma)
    img_t = (
        images
        if tracing.is_symbolic(images)
        else core.convert_to_tensor(images)
    )
    _validate_images_rank_3_or_4(img_t.shape)
    if tracing.is_symbolic(sigma):
        raise NotImplementedError(
            "Symbolic `sigma` in `elastic_transform` is not supported because "
            "`kernel_size = int(6 * sigma) | 1` requires static kernel bounds."
        )
    sig_val = float(sigma)
    ks = (int(6 * sig_val) | 1, int(6 * sig_val) | 1)
    orig_dt = standardize_dtype(img_t.dtype)
    comp_dt = "float64" if orig_dt == "float64" else "float32"
    order = AFFINE_TRANSFORM_INTERPOLATIONS[interpolation]

    if any_sym:
        was_3d = img_t.ndim == 3
        x = numpy_ops.expand_dims(img_t, 0) if was_3d else img_t
        if data_format == "channels_first":
            x = numpy_ops.transpose(x, (0, 2, 3, 1))
        x_f = core.cast(x, comp_dt)
        sh = core.shape(x_f)
        b_rt, h_rt, w_rt = sh[0], sh[1], sh[2]
        seed_x, seed_y = _split_elastic_seeds(seed)
        dx = numpy_ops.multiply(
            random_ops.normal(
                (b_rt, h_rt, w_rt, 1), dtype=comp_dt, seed=seed_x
            ),
            tracing.constant(sig_val, comp_dt),
        )
        dy = numpy_ops.multiply(
            random_ops.normal(
                (b_rt, h_rt, w_rt, 1), dtype=comp_dt, seed=seed_y
            ),
            tracing.constant(sig_val, comp_dt),
        )
        dx = numpy_ops.squeeze(
            gaussian_blur(
                dx,
                kernel_size=ks,
                sigma=(sig_val, sig_val),
                data_format="channels_last",
            ),
            axis=-1,
        )
        dy = numpy_ops.squeeze(
            gaussian_blur(
                dy,
                kernel_size=ks,
                sigma=(sig_val, sig_val),
                data_format="channels_last",
            ),
            axis=-1,
        )
        ys_i64 = _axis_iota_i64(x_f.shape[1], h_rt)
        xs_i64 = _axis_iota_i64(x_f.shape[2], w_rt)
        yy = numpy_ops.reshape(core.cast(ys_i64, comp_dt), (1, -1, 1))
        xx = numpy_ops.reshape(core.cast(xs_i64, comp_dt), (1, 1, -1))
        alpha_f = core.cast(alpha, comp_dt)
        dist_y = numpy_ops.add(yy, numpy_ops.multiply(alpha_f, dy))
        dist_x = numpy_ops.add(xx, numpy_ops.multiply(alpha_f, dx))
        warped = _sample_bhwc_2d_symbolic(
            x_f, dist_y, dist_x, order, fill_mode, fill_value, comp_dt
        )
        if data_format == "channels_first":
            warped = numpy_ops.transpose(warped, (0, 3, 1, 2))
        if was_3d:
            warped = numpy_ops.squeeze(warped, axis=0)
        if is_int_dtype(orig_dt):
            warped = numpy_ops.round(warped)
        return warped if comp_dt == orig_dt else core.cast(warped, orig_dt)

    was_3d = img_t.ndim == 3
    x = np.asarray(img_t)
    if was_3d:
        x = np.expand_dims(x, 0)
    if data_format == "channels_first":
        x = np.transpose(x, (0, 2, 3, 1))
    bsz, h, w, ch = x.shape
    np_in_dt = tracing.to_numpy_dtype(orig_dt)
    rng = random_ops._numpy_rng(draw_seed(seed))
    dx = rng.normal(size=(bsz, h, w, 1), loc=0.0, scale=1.0).astype(
        np_in_dt
    ) * np.asarray(sig_val, dtype=np_in_dt)
    dy = rng.normal(size=(bsz, h, w, 1), loc=0.0, scale=1.0).astype(
        np_in_dt
    ) * np.asarray(sig_val, dtype=np_in_dt)
    dx = np.asarray(
        gaussian_blur(
            dx,
            kernel_size=ks,
            sigma=(sig_val, sig_val),
            data_format="channels_last",
        )
    )[..., 0]
    dy = np.asarray(
        gaussian_blur(
            dy,
            kernel_size=ks,
            sigma=(sig_val, sig_val),
            data_format="channels_last",
        )
    )[..., 0]
    xx, yy = np.meshgrid(
        np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
    )
    dist_x = xx[None, :, :] + float(alpha) * dx.astype(np.float32)
    dist_y = yy[None, :, :] + float(alpha) * dy.astype(np.float32)
    out = np.empty_like(x)
    for b in range(bsz):
        for c in range(ch):
            out[b, :, :, c] = map_coordinates(
                x[b, :, :, c],
                [dist_y[b], dist_x[b]],
                order=order,
                fill_mode=fill_mode,
                fill_value=fill_value,
            )
    if data_format == "channels_first":
        out = np.transpose(out, (0, 3, 1, 2))
    if was_3d:
        out = np.squeeze(out, axis=0)
    return out.astype(np_in_dt)


def scale_and_translate(
    images,
    output_shape,
    scale,
    translation,
    spatial_dims,
    method,
    antialias=True,
):
    if method not in SCALE_AND_TRANSLATE_METHODS:
        raise ValueError(
            "Invalid value for argument `method`. Expected one of "
            f"{SCALE_AND_TRANSLATE_METHODS}. Received: method={method}"
        )
    if method in ("linear", "bilinear", "trilinear", "triangle"):
        k_name = "linear"
    elif method in ("cubic", "bicubic", "tricubic"):
        k_name = "cubic"
    else:
        k_name = method

    out_sh = tuple(
        None if (d is None or tracing.is_symbolic(d)) else int(d)
        for d in output_shape
    )
    sp_dims = tuple(int(d) for d in spatial_dims)
    any_sym = tracing.any_symbolic(images, scale, translation, output_shape)
    img_t = (
        images
        if tracing.is_symbolic(images)
        else core.convert_to_tensor(images)
    )
    orig_dt = standardize_dtype(img_t.dtype)

    if len(sp_dims) == 0:
        return (
            img_t if tracing.is_symbolic(img_t) else np.array(img_t, copy=True)
        )

    if any_sym:
        comp_dt = "float64" if orig_dt == "float64" else "float32"
        cur = core.cast(img_t, comp_dt)
        ndim = cur.ndim
        for i, d_raw in enumerate(sp_dims):
            d = d_raw % ndim
            m_s = cur.shape[d]
            n_out = out_sh[d]
            if n_out is None:
                raise ValueError(
                    "`output_shape` along `spatial_dims` must be statically "
                    "known."
                )
            sc_i = scale[i]
            tr_i = translation[i]
            if m_s is not None and not tracing.any_symbolic(sc_i, tr_i):
                w_mat = tracing.constant(
                    _compute_weight_mat_np(
                        m_s,
                        n_out,
                        float(sc_i),
                        float(tr_i),
                        k_name,
                        antialias,
                        dtype=comp_dt,
                    ),
                    comp_dt,
                )
            else:
                m_rt = m_s if m_s is not None else core.shape(cur)[d]
                w_mat = _compute_weight_mat_symbolic(
                    m_rt, n_out, sc_i, tr_i, k_name, antialias, comp_dt
                )
            perm_to_last = [ax for ax in range(ndim) if ax != d] + [d]
            if perm_to_last != list(range(ndim)):
                cur = numpy_ops.transpose(cur, perm_to_last)
            cur = numpy_ops.matmul(cur, w_mat)
            if perm_to_last != list(range(ndim)):
                inv_perm = [0] * ndim
                for new_p, old_p in enumerate(perm_to_last):
                    inv_perm[old_p] = new_p
                cur = numpy_ops.transpose(cur, inv_perm)
        if is_int_dtype(orig_dt):
            cur = numpy_ops.clip(
                numpy_ops.round(cur),
                core.cast(numpy_ops.min(img_t), comp_dt),
                core.cast(numpy_ops.max(img_t), comp_dt),
            )
        return cur if comp_dt == orig_dt else core.cast(cur, orig_dt)

    sc_arr = core.convert_to_tensor(scale)
    tr_arr = core.convert_to_tensor(translation)
    w_dt = np.float64 if orig_dt == "float64" else np.float32
    use_rounding = is_int_dtype(orig_dt)
    cur = np.asarray(img_t, dtype=w_dt).copy()
    for i, d_raw in enumerate(sp_dims):
        d = d_raw % cur.ndim
        m_in, n_out = cur.shape[d], int(out_sh[d])
        w_mat = _compute_weight_mat_np(
            m_in,
            n_out,
            float(sc_arr[i]),
            float(tr_arr[i]),
            k_name,
            antialias,
            dtype=w_dt,
        )
        cur = np.tensordot(cur, w_mat, axes=(d, 0))
        cur = np.moveaxis(cur, -1, d)
    if use_rounding:
        cur = np.clip(np.round(cur), float(np.min(img_t)), float(np.max(img_t)))
    return cur.astype(tracing.to_numpy_dtype(orig_dt))


def sobel_edges(images, data_format=None):
    data_format = standardize_data_format(data_format)
    is_sym = tracing.is_symbolic(images)
    img_t = images if is_sym else core.convert_to_tensor(images)
    if len(img_t.shape) != 4:
        raise ValueError(
            f"`sobel_edges` expects rank-4 batched images, got {img_t.shape}."
        )
    orig_dt = standardize_dtype(img_t.dtype)
    comp_dt = (
        "float32"
        if is_sym
        else ("float64" if orig_dt == "float64" else "float32")
    )
    channels_axis = -1 if data_format == "channels_last" else 1
    num_ch = img_t.shape[channels_axis]
    if num_ch is None:
        raise ValueError(
            "Channel dimension must be statically known for `sobel_edges`."
        )

    ky = np.array(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        dtype=np.float64 if comp_dt == "float64" else np.float32,
    )
    kx = np.array(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=np.float64 if comp_dt == "float64" else np.float32,
    )
    k_pair = np.stack([ky, kx], axis=-1)  # (3, 3, 2)
    dw_kernel = np.tile(
        k_pair[:, :, None, :], (1, 1, num_ch, 1)
    )  # (3, 3, C, 2)

    if is_sym:
        x_f = core.cast(img_t, comp_dt)
        if data_format == "channels_last":
            x_pad = numpy_ops.pad(
                x_f, [(0, 0), (1, 1), (1, 1), (0, 0)], mode="symmetric"
            )
            conv_out = nn_ops.depthwise_conv(
                x_pad,
                dw_kernel,
                strides=(1, 1),
                padding="valid",
                data_format="channels_last",
            )
            sh = core.shape(x_f)
            res = numpy_ops.reshape(conv_out, (sh[0], sh[1], sh[2], num_ch, 2))
            res.shape = (*img_t.shape[:3], num_ch, 2)
        else:
            x_pad = numpy_ops.pad(
                x_f, [(0, 0), (0, 0), (1, 1), (1, 1)], mode="symmetric"
            )
            conv_out = nn_ops.depthwise_conv(
                x_pad,
                dw_kernel,
                strides=(1, 1),
                padding="valid",
                data_format="channels_first",
            )
            sh = core.shape(x_f)
            res_5d = numpy_ops.reshape(
                conv_out, (sh[0], num_ch, 2, sh[2], sh[3])
            )
            res = numpy_ops.transpose(res_5d, (0, 1, 3, 4, 2))
            res.shape = (
                img_t.shape[0],
                num_ch,
                img_t.shape[2],
                img_t.shape[3],
                2,
            )
        return res if comp_dt == orig_dt else core.cast(res, orig_dt)

    import scipy.ndimage

    np_work = np.float64 if orig_dt == "float64" else np.float32
    x_w = img_t.astype(np_work, copy=False)
    if data_format == "channels_first":
        x_w = np.transpose(x_w, (0, 2, 3, 1))
    bsz, h, w, ch = x_w.shape
    edges = np.empty((bsz, h, w, ch, 2), dtype=np_work)
    for b in range(bsz):
        for c in range(ch):
            edges[b, :, :, c, 0] = scipy.ndimage.sobel(x_w[b, :, :, c], axis=0)
            edges[b, :, :, c, 1] = scipy.ndimage.sobel(x_w[b, :, :, c], axis=1)
    if data_format == "channels_first":
        edges = np.transpose(edges, (0, 3, 1, 2, 4))
    return edges.astype(tracing.to_numpy_dtype(orig_dt))
