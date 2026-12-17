import numpy as np
import scipy.special

from keras.src.backend.common import dtypes
from keras.src.backend.common import standardize_dtype
from keras_onnxruntime.src.compiler import tracing
from keras_onnxruntime.src.ops import core
from keras_onnxruntime.src.ops import numpy as numpy_ops


def top_k(x, k, sorted=True, is_stable=True):
    if tracing.any_symbolic(x, k):
        x_t = x if tracing.is_symbolic(x) else core.convert_to_tensor(x)
        k_val = None if tracing.is_symbolic(k) else int(k)
        if k_val is not None and k_val < 0:
            raise ValueError(f"`k` must be non-negative, got {k_val}.")
        if x_t.ndim == 0:
            raise ValueError("`top_k` requires an input tensor with rank >= 1.")
        if (
            k_val is not None
            and x_t.shape[-1] is not None
            and k_val > x_t.shape[-1]
        ):
            raise ValueError(
                f"`k` ({k_val}) cannot exceed last dimension ({x_t.shape[-1]})."
            )
        out_shape = list(x_t.shape)
        out_shape[-1] = k_val
        val_spec = tracing.ONNXKerasTensor(out_shape, x_t.dtype)
        idx_i64_spec = tracing.ONNXKerasTensor(out_shape, "int64")
        k_1d = tracing.as_int64_1d(k)
        values, indices_i64 = tracing.emit_multi(
            "TopK",
            [x_t, k_1d],
            [val_spec, idx_i64_spec],
            axis=-1,
            largest=1,
            sorted=int(sorted),
        )
        return values, core.cast(indices_i64, "int32")

    arr = np.asarray(core.convert_to_tensor(x))
    k = int(k)
    if k < 0:
        raise ValueError(f"`k` must be non-negative, got {k}.")
    if arr.ndim == 0:
        raise ValueError("`top_k` requires an input tensor with rank >= 1.")
    if k > arr.shape[-1]:
        raise ValueError(
            f"`k` ({k}) cannot exceed last dimension ({arr.shape[-1]})."
        )
    if k == 0:
        return arr[..., :0], np.empty(arr.shape[:-1] + (0,), dtype="int32")
    if not is_stable and not sorted:
        indices = np.argpartition(arr, -k, axis=-1)[..., -k:]
        values = np.take_along_axis(arr, indices, axis=-1)
        return values, indices.astype("int32")
    if not is_stable and sorted:
        sorted_indices = np.argsort(arr, axis=-1)[..., ::-1]
        sorted_values = np.take_along_axis(arr, sorted_indices, axis=-1)
        return sorted_values[..., :k], sorted_indices[..., :k].astype("int32")
    # Stable descending sort breaking ties toward smaller original indices,
    # matching ONNX `TopK(sorted=1)`.
    rev_indices = np.argsort(np.flip(arr, axis=-1), axis=-1, kind="stable")[
        ..., ::-1
    ]
    orig_indices = arr.shape[-1] - 1 - rev_indices
    values = np.take_along_axis(arr, orig_indices, axis=-1)
    return values[..., :k], orig_indices[..., :k].astype("int32")


def rsqrt(x):
    if tracing.is_symbolic(x):
        dt = numpy_ops._promote(x, force_float=True)
        spec = tracing.ONNXKerasTensor(x.shape, dt)
        root = tracing.emit("Sqrt", [tracing.as_input(x, dt)], spec)
        return tracing.emit("Reciprocal", [root], spec)
    arr = numpy_ops._as_eager_tensor(x)
    dt = dtypes.promote_to_float_dtype(arr.dtype)
    work = arr.astype(np.float32) if dt == "bfloat16" else arr.astype(dt)
    return np.reciprocal(np.sqrt(work)).astype(tracing.to_numpy_dtype(dt))


def erf(x):
    if tracing.is_symbolic(x):
        dt = numpy_ops._promote(x, force_float=True)
        spec = tracing.ONNXKerasTensor(x.shape, dt)
        return tracing.emit("Erf", [tracing.as_input(x, dt)], spec)
    arr = numpy_ops._as_eager_tensor(x)
    dt = dtypes.promote_to_float_dtype(arr.dtype)
    if dt not in ("bfloat16", "float16", "float32"):
        raise NotImplementedError(
            f"The ONNX `Erf` op does not support {dt} inputs, so "
            "this operation is not implemented yet for that dtype in the "
            "onnxruntime backend."
        )
    work = (
        arr.astype(np.float32)
        if dt in ("bfloat16", "float16")
        else arr.astype(dt)
    )
    return scipy.special.erf(work).astype(tracing.to_numpy_dtype(dt))


def logsumexp(x, axis=None, keepdims=False):
    if tracing.is_symbolic(x):
        return numpy_ops._reduce(
            "ReduceLogSumExp", "Logsumexp", x, axis, keepdims, module="math"
        )
    arr = numpy_ops._as_eager_tensor(x)
    dt = numpy_ops._promote(arr, force_float=True, int64_to_floatx=True)
    exec_dt = np.float32 if dt == "bfloat16" else tracing.to_numpy_dtype(dt)
    return np.asarray(
        scipy.special.logsumexp(
            arr.astype(exec_dt),
            axis=numpy_ops._np_axis(axis),
            keepdims=keepdims,
        ),
        dtype=tracing.to_numpy_dtype(dt),
    )


def _segment_reduce(
    data, segment_ids, reduction, num_segments=None, sorted=False
):
    del sorted
    from keras.src.backend.common import is_float_dtype

    if tracing.any_symbolic(data, segment_ids, num_segments):
        d_t = (
            data if tracing.is_symbolic(data) else core.convert_to_tensor(data)
        )
        orig_dt = standardize_dtype(d_t.dtype)
        is_bool = orig_dt == "bool"
        dt = "int32" if is_bool else orig_dt
        if is_bool:
            d_t = core.cast(d_t, "int32")
        s_t = tracing.as_input(segment_ids, "int64")
        zero_i64 = tracing.constant(0, "int64")
        if num_segments is None:
            if 0 in s_t.shape:
                n_seg_rt = zero_i64
            elif None in s_t.shape:
                n_seg_rt = core.cond(
                    numpy_ops.equal(
                        core.shape(s_t)[0], tracing.constant(0, "int64")
                    ),
                    lambda: zero_i64,
                    lambda: numpy_ops.maximum(
                        zero_i64,
                        numpy_ops.add(
                            numpy_ops.max(s_t), tracing.constant(1, "int64")
                        ),
                    ),
                )
            else:
                n_seg_rt = numpy_ops.maximum(
                    zero_i64,
                    numpy_ops.add(
                        numpy_ops.max(s_t), tracing.constant(1, "int64")
                    ),
                )
            n_seg_static = None
        elif tracing.is_symbolic(num_segments):
            n_seg_rt = tracing.as_input(num_segments, "int64")
            n_seg_static = None
        else:
            n_seg_static = int(num_segments)
            n_seg_rt = tracing.constant(n_seg_static, "int64")

        alloc_rt = numpy_ops.add(n_seg_rt, tracing.constant(1, "int64"))
        alloc_dims = [
            alloc_rt if n_seg_static is None else n_seg_static + 1,
            *[
                d_t.shape[i] if d_t.shape[i] is not None else core.shape(d_t)[i]
                for i in range(1, d_t.ndim)
            ],
        ]
        if reduction == "add":
            init_buf = numpy_ops.zeros(alloc_dims, dtype=dt)
        elif reduction == "mul":
            init_buf = numpy_ops.ones(alloc_dims, dtype=dt)
        elif is_bool:
            fill_v = 0 if reduction == "max" else 1
            init_buf = numpy_ops.full(alloc_dims, fill_v, dtype="int32")
        else:
            if is_float_dtype(dt):
                fill_v = -np.inf if reduction == "max" else np.inf
            else:
                ii = np.iinfo(tracing.to_numpy_dtype(dt))
                fill_v = int(ii.min if reduction == "max" else ii.max)
            init_buf = numpy_ops.full(alloc_dims, fill_v, dtype=dt)

        valid = numpy_ops.logical_and(
            numpy_ops.greater_equal(s_t, zero_i64),
            numpy_ops.less(s_t, n_seg_rt),
        )
        safe_seg = numpy_ops.where(valid, s_t, n_seg_rt)
        idx_2d = numpy_ops.reshape(safe_seg, (-1, 1))
        init_sym = (
            init_buf
            if tracing.is_symbolic(init_buf)
            else tracing.as_input(init_buf, dt)
        )
        upd_sym = d_t if tracing.is_symbolic(d_t) else tracing.as_input(d_t, dt)
        scattered = tracing.emit_scatter_nd(
            init_sym,
            tracing.as_input(idx_2d, "int64"),
            upd_sym,
            tracing.ONNXKerasTensor(init_sym.shape, dt),
            reduction=reduction,
        )
        res = scattered[
            : (n_seg_static if n_seg_static is not None else n_seg_rt)
        ]
        res.shape = (n_seg_static, *d_t.shape[1:])
        if is_bool:
            res = numpy_ops.greater(res, tracing.constant(0, "int32"))
            res.shape = (n_seg_static, *d_t.shape[1:])
        return res

    d_arr = core.convert_to_tensor(data)
    s_arr = np.asarray(segment_ids, dtype="int64")
    dt = standardize_dtype(d_arr.dtype)
    is_bool = dt == "bool"
    work_dt = (
        np.int32
        if is_bool
        else (np.float32 if dt == "bfloat16" else tracing.to_numpy_dtype(dt))
    )
    d_work = d_arr.astype(work_dt, copy=False)
    if num_segments is None:
        n_seg = max(0, int(np.amax(s_arr) + 1)) if s_arr.size > 0 else 0
    else:
        n_seg = int(num_segments)
    valid = (s_arr >= 0) & (s_arr < n_seg)
    out_shape = (n_seg, *d_work.shape[1:])
    if reduction == "add":
        res = np.zeros(out_shape, dtype=work_dt)
        np.add.at(res, s_arr[valid], d_work[valid])
    elif reduction == "mul":
        res = np.ones(out_shape, dtype=work_dt)
        np.multiply.at(res, s_arr[valid], d_work[valid])
    elif reduction == "max":
        fill = (
            0
            if is_bool
            else (-np.inf if is_float_dtype(dt) else np.iinfo(work_dt).min)
        )
        res = np.full(out_shape, fill, dtype=work_dt)
        np.maximum.at(res, s_arr[valid], d_work[valid])
    else:
        fill = (
            1
            if is_bool
            else (np.inf if is_float_dtype(dt) else np.iinfo(work_dt).max)
        )
        res = np.full(out_shape, fill, dtype=work_dt)
        np.minimum.at(res, s_arr[valid], d_work[valid])
    return res > 0 if is_bool else res.astype(tracing.to_numpy_dtype(dt))


def segment_sum(data, segment_ids, num_segments=None, sorted=False):
    return _segment_reduce(data, segment_ids, "add", num_segments, sorted)


def segment_max(data, segment_ids, num_segments=None, sorted=False):
    return _segment_reduce(data, segment_ids, "max", num_segments, sorted)


def segment_min(data, segment_ids, num_segments=None, sorted=False):
    return _segment_reduce(data, segment_ids, "min", num_segments, sorted)


def segment_prod(data, segment_ids, num_segments=None, sorted=False):
    return _segment_reduce(data, segment_ids, "mul", num_segments, sorted)


def in_top_k(targets, predictions, k):
    from keras.src.backend.common import is_float_dtype

    if tracing.any_symbolic(targets, predictions, k):
        p_t = (
            predictions
            if tracing.is_symbolic(predictions)
            else core.convert_to_tensor(predictions)
        )
        p_dt = standardize_dtype(p_t.dtype)
        t_idx = numpy_ops.expand_dims(targets, axis=-1)
        target_vals = numpy_ops.take_along_axis(p_t, t_idx, axis=-1)
        greater_cnt = numpy_ops.sum(
            core.cast(numpy_ops.greater(p_t, target_vals), "int32"), axis=-1
        )
        in_k = numpy_ops.less(greater_cnt, core.cast(k, "int32"))
        if is_float_dtype(p_dt):
            not_nan = numpy_ops.logical_not(
                numpy_ops.isnan(numpy_ops.squeeze(target_vals, axis=-1))
            )
            return numpy_ops.logical_and(not_nan, in_k)
        return in_k
    t_arr = core.convert_to_tensor(targets)
    p_arr = core.convert_to_tensor(predictions)
    p_dt = standardize_dtype(p_arr.dtype)
    if p_dt == "bfloat16":
        p_arr = p_arr.astype(np.float32)
    target_vals = np.take_along_axis(p_arr, t_arr[..., None], axis=-1)
    greater_cnt = np.sum(p_arr > target_vals, axis=-1)
    in_k = greater_cnt < int(k)
    if is_float_dtype(p_dt):
        return (~np.isnan(np.squeeze(target_vals, axis=-1))) & in_k
    return in_k


def cdist(x, y):
    if tracing.any_symbolic(x, y):
        x_t = x if tracing.is_symbolic(x) else core.convert_to_tensor(x)
        y_t = y if tracing.is_symbolic(y) else core.convert_to_tensor(y)
        if x_t.ndim < 2 or y_t.ndim < 2:
            raise ValueError("`cdist` inputs must have rank >= 2.")
        if (
            x_t.shape[-1] is not None
            and y_t.shape[-1] is not None
            and x_t.shape[-1] != y_t.shape[-1]
        ):
            raise ValueError("Last dimension of inputs to `cdist` must match.")
        dt = numpy_ops._promote(x_t, y_t, force_float=True)
        diff = numpy_ops.subtract(
            numpy_ops.expand_dims(core.cast(x_t, dt), -2),
            numpy_ops.expand_dims(core.cast(y_t, dt), -3),
        )
        return numpy_ops.sqrt(
            numpy_ops.sum(numpy_ops.multiply(diff, diff), axis=-1)
        )
    x_arr = core.convert_to_tensor(x)
    y_arr = core.convert_to_tensor(y)
    if x_arr.ndim < 2 or y_arr.ndim < 2:
        raise ValueError("`cdist` inputs must have rank >= 2.")
    if x_arr.shape[-1] != y_arr.shape[-1]:
        raise ValueError("Last dimension of inputs to `cdist` must match.")
    dt = numpy_ops._promote(x_arr, y_arr, force_float=True)
    work_dt = np.float32 if dt == "bfloat16" else tracing.to_numpy_dtype(dt)
    diff = (
        x_arr.astype(work_dt)[..., :, None, :]
        - y_arr.astype(work_dt)[..., None, :, :]
    )
    return np.sqrt(np.sum(diff * diff, axis=-1)).astype(
        tracing.to_numpy_dtype(dt)
    )


def extract_sequences(x, sequence_length, sequence_stride):
    seq_len = int(sequence_length)
    stride = int(sequence_stride)
    if seq_len <= 0 or stride <= 0:
        raise ValueError(
            "`sequence_length` and `sequence_stride` must be positive integers."
        )
    if tracing.is_symbolic(x):
        if x.ndim < 1:
            raise ValueError("`extract_sequences` requires rank >= 1.")
        sig_static = x.shape[-1]
        if sig_static is not None:
            n_frames = 1 + (sig_static - seq_len) // stride
            if n_frames <= 0:
                return numpy_ops.zeros(
                    (*x.shape[:-1], 0, seq_len), dtype=x.dtype
                )
            starts = np.arange(0, n_frames * stride, stride, dtype="int64")
            idx_2d = (
                starts[:, None] + np.arange(seq_len, dtype="int64")[None, :]
            )
            return tracing.emit(
                "Gather",
                [x, idx_2d],
                tracing.ONNXKerasTensor(
                    (*x.shape[:-1], n_frames, seq_len), x.dtype
                ),
                axis=-1,
            )
        sig_rt = core.shape(x)[-1]
        n_frames_rt = numpy_ops.maximum(
            tracing.constant(0, "int64"),
            numpy_ops.add(
                numpy_ops.floor_divide(
                    numpy_ops.subtract(
                        sig_rt, tracing.constant(seq_len, "int64")
                    ),
                    tracing.constant(stride, "int64"),
                ),
                tracing.constant(1, "int64"),
            ),
        )
        limit_rt = numpy_ops.multiply(
            n_frames_rt, tracing.constant(stride, "int64")
        )
        starts_1d = tracing.emit(
            "Range",
            [
                tracing.constant(0, "int64"),
                tracing.as_input(limit_rt, "int64"),
                tracing.constant(stride, "int64"),
            ],
            tracing.ONNXKerasTensor((None,), "int64"),
        )
        starts_2d = numpy_ops.reshape(starts_1d, (-1, 1))
        offsets = tracing.constant(
            np.arange(seq_len, dtype="int64").reshape(1, seq_len), "int64"
        )
        idx_2d = numpy_ops.add(starts_2d, offsets)
        return tracing.emit(
            "Gather",
            [x, tracing.as_input(idx_2d, "int64")],
            tracing.ONNXKerasTensor((*x.shape[:-1], None, seq_len), x.dtype),
            axis=-1,
        )

    arr = np.asarray(core.convert_to_tensor(x))
    n_frames = 1 + (arr.shape[-1] - seq_len) // stride
    if n_frames <= 0:
        return np.empty((*arr.shape[:-1], 0, seq_len), dtype=arr.dtype)
    shape = (*arr.shape[:-1], n_frames, seq_len)
    strides = (*arr.strides[:-1], stride * arr.strides[-1], arr.strides[-1])
    view = np.lib.stride_tricks.as_strided(arr, shape=shape, strides=strides)
    return np.array(view, copy=True)


def _unpack_complex_pair(x):
    from keras.src.backend.common import is_float_dtype

    if not isinstance(x, (tuple, list)) or len(x) != 2:
        raise ValueError(
            "Input `x` should be a tuple of two tensors - real and imaginary. "
            f"Received: x={x}"
        )
    real_raw, imag_raw = x
    any_sym = tracing.any_symbolic(real_raw, imag_raw)
    r = (
        real_raw
        if tracing.is_symbolic(real_raw)
        else core.convert_to_tensor(real_raw)
    )
    im = (
        imag_raw
        if tracing.is_symbolic(imag_raw)
        else core.convert_to_tensor(imag_raw)
    )
    r_dt = standardize_dtype(r.dtype)
    i_dt = standardize_dtype(im.dtype)
    if not is_float_dtype(r_dt) or not is_float_dtype(i_dt):
        raise ValueError(
            "Both tensors in `(real, imag)` must have floating-point dtypes, "
            f"got {r_dt} and {i_dt}."
        )
    if len(r.shape) != len(im.shape) or any(
        d1 is not None and d2 is not None and d1 != d2
        for d1, d2 in zip(r.shape, im.shape)
    ):
        raise ValueError(
            "Both the real and imaginary parts must have the same shape. "
            f"Received: {r.shape} and {im.shape}"
        )
    out_dt = numpy_ops._promote(r, im, force_float=True)
    return r, im, out_dt, any_sym


def _split_complex_last_axis(ri, base_shape, out_dt):
    r_s = tracing.emit_slice(
        ri, [0], [1], [-1], tracing.ONNXKerasTensor((*base_shape, 1), ri.dtype)
    )
    i_s = tracing.emit_slice(
        ri, [1], [2], [-1], tracing.ONNXKerasTensor((*base_shape, 1), ri.dtype)
    )
    r_out = tracing.emit(
        "Squeeze",
        [r_s, tracing.constant([-1], "int64")],
        tracing.ONNXKerasTensor(base_shape, ri.dtype),
    )
    i_out = tracing.emit(
        "Squeeze",
        [i_s, tracing.constant([-1], "int64")],
        tracing.ONNXKerasTensor(base_shape, ri.dtype),
    )
    if standardize_dtype(ri.dtype) != out_dt:
        r_out = core.cast(r_out, out_dt)
        i_out = core.cast(i_out, out_dt)
    return r_out, i_out


def fft(x):
    r, im, out_dt, any_sym = _unpack_complex_pair(x)
    if r.ndim < 1:
        raise ValueError("`fft` requires input tensors with rank >= 1.")
    if any_sym:
        comp_dt = "float32" if out_dt == "bfloat16" else out_dt
        ri = numpy_ops.stack(
            [core.cast(r, comp_dt), core.cast(im, comp_dt)], axis=-1
        )
        y = tracing.emit(
            "DFT",
            [ri],
            tracing.ONNXKerasTensor(ri.shape, comp_dt),
            axis=r.ndim - 1,
            inverse=0,
            onesided=0,
        )
        return _split_complex_last_axis(y, r.shape, out_dt)
    work_dt = np.float64 if out_dt == "float64" else np.float32
    c_out = np.fft.fft(r.astype(work_dt) + 1j * im.astype(work_dt), axis=-1)
    np_dt = tracing.to_numpy_dtype(out_dt)
    return np.real(c_out).astype(np_dt), np.imag(c_out).astype(np_dt)


def _fft2_impl(x, inverse):
    r, im, out_dt, any_sym = _unpack_complex_pair(x)
    if r.ndim < 2:
        raise ValueError("2D FFT operations require input rank >= 2.")
    if any_sym:
        comp_dt = "float32" if out_dt == "bfloat16" else out_dt
        ri = numpy_ops.stack(
            [core.cast(r, comp_dt), core.cast(im, comp_dt)], axis=-1
        )
        y1 = tracing.emit(
            "DFT",
            [ri],
            tracing.ONNXKerasTensor(ri.shape, comp_dt),
            axis=r.ndim - 2,
            inverse=int(inverse),
            onesided=0,
        )
        y2 = tracing.emit(
            "DFT",
            [y1],
            tracing.ONNXKerasTensor(ri.shape, comp_dt),
            axis=r.ndim - 1,
            inverse=int(inverse),
            onesided=0,
        )
        return _split_complex_last_axis(y2, r.shape, out_dt)
    work_dt = np.float64 if out_dt == "float64" else np.float32
    fn = np.fft.ifft2 if inverse else np.fft.fft2
    c_out = fn(r.astype(work_dt) + 1j * im.astype(work_dt))
    np_dt = tracing.to_numpy_dtype(out_dt)
    return np.real(c_out).astype(np_dt), np.imag(c_out).astype(np_dt)


def fft2(x):
    return _fft2_impl(x, inverse=False)


def ifft2(x):
    return _fft2_impl(x, inverse=True)


def rfft(x, fft_length=None):
    from keras.src.backend.common import dtypes
    from keras.src.backend.common import is_float_dtype

    if tracing.is_symbolic(x):
        if x.ndim < 1:
            raise ValueError("`rfft` requires an input tensor with rank >= 1.")
        orig_dt = standardize_dtype(x.dtype)
        out_dt = (
            orig_dt
            if is_float_dtype(orig_dt)
            else standardize_dtype(dtypes.result_type(orig_dt, float))
        )
        comp_dt = "float32" if out_dt == "bfloat16" else out_dt
        x_f = core.cast(x, comp_dt)
        x_unsq = numpy_ops.expand_dims(x_f, axis=-1)
        if fft_length is not None:
            n_val = int(fft_length)
            dft_len = tracing.constant(n_val, "int64")
            out_bins = n_val // 2 + 1
        elif x.shape[-1] is not None:
            n_val = x.shape[-1]
            dft_len = tracing.constant(n_val, "int64")
            out_bins = n_val // 2 + 1
        else:
            dft_len = core.shape(x)[-1]
            out_bins = None
        out_base = (*x.shape[:-1], out_bins)
        y = tracing.emit(
            "DFT",
            [x_unsq, dft_len],
            tracing.ONNXKerasTensor((*out_base, 2), comp_dt),
            axis=x.ndim - 1,
            inverse=0,
            onesided=1,
        )
        return _split_complex_last_axis(y, out_base, out_dt)

    arr = np.asarray(core.convert_to_tensor(x))
    orig_dt = standardize_dtype(arr.dtype)
    out_dt = (
        orig_dt
        if is_float_dtype(orig_dt)
        else standardize_dtype(dtypes.result_type(orig_dt, float))
    )
    work_dt = np.float64 if out_dt == "float64" else np.float32
    c_out = np.fft.rfft(
        arr.astype(work_dt), n=fft_length, axis=-1, norm="backward"
    )
    np_dt = tracing.to_numpy_dtype(out_dt)
    return np.real(c_out).astype(np_dt), np.imag(c_out).astype(np_dt)


def irfft(x, fft_length=None):
    r, im, out_dt, any_sym = _unpack_complex_pair(x)
    if r.ndim < 1:
        raise ValueError("`irfft` requires input tensors with rank >= 1.")
    if any_sym:
        comp_dt = "float32" if out_dt == "bfloat16" else out_dt
        r_f = core.cast(r, comp_dt)
        im_f = core.cast(im, comp_dt)
        in_bins = r_f.shape[-1]
        if fft_length is not None:
            n_val = int(fft_length)
            if n_val <= 0:
                raise ValueError(f"`fft_length` must be > 0, got {n_val}.")
            req_bins = n_val // 2 + 1
            if in_bins is not None:
                if in_bins > req_bins:
                    r_f = r_f[..., :req_bins]
                    im_f = im_f[..., :req_bins]
                elif in_bins < req_bins:
                    pad_spec = [(0, 0)] * (r_f.ndim - 1) + [
                        (0, req_bins - in_bins)
                    ]
                    r_f = numpy_ops.pad(r_f, pad_spec)
                    im_f = numpy_ops.pad(im_f, pad_spec)
            else:
                b_rt = core.shape(r_f)[-1]
                req_c = tracing.constant(req_bins, "int64")
                crop_n = numpy_ops.minimum(b_rt, req_c)
                r_c = r_f[..., :crop_n]
                im_c = im_f[..., :crop_n]
                pad_after = numpy_ops.maximum(
                    tracing.constant(0, "int64"),
                    numpy_ops.subtract(req_c, b_rt),
                )
                pads_t = numpy_ops._shape_tensor(
                    [*([0] * r_f.ndim), *([0] * (r_f.ndim - 1)), pad_after]
                )
                p_shape = (*r_f.shape[:-1], req_bins)
                r_f = tracing.emit(
                    "Pad",
                    [r_c, pads_t, tracing.constant(0.0, comp_dt)],
                    tracing.ONNXKerasTensor(p_shape, comp_dt),
                    mode="constant",
                )
                im_f = tracing.emit(
                    "Pad",
                    [im_c, pads_t, tracing.constant(0.0, comp_dt)],
                    tracing.ONNXKerasTensor(p_shape, comp_dt),
                    mode="constant",
                )
            # Enforce real-valued Hermitian DC (and even-N Nyquist) bins
            # matching np.fft.irfft.
            idx_t = tracing.emit(
                "Range",
                [
                    tracing.constant(0, "int64"),
                    tracing.constant(req_bins, "int64"),
                    tracing.constant(1, "int64"),
                ],
                tracing.ONNXKerasTensor((req_bins,), "int64"),
            )
            zero_mask = numpy_ops.equal(idx_t, tracing.constant(0, "int64"))
            if n_val % 2 == 0:
                zero_mask = numpy_ops.logical_or(
                    zero_mask,
                    numpy_ops.equal(
                        idx_t, tracing.constant(req_bins - 1, "int64")
                    ),
                )
            im_f = numpy_ops.where(zero_mask, numpy_ops.zeros_like(im_f), im_f)
            dft_len = tracing.constant(n_val, "int64")
            out_n = n_val
        elif in_bins is not None:
            if in_bins < 2:
                raise ValueError(
                    "Invalid input shape for `irfft`: last axis must have "
                    f"size >= 2 when `fft_length` is None, got {r.shape}."
                )
            n_val = 2 * (in_bins - 1)
            idx_t = np.arange(in_bins, dtype="int64")
            zero_mask = (idx_t == 0) | (idx_t == in_bins - 1)
            im_f = numpy_ops.where(zero_mask, numpy_ops.zeros_like(im_f), im_f)
            dft_len = tracing.constant(n_val, "int64")
            out_n = n_val
        else:
            b_rt = core.shape(r_f)[-1]
            dft_len = numpy_ops.multiply(
                tracing.constant(2, "int64"),
                numpy_ops.subtract(b_rt, tracing.constant(1, "int64")),
            )
            idx_t = tracing.emit(
                "Range",
                [
                    tracing.constant(0, "int64"),
                    b_rt,
                    tracing.constant(1, "int64"),
                ],
                tracing.ONNXKerasTensor((None,), "int64"),
            )
            zero_mask = numpy_ops.logical_or(
                numpy_ops.equal(idx_t, tracing.constant(0, "int64")),
                numpy_ops.equal(
                    idx_t,
                    numpy_ops.subtract(b_rt, tracing.constant(1, "int64")),
                ),
            )
            im_f = numpy_ops.where(zero_mask, numpy_ops.zeros_like(im_f), im_f)
            out_n = None

        ri = numpy_ops.stack([r_f, im_f], axis=-1)
        out_base = (*r.shape[:-1], out_n)
        y = tracing.emit(
            "DFT",
            [ri, dft_len],
            tracing.ONNXKerasTensor((*out_base, 1), comp_dt),
            axis=r.ndim - 1,
            inverse=1,
            onesided=1,
        )
        res = tracing.emit(
            "Squeeze",
            [y, tracing.constant([-1], "int64")],
            tracing.ONNXKerasTensor(out_base, comp_dt),
        )
        return res if comp_dt == out_dt else core.cast(res, out_dt)

    work_dt = np.float64 if out_dt == "float64" else np.float32
    out = np.fft.irfft(
        r.astype(work_dt) + 1j * im.astype(work_dt),
        n=fft_length,
        axis=-1,
        norm="backward",
    )
    return out.astype(tracing.to_numpy_dtype(out_dt))


def _build_stft_window(window, sequence_length, fft_length, dtype):
    import scipy.signal

    l_pad = (fft_length - sequence_length) // 2
    r_pad = fft_length - sequence_length - l_pad
    np_dt = np.float64 if dtype == "float64" else np.float32
    if window is None:
        return np.ones((fft_length,), dtype=np_dt)
    if isinstance(window, str):
        if window not in ("hann", "hamming"):
            raise ValueError(
                "If a string is passed to `window`, it must be one of "
                f'`"hann"`, `"hamming"`. Received: window={window}'
            )
        win_1d = scipy.signal.get_window(window, sequence_length).astype(np_dt)
        return np.pad(win_1d, [(l_pad, r_pad)])
    if tracing.is_symbolic(window):
        w_f = core.cast(window, "float64" if dtype == "float64" else "float32")
        if w_f.ndim != 1 or (
            w_f.shape[0] is not None and w_f.shape[0] != sequence_length
        ):
            raise ValueError(
                "The shape of `window` must be equal to [sequence_length]. "
                f"Received: window shape={w_f.shape}"
            )
        return numpy_ops.pad(w_f, [(l_pad, r_pad)]) if (l_pad or r_pad) else w_f
    win_arr = core.convert_to_tensor(window).astype(np_dt)
    if win_arr.ndim != 1 or win_arr.shape[0] != sequence_length:
        raise ValueError(
            "The shape of `window` must be equal to [sequence_length]. "
            f"Received: window shape={win_arr.shape}"
        )
    return np.pad(win_arr, [(l_pad, r_pad)])


def stft(
    x, sequence_length, sequence_stride, fft_length, window="hann", center=True
):
    seq_len = int(sequence_length)
    stride = int(sequence_stride)
    n_fft = int(fft_length)
    if stride <= 0:
        raise ValueError(
            f"`sequence_stride` must be a positive integer, got {stride}."
        )
    if n_fft < seq_len:
        raise ValueError(
            "`fft_length` must equal or larger than `sequence_length`. "
            f"Received: sequence_length={seq_len}, fft_length={n_fft}"
        )

    is_sym = tracing.any_symbolic(x, window)
    x_t = x if tracing.is_symbolic(x) else core.convert_to_tensor(x)
    orig_dt = standardize_dtype(x_t.dtype)
    if orig_dt not in ("float16", "bfloat16", "float32", "float64"):
        raise TypeError(
            "Invalid input type for `stft`: expected `float32` or `float64` "
            f"(or `float16`/`bfloat16`), received {orig_dt}."
        )

    comp_dt = "float64" if orig_dt == "float64" else "float32"
    win = _build_stft_window(window, seq_len, n_fft, comp_dt)

    if is_sym:
        sig = core.cast(x_t, comp_dt)
        if center:
            pad_w = [(0, 0)] * (sig.ndim - 1) + [(n_fft // 2, n_fft // 2)]
            sig = numpy_ops.pad(sig, pad_w, mode="reflect")
        frames = extract_sequences(sig, n_fft, stride)
        windowed = numpy_ops.multiply(
            frames,
            win if tracing.is_symbolic(win) else tracing.constant(win, comp_dt),
        )
        r_out, i_out = rfft(windowed, fft_length=n_fft)
        if comp_dt != orig_dt:
            r_out = core.cast(r_out, orig_dt)
            i_out = core.cast(i_out, orig_dt)
        return r_out, i_out

    import scipy.signal

    np_work = np.float64 if orig_dt == "float64" else np.float32
    sig = np.asarray(x_t, dtype=np_work)
    win_np = np.asarray(win, dtype=np_work)
    if center:
        pad_w = [(0, 0)] * (sig.ndim - 1) + [(n_fft // 2, n_fft // 2)]
        sig = np.pad(sig, pad_w, mode="reflect")
    zxx = scipy.signal.stft(
        sig,
        fs=1.0,
        window=win_np,
        nperseg=n_fft,
        noverlap=n_fft - stride,
        nfft=n_fft,
        boundary=None,
        padded=False,
    )[-1]
    zxx = zxx * win_np.sum()
    zxx = np.swapaxes(zxx, -2, -1)
    np_dt = tracing.to_numpy_dtype(orig_dt)
    return np.real(zxx).astype(np_dt), np.imag(zxx).astype(np_dt)


def _overlap_add_symbolic(frames_3d, fft_len, stride, comp_dt):
    b_static, m_static, _ = frames_3d.shape
    b_rt = b_static if b_static is not None else core.shape(frames_3d)[0]
    m_rt = m_static if m_static is not None else core.shape(frames_3d)[1]
    out_len_static = (
        None if m_static is None else stride * (m_static - 1) + fft_len
    )
    out_len_rt = (
        out_len_static
        if out_len_static is not None
        else numpy_ops.add(
            numpy_ops.multiply(
                tracing.constant(stride, "int64"),
                numpy_ops.subtract(m_rt, tracing.constant(1, "int64")),
            ),
            tracing.constant(fft_len, "int64"),
        )
    )
    nstep = 1 + (fft_len - 1) // stride
    pad_seg = nstep * stride
    cur = frames_3d
    if pad_seg > fft_len:
        cur = numpy_ops.pad(cur, [(0, 0), (0, 0), (0, pad_seg - fft_len)])
    x4 = numpy_ops.reshape(cur, (b_rt, m_rt, nstep, stride))
    x4t = numpy_ops.transpose(x4, (0, 2, 1, 3))
    pads_8 = tracing.constant(
        np.array([0, 0, 0, 0, 0, 0, nstep, 0], dtype=np.int64), "int64"
    )
    padded_m = None if m_static is None else m_static + nstep
    x4p = tracing.emit(
        "Pad",
        [x4t, pads_8, tracing.constant(0.0, comp_dt)],
        tracing.ONNXKerasTensor((b_static, nstep, padded_m, stride), comp_dt),
        mode="constant",
    )
    x_flat = numpy_ops.reshape(x4p, (b_rt, -1))
    if m_static is not None:
        fold_blocks = m_static + nstep - 1
        x_trim = x_flat[:, : (nstep * fold_blocks * stride)]
        x_fold = numpy_ops.reshape(x_trim, (b_rt, nstep, fold_blocks * stride))
        summed = numpy_ops.sum(x_fold, axis=1)[:, :out_len_static]
        summed.shape = (b_static, out_len_static)
        return summed, out_len_static, out_len_rt

    fold_blocks_rt = numpy_ops.add(m_rt, tracing.constant(nstep - 1, "int64"))
    fold_w_rt = numpy_ops.multiply(
        fold_blocks_rt, tracing.constant(stride, "int64")
    )
    limit_rt = numpy_ops.multiply(tracing.constant(nstep, "int64"), fold_w_rt)
    x_trim = x_flat[:, :limit_rt]
    x_fold = numpy_ops.reshape(x_trim, (b_rt, nstep, fold_w_rt))
    summed = numpy_ops.sum(x_fold, axis=1)[:, :out_len_rt]
    summed.shape = (b_static, None)
    return summed, None, out_len_rt


def _inverse_stft_window_np(win_1d, n_fft, stride):
    overlaps = 1 + (n_fft - 1) // stride
    pad_len = overlaps * stride - n_fft
    denom = np.square(win_1d)
    if pad_len > 0:
        denom = np.pad(denom, [(0, pad_len)])
    denom = np.reshape(denom, (overlaps, stride)).sum(axis=0, keepdims=True)
    denom = np.tile(denom, (overlaps, 1)).reshape(overlaps * stride)[:n_fft]
    valid = denom > 1e-12
    return np.where(valid, win_1d / np.where(valid, denom, 1.0), 0.0)


def _overlap_add_np(frames, stride):
    import math as py_math

    batch_shape = frames.shape[:-2]
    num_seq, seq_len = frames.shape[-2], frames.shape[-1]
    flat_b = py_math.prod(batch_shape) if batch_shape else 1
    x = np.reshape(frames, (flat_b, num_seq, seq_len))
    out_size = stride * (num_seq - 1) + seq_len
    nstep = 1 + (seq_len - 1) // stride
    pad_seg = nstep * stride
    if pad_seg > seq_len:
        x = np.pad(x, ((0, 0), (0, 0), (0, pad_seg - seq_len)))
    x = np.reshape(x, (flat_b, num_seq, nstep, stride)).transpose((0, 2, 1, 3))
    x = np.pad(x, ((0, 0), (0, 0), (0, nstep), (0, 0)))
    fold_blocks = num_seq + nstep - 1
    x = np.reshape(x, (flat_b, -1))[:, : (nstep * fold_blocks * stride)]
    x = np.reshape(x, (flat_b, nstep, fold_blocks * stride))
    x = np.sum(x, axis=1)[:, :out_size]
    return np.reshape(x, (*batch_shape, out_size))


def istft(
    x,
    sequence_length,
    sequence_stride,
    fft_length,
    length=None,
    window="hann",
    center=True,
):
    seq_len = int(sequence_length)
    stride = int(sequence_stride)
    n_fft = int(fft_length)
    if stride <= 0:
        raise ValueError(
            f"`sequence_stride` must be a positive integer, got {stride}."
        )
    if n_fft < seq_len:
        raise ValueError(
            "`fft_length` must equal or larger than `sequence_length`. "
            f"Received: sequence_length={seq_len}, fft_length={n_fft}"
        )
    r, im, out_dt, any_sym = _unpack_complex_pair(x)
    if r.ndim < 2:
        raise ValueError(
            f"Input to `istft` must have rank >= 2, got {r.shape}."
        )
    any_sym = any_sym or tracing.is_symbolic(window)
    comp_dt = "float64" if out_dt == "float64" else "float32"
    win = (
        _build_stft_window(window, seq_len, n_fft, comp_dt)
        if window is not None
        else None
    )

    if any_sym:
        frames = irfft(
            (core.cast(r, comp_dt), core.cast(im, comp_dt)), fft_length=n_fft
        )
        if window is None:
            w_frames = frames
        elif tracing.is_symbolic(win):
            overlaps = 1 + (n_fft - 1) // stride
            pad_len = overlaps * stride - n_fft
            win_sq = numpy_ops.multiply(win, win)
            if pad_len > 0:
                win_sq = numpy_ops.pad(win_sq, [(0, pad_len)])
            den_2 = numpy_ops.sum(
                numpy_ops.reshape(win_sq, (overlaps, stride)),
                axis=0,
                keepdims=True,
            )
            den_1d = numpy_ops.reshape(
                numpy_ops.broadcast_to(den_2, (overlaps, stride)),
                (overlaps * stride,),
            )[:n_fft]
            gt = numpy_ops.greater(den_1d, tracing.constant(1e-12, comp_dt))
            inv_win = numpy_ops.where(
                gt,
                numpy_ops.divide(
                    win,
                    numpy_ops.where(gt, den_1d, tracing.constant(1.0, comp_dt)),
                ),
                tracing.constant(0.0, comp_dt),
            )
            w_frames = numpy_ops.multiply(frames, inv_win)
        else:
            inv_win_np = _inverse_stft_window_np(win, n_fft, stride)
            w_frames = numpy_ops.multiply(
                frames, tracing.constant(inv_win_np, comp_dt)
            )
        batch_shape = r.shape[:-2]
        rt_batch = [
            r.shape[i] if r.shape[i] is not None else core.shape(r)[i]
            for i in range(r.ndim - 2)
        ]
        m_static = r.shape[-2]
        m_rt = m_static if m_static is not None else core.shape(r)[-2]
        w_3d = numpy_ops.reshape(w_frames, (-1, m_rt, n_fft))
        rec_2d, out_len_static, out_len_rt = _overlap_add_symbolic(
            w_3d, n_fft, stride, comp_dt
        )
        start = 0 if not center else n_fft // 2
        if length is not None:
            req_len = int(length)
            end_target = start + req_len
            if out_len_static is not None:
                if end_target > out_len_static:
                    rec_2d = numpy_ops.pad(
                        rec_2d, [(0, 0), (0, end_target - out_len_static)]
                    )
                trimmed_2d = rec_2d[:, start:end_target]
            else:
                pad_extra = numpy_ops.maximum(
                    tracing.constant(0, "int64"),
                    numpy_ops.subtract(
                        tracing.constant(end_target, "int64"), out_len_rt
                    ),
                )
                pads_4 = numpy_ops._shape_tensor([0, 0, 0, pad_extra])
                rec_pad = tracing.emit(
                    "Pad",
                    [rec_2d, pads_4, tracing.constant(0.0, comp_dt)],
                    tracing.ONNXKerasTensor((rec_2d.shape[0], None), comp_dt),
                    mode="constant",
                )
                trimmed_2d = rec_pad[:, start:end_target]
            final_len_static = req_len
            final_len_rt = req_len
        elif center:
            if out_len_static is not None:
                end_s = out_len_static - (n_fft // 2)
                trimmed_2d = rec_2d[:, start:end_s]
                final_len_static = end_s - start
                final_len_rt = final_len_static
            else:
                end_rt = numpy_ops.subtract(
                    out_len_rt, tracing.constant(n_fft // 2, "int64")
                )
                trimmed_2d = rec_2d[:, start:end_rt]
                final_len_static = None
                final_len_rt = numpy_ops.subtract(
                    end_rt, tracing.constant(start, "int64")
                )
        else:
            trimmed_2d = rec_2d
            final_len_static = out_len_static
            final_len_rt = out_len_rt

        res = (
            numpy_ops.reshape(trimmed_2d, (*rt_batch, final_len_rt))
            if len(batch_shape) != 1
            else trimmed_2d
        )
        res.shape = (*batch_shape, final_len_static)
        return res if comp_dt == out_dt else core.cast(res, out_dt)

    work_dt = np.float64 if out_dt == "float64" else np.float32
    c_in = r.astype(work_dt) + 1j * im.astype(work_dt)
    frames_np = np.fft.irfft(c_in, n=n_fft, axis=-1, norm="backward").astype(
        work_dt
    )
    if win is not None:
        inv_win_np = _inverse_stft_window_np(win, n_fft, stride).astype(work_dt)
        frames_np = frames_np * inv_win_np
    rec = _overlap_add_np(frames_np, stride)
    expected_len = n_fft + stride * (c_in.shape[-2] - 1)
    start = 0 if not center else n_fft // 2
    if length is not None:
        end = start + int(length)
        if end > rec.shape[-1]:
            pad_w = [(0, 0)] * (rec.ndim - 1) + [(0, end - rec.shape[-1])]
            rec = np.pad(rec, pad_w)
    elif center:
        end = expected_len - (n_fft // 2)
    else:
        end = expected_len
    return rec[..., start:end].astype(tracing.to_numpy_dtype(out_dt))


def erfc(x):
    if tracing.is_symbolic(x):
        dt = numpy_ops._promote(x, force_float=True)
        x_f = core.cast(x, dt)
        return numpy_ops.subtract(tracing.constant(1.0, dt), erf(x_f))
    arr = numpy_ops._as_eager_tensor(x)
    dt = numpy_ops._promote(arr, force_float=True)
    work_dt = (
        np.float32
        if dt in ("float16", "bfloat16")
        else tracing.to_numpy_dtype(dt)
    )
    return scipy.special.erfc(arr.astype(work_dt)).astype(
        tracing.to_numpy_dtype(dt)
    )


def erfinv(x):
    import math as py_math

    if tracing.is_symbolic(x):
        dt = numpy_ops._promote(x, force_float=True)
        comp_dt = "float32" if dt in ("float16", "bfloat16") else dt
        if comp_dt == "float64":
            raise NotImplementedError(
                "Symbolic `erfinv` does not support float64 because ONNX `Erf` "
                "lacks float64 support."
            )
        x_f = core.cast(x, comp_dt)
        max_one = float(np.nextafter(np.float32(1.0), np.float32(0.0)))
        safe_x = numpy_ops.clip(x_f, -max_one, max_one)
        a = 0.147
        one_c = tracing.constant(1.0, comp_dt)
        ln_term = numpy_ops.add(
            numpy_ops.log(numpy_ops.subtract(one_c, safe_x)),
            numpy_ops.log(numpy_ops.add(one_c, safe_x)),
        )
        part = numpy_ops.add(
            2.0 / (py_math.pi * a), numpy_ops.multiply(ln_term, 0.5)
        )
        y = numpy_ops.multiply(
            numpy_ops.sign(safe_x),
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
        two_over_sqrt_pi = 2.0 / py_math.sqrt(py_math.pi)
        for _ in range(3):
            err = numpy_ops.subtract(erf(y), safe_x)
            deriv = numpy_ops.multiply(
                two_over_sqrt_pi,
                numpy_ops.exp(numpy_ops.negative(numpy_ops.multiply(y, y))),
            )
            y = numpy_ops.subtract(y, numpy_ops.divide(err, deriv))
        y = numpy_ops.where(
            numpy_ops.equal(x_f, 1.0), tracing.constant(np.inf, comp_dt), y
        )
        y = numpy_ops.where(
            numpy_ops.equal(x_f, -1.0), tracing.constant(-np.inf, comp_dt), y
        )
        y = numpy_ops.where(
            numpy_ops.greater(numpy_ops.abs(x_f), 1.0),
            tracing.constant(np.nan, comp_dt),
            y,
        )
        return y if comp_dt == dt else core.cast(y, dt)

    arr = numpy_ops._as_eager_tensor(x)
    dt = numpy_ops._promote(arr, force_float=True)
    work_dt = (
        np.float32
        if dt in ("float16", "bfloat16")
        else tracing.to_numpy_dtype(dt)
    )
    return scipy.special.erfinv(arr.astype(work_dt)).astype(
        tracing.to_numpy_dtype(dt)
    )


def logdet(x):
    from keras_onnxruntime.src.ops import linalg as linalg_ops

    return linalg_ops.slogdet(x)[1]


def gammainc(x1, x2):
    if tracing.any_symbolic(x1, x2):
        raise NotImplementedError(
            "Symbolic `gammainc` is not implemented for the onnxruntime "
            "backend."
        )
    dt = numpy_ops._promote(x1, x2, force_float=True)
    a1 = core.convert_to_tensor(x1)
    a2 = core.convert_to_tensor(x2)
    work_dt = (
        np.float32
        if dt in ("float16", "bfloat16")
        else tracing.to_numpy_dtype(dt)
    )
    return scipy.special.gammainc(
        a1.astype(work_dt), a2.astype(work_dt)
    ).astype(tracing.to_numpy_dtype(dt))
