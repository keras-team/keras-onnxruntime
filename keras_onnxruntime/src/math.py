import numpy as np
import scipy.special

from keras.src.backend.common import standardize_dtype

from . import core
from . import numpy as numpy_ops
from .compiler import tensor as tracing


def top_k(x, k, sorted=True, is_stable=True):
    if tracing.any_symbolic(x, k):
        x_t = x if tracing.is_symbolic(x) else np.asarray(x)
        k_val = None if tracing.is_symbolic(k) else int(k)
        if k_val is not None and k_val < 0:
            raise ValueError(f"`k` must be non-negative, got {k_val}.")
        if x_t.ndim == 0:
            raise ValueError("`top_k` requires an input tensor with rank >= 1.")
        if k_val is not None and x_t.shape[-1] is not None and k_val > x_t.shape[-1]:
            raise ValueError(
                f"`k` ({k_val}) cannot exceed last dimension ({x_t.shape[-1]})."
            )
        out_shape = list(x_t.shape)
        out_shape[-1] = k_val
        val_spec = tracing.ONNXKerasTensor(out_shape, x_t.dtype)
        idx_i64_spec = tracing.ONNXKerasTensor(out_shape, "int64")
        k_1d = numpy_ops.reshape(tracing.as_input(k, "int64"), (1,))
        values, indices_i64 = tracing.emit_multi(
            "TopK",
            [x_t, k_1d],
            [val_spec, idx_i64_spec],
            axis=-1,
            largest=1,
            sorted=int(sorted),
        )
        return values, core.cast(indices_i64, "int32")

    arr = np.asarray(x)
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
    rev_indices = np.argsort(np.flip(arr, axis=-1), axis=-1, kind="stable")[..., ::-1]
    orig_indices = arr.shape[-1] - 1 - rev_indices
    values = np.take_along_axis(arr, orig_indices, axis=-1)
    return values[..., :k], orig_indices[..., :k].astype("int32")


def rsqrt(x):
    if tracing.is_symbolic(x):
        spec = tracing.keras_spec("math", "Rsqrt", x)
        root = tracing.emit("Sqrt", [tracing.as_input(x, spec.dtype)], spec)
        return tracing.emit("Reciprocal", [root], spec)
    arr = numpy_ops._as_eager_tensor(x)
    dt = standardize_dtype(arr.dtype)
    if dt not in ("bfloat16", "float16", "float32", "float64"):
        raise NotImplementedError(
            f"The ONNX `Sqrt` op does not support {dt} inputs, so "
            "this operation is not implemented yet for that dtype in the "
            "onnxruntime backend."
        )
    work = arr.astype(np.float32) if dt == "bfloat16" else arr
    return np.reciprocal(np.sqrt(work)).astype(tracing.to_numpy_dtype(dt))


def erf(x):
    if tracing.is_symbolic(x):
        spec = tracing.keras_spec("math", "Erf", x)
        return tracing.emit("Erf", [tracing.as_input(x, spec.dtype)], spec)
    arr = numpy_ops._as_eager_tensor(x)
    dt = standardize_dtype(arr.dtype)
    if dt not in ("bfloat16", "float16", "float32"):
        raise NotImplementedError(
            f"The ONNX `Erf` op does not support {dt} inputs, so "
            "this operation is not implemented yet for that dtype in the "
            "onnxruntime backend."
        )
    work = arr.astype(np.float32) if dt in ("bfloat16", "float16") else arr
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
            arr.astype(exec_dt), axis=numpy_ops._np_axis(axis), keepdims=keepdims
        ),
        dtype=tracing.to_numpy_dtype(dt),
    )


__getattr__ = core.make_unimplemented_getattr("math")
