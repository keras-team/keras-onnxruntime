import numpy as np
import scipy.linalg as sl
from keras.src.backend.common import dtypes
from keras.src.backend.common import standardize_dtype
from keras.src.backend.common.backend_utils import standardize_axis_for_numpy

from . import core
from . import numpy as numpy_ops
from .compiler import tensor as tracing
from .core import make_unimplemented_getattr


def _require_eager(op_name, *xs):
    if tracing.any_symbolic(*xs):
        raise NotImplementedError(
            f"Symbolic tracing of `linalg.{op_name}` is not implemented for "
            "the onnxruntime backend."
        )


def cholesky(a, upper=False):
    _require_eager("cholesky", a)
    a = core.convert_to_tensor(a)
    if upper:
        return np.swapaxes(
            np.linalg.cholesky(np.swapaxes(a, -1, -2)).conj(), -1, -2
        )
    return np.linalg.cholesky(a)


def cholesky_inverse(a, upper=False):
    _require_eager("cholesky_inverse", a)
    a = core.convert_to_tensor(a)
    identity = np.broadcast_to(
        np.eye(a.shape[-1], dtype=a.dtype), a.shape
    ).copy()
    inv_chol = solve_triangular(a, identity, lower=not upper)
    inv_chol_t = np.swapaxes(inv_chol, -1, -2)
    if upper:
        return np.matmul(inv_chol, inv_chol_t)
    return np.matmul(inv_chol_t, inv_chol)


def det(a):
    _require_eager("det", a)
    return np.linalg.det(core.convert_to_tensor(a))


def eig(a):
    raise NotImplementedError(
        "`linalg.eig` requires complex dtypes, which are not supported by the "
        "onnxruntime backend."
    )


def eigh(a):
    _require_eager("eigh", a)
    return np.linalg.eigh(core.convert_to_tensor(a))


def inv(a):
    _require_eager("inv", a)
    return np.linalg.inv(core.convert_to_tensor(a))


def lu_factor(a):
    _require_eager("lu_factor", a)
    a = core.convert_to_tensor(a)
    if a.ndim == 2:
        lu, piv = sl.lu_factor(a)
        return lu, piv.astype("int32")
    m, n = a.shape[-2:]
    sig = f"(m,n)->(m,n),({'m' if m <= n else 'n'})"
    lu, piv = np.vectorize(sl.lu_factor, signature=sig)(a)
    return lu, piv.astype("int32")


def norm(x, ord=None, axis=None, keepdims=False):
    if tracing.is_symbolic(x):
        dt = standardize_dtype(x.dtype)
        if "int" in dt or dt == "bool":
            dt = dtypes.result_type(dt, "float32")
        x_f = core.cast(x, dt)
        is_vec = (axis is None and x.ndim == 1) or isinstance(
            axis, (int, np.integer)
        ) or (isinstance(axis, (tuple, list)) and len(axis) == 1)
        if ord is None or (ord == 2 and is_vec) or ord == "fro":
            return numpy_ops.sqrt(
                numpy_ops.sum(
                    numpy_ops.square(x_f), axis=axis, keepdims=keepdims
                )
            )
        if is_vec and ord == 1:
            return numpy_ops.sum(
                numpy_ops.abs(x_f), axis=axis, keepdims=keepdims
            )
        if is_vec and ord == np.inf:
            return numpy_ops.max(
                numpy_ops.abs(x_f), axis=axis, keepdims=keepdims
            )
        if is_vec and ord == -np.inf:
            return numpy_ops.min(
                numpy_ops.abs(x_f), axis=axis, keepdims=keepdims
            )
        if is_vec and isinstance(ord, (int, float)) and ord != 0:
            p = float(ord)
            return numpy_ops.power(
                numpy_ops.sum(
                    numpy_ops.power(numpy_ops.abs(x_f), p),
                    axis=axis,
                    keepdims=keepdims,
                ),
                1.0 / p,
            )
        raise NotImplementedError(
            f"Symbolic `linalg.norm` with ord={ord!r} and axis={axis!r} is "
            "not implemented for the onnxruntime backend."
        )
    x = core.convert_to_tensor(x)
    axis = standardize_axis_for_numpy(axis)
    dt = standardize_dtype(x.dtype)
    if "int" in dt or dt == "bool":
        dt = dtypes.result_type(x.dtype, "float32")
    return np.linalg.norm(x, ord=ord, axis=axis, keepdims=keepdims).astype(dt)


def qr(x, mode="reduced"):
    _require_eager("qr", x)
    if mode not in {"reduced", "complete"}:
        raise ValueError(
            "`mode` argument value not supported. "
            f"Expected one of {{'reduced', 'complete'}}. Received: mode={mode}"
        )
    return np.linalg.qr(core.convert_to_tensor(x), mode=mode)


def solve(a, b):
    _require_eager("solve", a, b)
    a = core.convert_to_tensor(a)
    b = core.convert_to_tensor(b)
    if b.ndim == a.ndim - 1:
        return np.linalg.solve(a, np.expand_dims(b, axis=-1)).squeeze(axis=-1)
    return np.linalg.solve(a, b)


def solve_triangular(a, b, lower=False):
    _require_eager("solve_triangular", a, b)
    a = core.convert_to_tensor(a)
    b = core.convert_to_tensor(b)
    if a.ndim == 2:
        return sl.solve_triangular(a, b, lower=lower)
    vec_fn = np.vectorize(
        lambda ma, mb: sl.solve_triangular(ma, mb, lower=lower),
        signature="(n,n),(n,m)->(n,m)",
    )
    if b.ndim == a.ndim - 1:
        return vec_fn(a, np.expand_dims(b, axis=-1)).squeeze(axis=-1)
    return vec_fn(a, b)


def svd(x, full_matrices=True, compute_uv=True):
    _require_eager("svd", x)
    return np.linalg.svd(
        core.convert_to_tensor(x),
        full_matrices=full_matrices,
        compute_uv=compute_uv,
    )


def lstsq(a, b, rcond=None):
    _require_eager("lstsq", a, b)
    a = core.convert_to_tensor(a)
    b = core.convert_to_tensor(b)
    return np.linalg.lstsq(a, b, rcond=rcond)[0]


def matrix_rank(x, tol=None):
    _require_eager("matrix_rank", x)
    x = core.convert_to_tensor(x)
    if x.ndim < 2:
        raise ValueError(
            "Expected input to have rank >= 2. "
            f"Received input with shape {x.shape}."
        )
    return np.linalg.matrix_rank(x, tol=tol).astype("int32")


def matrix_power(a, n):
    n = int(n)
    if tracing.is_symbolic(a):
        if n < 0:
            raise NotImplementedError(
                "Negative `n` in symbolic `linalg.matrix_power` is not "
                "implemented for the onnxruntime backend."
            )
        if n == 0:
            d = a.shape[-1]
            if d is None:
                raise NotImplementedError(
                    "Symbolic `matrix_power(a, 0)` requires static matrix size."
                )
            eye = tracing.constant(np.eye(d, dtype=a.dtype), a.dtype)
            return numpy_ops.broadcast_to(eye, core.shape(a))
        result = a
        base = a
        exp = n - 1
        while exp > 0:
            if exp & 1:
                result = numpy_ops.matmul(result, base)
            exp >>= 1
            if exp > 0:
                base = numpy_ops.matmul(base, base)
        return result
    return np.linalg.matrix_power(core.convert_to_tensor(a), n)


def pinv(x, rcond=None):
    _require_eager("pinv", x)
    return np.linalg.pinv(core.convert_to_tensor(x), rcond=rcond)


def jvp(fun, primals, tangents, has_aux=False):
    raise NotImplementedError(
        "`linalg.jvp` is not supported by the onnxruntime backend."
    )


__getattr__ = make_unimplemented_getattr("linalg")
