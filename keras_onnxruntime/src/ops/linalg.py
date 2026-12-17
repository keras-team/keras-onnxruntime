import numpy as np
import scipy.linalg as sl

from keras.src.backend.common import dtypes
from keras.src.backend.common import standardize_dtype
from keras.src.backend.common.backend_utils import standardize_axis_for_numpy
from keras_onnxruntime.src.compiler import tracing
from keras_onnxruntime.src.ops import core
from keras_onnxruntime.src.ops import numpy as numpy_ops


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
        is_vec = (
            (axis is None and x.ndim == 1)
            or isinstance(axis, (int, np.integer))
            or (isinstance(axis, (tuple, list)) and len(axis) == 1)
        )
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


def slogdet(x):
    if tracing.is_symbolic(x):
        if x.ndim < 2:
            raise ValueError(
                f"`slogdet` requires at least 2D input, got shape {x.shape}."
            )
        m_dim, n_dim = x.shape[-2], x.shape[-1]
        if m_dim is not None and n_dim is not None and m_dim != n_dim:
            raise ValueError(
                "Last 2 dimensions of `slogdet` input must be square, got "
                f"{x.shape}."
            )
        out_dt = numpy_ops._promote(x, force_float=True)
        comp_dt = "float64" if out_dt == "float64" else "float32"
        x_f = core.cast(x, comp_dt)
        batch_shape = x.shape[:-2]
        rt_batch = [
            x.shape[i] if x.shape[i] is not None else core.shape(x_f)[i]
            for i in range(x.ndim - 2)
        ]
        n_static = n_dim if n_dim is not None else m_dim
        if n_static is None:
            if comp_dt != "float32":
                raise NotImplementedError(
                    "Symbolic `slogdet` with dynamic matrix dimension "
                    "requires float32."
                )
            d_val = tracing.emit(
                "Det",
                [x_f],
                tracing.ONNXKerasTensor(batch_shape, "float32"),
            )
            s_out = numpy_ops.sign(d_val)
            abs_d = numpy_ops.abs(d_val)
            pos = numpy_ops.greater(abs_d, tracing.constant(0.0, "float32"))
            lad_out = numpy_ops.where(
                pos,
                numpy_ops.log(
                    numpy_ops.where(
                        pos, abs_d, tracing.constant(1.0, "float32")
                    )
                ),
                tracing.constant(-np.inf, "float32"),
            )
            if out_dt != "float32":
                s_out = core.cast(s_out, out_dt)
                lad_out = core.cast(lad_out, out_dt)
            return s_out, lad_out

        if n_static == 0:
            s_z = numpy_ops.ones(rt_batch, dtype=out_dt)
            l_z = numpy_ops.zeros(rt_batch, dtype=out_dt)
            return s_z, l_z

        mat = numpy_ops.reshape(x_f, (-1, n_static, n_static))
        b_flat_s = mat.shape[0]
        b_flat_rt = b_flat_s if b_flat_s is not None else core.shape(mat)[0]
        sign_acc = numpy_ops.ones((b_flat_rt,), dtype=comp_dt)
        log_acc = numpy_ops.zeros((b_flat_rt,), dtype=comp_dt)
        row_idx = tracing.constant(
            np.arange(n_static, dtype="int64").reshape(1, n_static, 1), "int64"
        )
        neg_one_c = tracing.constant(-1.0, comp_dt)
        zero_c = tracing.constant(0.0, comp_dt)
        one_c = tracing.constant(1.0, comp_dt)
        ninf_c = tracing.constant(-np.inf, comp_dt)

        for k in range(n_static):
            col_k = mat[:, :, k]
            valid_rows = tracing.constant(
                (np.arange(n_static) >= k).reshape(1, n_static), "bool"
            )
            masked_abs = numpy_ops.where(
                valid_rows, numpy_ops.abs(col_k), neg_one_c
            )
            piv_i = tracing.as_input(
                numpy_ops.argmax(masked_abs, axis=1, keepdims=True), "int64"
            )
            piv_1d = numpy_ops.squeeze(piv_i, axis=1)
            k_c = tracing.constant(k, "int64")
            swapped = numpy_ops.not_equal(piv_1d, k_c)
            sign_acc = numpy_ops.where(
                swapped, numpy_ops.negative(sign_acc), sign_acc
            )
            piv_3d = numpy_ops.expand_dims(piv_i, -1)
            row_k = mat[:, k : k + 1, :]
            row_piv = tracing.emit(
                "GatherND",
                [mat, tracing.as_input(piv_3d, "int64")],
                tracing.ONNXKerasTensor((b_flat_s, 1, n_static), comp_dt),
                batch_dims=1,
            )
            mat = numpy_ops.where(
                numpy_ops.equal(row_idx, k_c),
                row_piv,
                numpy_ops.where(numpy_ops.equal(row_idx, piv_3d), row_k, mat),
            )
            diag_k = mat[:, k, k]
            sign_acc = numpy_ops.multiply(sign_acc, numpy_ops.sign(diag_k))
            abs_d = numpy_ops.abs(diag_k)
            pos_d = numpy_ops.greater(abs_d, zero_c)
            log_acc = numpy_ops.add(
                log_acc,
                numpy_ops.where(
                    pos_d,
                    numpy_ops.log(numpy_ops.where(pos_d, abs_d, one_c)),
                    ninf_c,
                ),
            )
            if k + 1 < n_static:
                piv_row = mat[:, k : k + 1, :]
                piv_elem = piv_row[:, :, k : k + 1]
                safe_piv = numpy_ops.where(
                    numpy_ops.greater(numpy_ops.abs(piv_elem), zero_c),
                    piv_elem,
                    one_c,
                )
                below_mask = tracing.constant(
                    (np.arange(n_static) > k).reshape(1, n_static, 1), "bool"
                )
                factor = numpy_ops.where(
                    below_mask,
                    numpy_ops.divide(mat[:, :, k : k + 1], safe_piv),
                    zero_c,
                )
                mat = numpy_ops.subtract(
                    mat, numpy_ops.multiply(factor, piv_row)
                )

        s_res = (
            numpy_ops.reshape(sign_acc, rt_batch)
            if len(batch_shape) != 1
            else sign_acc
        )
        l_res = (
            numpy_ops.reshape(log_acc, rt_batch)
            if len(batch_shape) != 1
            else log_acc
        )
        s_res.shape = batch_shape
        l_res.shape = batch_shape
        if comp_dt != out_dt:
            s_res = core.cast(s_res, out_dt)
            l_res = core.cast(l_res, out_dt)
        return s_res, l_res

    arr = core.convert_to_tensor(x)
    dt = numpy_ops._promote(arr, force_float=True)
    work_dt = np.float64 if dt == "float64" else np.float32
    sign, logabsdet = np.linalg.slogdet(arr.astype(work_dt))
    np_dt = tracing.to_numpy_dtype(dt)
    return sign.astype(np_dt), logabsdet.astype(np_dt)


def jvp(fun, primals, tangents, has_aux=False):
    raise NotImplementedError(
        "`linalg.jvp` is not supported by the onnxruntime backend."
    )
