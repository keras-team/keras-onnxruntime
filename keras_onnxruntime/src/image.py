import numpy as np
from keras.src import backend
from keras.src.backend.common import dtypes
from keras.src.backend.common import is_int_dtype
from keras.src.backend.common import standardize_dtype

from . import core
from . import numpy as numpy_ops
from .compiler import build_session
from .compiler import placeholder
from .compiler import run_session
from .compiler import tensor as tracing
from .core import make_unimplemented_getattr


def rgb_to_grayscale(images, data_format=None):
    data_format = backend.standardize_data_format(data_format)
    channels_axis = -1 if data_format == "channels_last" else -3
    is_sym = tracing.is_symbolic(images)
    img = images if is_sym else core.convert_to_tensor(images)
    if len(img.shape) not in (3, 4):
        raise ValueError(
            "Invalid images rank: expected rank 3 (single image) "
            f"or rank 4 (batch of images). Received input with shape: "
            f"images.shape={img.shape}"
        )
    c = img.shape[channels_axis]
    if c not in (1, 3):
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


def _resize_symbolic(images, size, interpolation, data_format):
    target_h, target_w = int(size[0]), int(size[1])
    was_3d = images.ndim == 3
    x = numpy_ops.expand_dims(images, 0) if was_3d else images
    if data_format == "channels_last":
        x = numpy_ops.transpose(x, (0, 3, 1, 2))

    orig_dt = standardize_dtype(x.dtype)
    comp_dt = (
        orig_dt
        if orig_dt in ("float16", "float32", "float64")
        else "float32"
    )
    x_f = core.cast(x, comp_dt)
    b_dim, c_dim = core.shape(x_f)[0], core.shape(x_f)[1]
    sizes_tensor = numpy_ops._shape_tensor([b_dim, c_dim, target_h, target_w])
    empty_roi = tracing.constant(np.array([], dtype="float32"), "float32")
    empty_scales = tracing.constant(np.array([], dtype="float32"), "float32")
    out_spec = tracing.ONNXKerasTensor(
        (x_f.shape[0], x_f.shape[1], target_h, target_w), comp_dt
    )
    if interpolation == "nearest":
        resized = tracing.emit(
            "Resize",
            [x_f, empty_roi, empty_scales, sizes_tensor],
            out_spec,
            mode="nearest",
            coordinate_transformation_mode="asymmetric",
            nearest_mode="floor",
        )
    else:
        resized = tracing.emit(
            "Resize",
            [x_f, empty_roi, empty_scales, sizes_tensor],
            out_spec,
            mode="linear",
            coordinate_transformation_mode="half_pixel",
        )

    if data_format == "channels_last":
        resized = numpy_ops.transpose(resized, (0, 2, 3, 1))
    if was_3d:
        resized = numpy_ops.squeeze(resized, axis=0)
    if is_int_dtype(orig_dt):
        info = np.iinfo(orig_dt)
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
    del fill_mode, fill_value
    if interpolation not in ("bilinear", "nearest"):
        raise NotImplementedError(
            f"`image.resize` with interpolation={interpolation!r} is not "
            "implemented yet for the onnxruntime backend."
        )
    if antialias or crop_to_aspect_ratio or pad_to_aspect_ratio:
        raise NotImplementedError(
            "`image.resize` with `antialias`, `crop_to_aspect_ratio`, or "
            "`pad_to_aspect_ratio` is not implemented yet for the onnxruntime "
            "backend."
        )
    data_format = backend.standardize_data_format(data_format)
    if tracing.is_symbolic(images):
        return _resize_symbolic(images, size, interpolation, data_format)

    arr = core.convert_to_tensor(images)
    ph = placeholder(arr.shape, arr.dtype)
    sym_out = _resize_symbolic(ph, size, interpolation, data_format)
    sess, in_names = build_session([ph], [sym_out])
    return run_session(sess, in_names, [arr])[0]


__getattr__ = make_unimplemented_getattr("image")
