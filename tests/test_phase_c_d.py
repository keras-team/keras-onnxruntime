"""Phase C (fancy/boolean indexing & symbolic scatter) and Phase D (vision & spectral ops) tests."""

import keras
import ml_dtypes
import numpy as np
import onnx
import pytest
from keras import ops

from keras_onnxruntime.src.compiler import build_model
from keras_onnxruntime.src.compiler import build_session
from keras_onnxruntime.src.compiler import placeholder
from keras_onnxruntime.src.compiler import run_session

BF16 = ml_dtypes.bfloat16


def _eval_symbolic(inputs, outputs, feeds, check_onnx=True):
    flat_out = keras.tree.flatten(outputs)
    if check_onnx:
        proto, _ = build_model(inputs, flat_out)
        onnx.checker.check_model(proto, full_check=True)
    sess, in_names = build_session(inputs, flat_out)
    got = run_session(sess, in_names, feeds)
    return keras.tree.pack_sequence_as(outputs, got)


def test_fancy_integer_indexing_contiguous_separated_and_broadcast():
    rng = np.random.default_rng(10)
    x_np = rng.normal(size=(4, 5, 6, 3)).astype("float32")
    x_ph = placeholder((None, 5, 6, 3), "float32")

    # 1-D list, negative indices, empty index, and symbolic 1-D / 2-D indices.
    idx_1d = np.array([2, 0, -1], dtype="int32")
    idx_ph = placeholder((None, 2), "int32")
    idx_2d_val = np.array([[3, 1], [0, -2]], dtype="int32")

    y_list = x_ph[[2, 0, -1]]
    y_empty = x_ph[[]]
    y_ax1 = x_ph[:, idx_1d, ::2]
    y_sym2d = x_ph[:, idx_ph, :]

    g_list, g_empty, g_ax1, g_sym2d = _eval_symbolic(
        [x_ph, idx_ph],
        [y_list, y_empty, y_ax1, y_sym2d],
        [x_np, idx_2d_val],
    )
    np.testing.assert_allclose(g_list, x_np[[2, 0, -1]])
    assert g_empty.shape == (0, 5, 6, 3)
    np.testing.assert_allclose(g_ax1, x_np[:, idx_1d, ::2])
    np.testing.assert_allclose(g_sym2d, x_np[:, idx_2d_val, :])

    # Multi-axis contiguous vs separated advanced indexing with broadcasting + newaxis.
    r_ph = placeholder((None, 1), "int32")
    c_ph = placeholder((1, 3), "int32")
    r_np = np.array([[0], [3]], dtype="int32")
    c_np = np.array([[4, 1, -1]], dtype="int32")

    # Contiguous: slice at 0, advanced at (1, 2), newaxis at end -> (B, 2, 3, 3, 1)
    y_contig = x_ph[:, r_ph, c_ph, :, None]
    # Separated by slice: advanced at (0, 2) -> broadcast shape (2, 3) moves to front!
    y_sep = x_ph[r_ph, 1:4, c_ph]
    # Separated with leading None: broadcast shape (2, 3) still moves before None -> (2, 3, 1, 5, 3)!
    y_sep_none = x_ph[None, r_ph, :, c_ph]

    g_contig, g_sep, g_sep_none = _eval_symbolic(
        [x_ph, r_ph, c_ph],
        [y_contig, y_sep, y_sep_none],
        [x_np, r_np, c_np],
    )
    np.testing.assert_allclose(g_contig, x_np[:, r_np, c_np, :, None])
    np.testing.assert_allclose(g_sep, x_np[r_np, 1:4, c_np])
    np.testing.assert_allclose(g_sep_none, x_np[None, r_np, :, c_np])

    # bfloat16 GatherND multi-axis fancy indexing.
    x_bf = x_np.astype(BF16)
    xb_ph = placeholder((None, 5, 6, 3), "bfloat16")
    gb = _eval_symbolic([xb_ph, r_ph, c_ph], xb_ph[:, r_ph, c_ph], [x_bf, r_np, c_np])
    assert gb.dtype == BF16
    np.testing.assert_allclose(
        gb.astype("float32"), x_bf.astype("float32")[:, r_np, c_np]
    )


def test_boolean_mask_indexing_0d_1d_nd_and_nonzero_where():
    rng = np.random.default_rng(11)
    x_np = rng.normal(size=(3, 4, 5)).astype("float32")
    x_ph = placeholder((3, 4, 5), "float32")

    m1_np = np.array([True, False, True])
    m2_np = np.array(
        [[True, False, False, True], [False, False, True, False], [True, True, False, False]]
    )
    m1_ph = placeholder((3,), "bool")
    m2_ph = placeholder((3, 4), "bool")
    b0_ph = placeholder((), "bool")

    # Concrete & symbolic 1-D, 2-D, and 0-D boolean masks + middle-axis boolean mask.
    m_mid_ph = placeholder((4,), "bool")
    m_mid_np = np.array([False, True, False, True])

    outs = _eval_symbolic(
        [x_ph, m1_ph, m2_ph, m_mid_ph, b0_ph],
        [
            x_ph[m1_np],
            x_ph[m1_ph],
            x_ph[m2_np],
            x_ph[m2_ph],
            x_ph[:, m_mid_ph, :],
            x_ph[True],
            x_ph[False],
            x_ph[b0_ph],
        ],
        [x_np, m1_np, m2_np, m_mid_np, np.bool_(True)],
    )
    np.testing.assert_allclose(outs[0], x_np[m1_np])
    np.testing.assert_allclose(outs[1], x_np[m1_np])
    np.testing.assert_allclose(outs[2], x_np[m2_np])
    np.testing.assert_allclose(outs[3], x_np[m2_np])
    np.testing.assert_allclose(outs[4], x_np[:, m_mid_np, :])
    np.testing.assert_allclose(outs[5], x_np[True])
    assert outs[6].shape == (0, 3, 4, 5)
    np.testing.assert_allclose(outs[7], x_np[True])

    # Symbolic 0-D False and all-False 2-D mask produce 0-length axis cleanly.
    empty_b0, empty_m2 = _eval_symbolic(
        [x_ph, b0_ph, m2_ph],
        [x_ph[b0_ph], x_ph[m2_ph]],
        [x_np, np.bool_(False), np.zeros((3, 4), dtype=bool)],
    )
    assert empty_b0.shape == (0, 3, 4, 5)
    assert empty_m2.shape == (0, 5)

    # `ops.nonzero`, single-argument `ops.where`, and `ops.broadcast_arrays`.
    cond_np = np.array([[0.0, 2.0, 0.0], [-1.0, 0.0, 3.0]], dtype="float32")
    c_ph = placeholder((None, 3), "float32")
    nz_sym = ops.nonzero(c_ph)
    w1_sym = ops.where(c_ph > 0.0)
    from keras_onnxruntime.src import numpy as ort_np

    b_a, b_b = ort_np.broadcast_arrays(
        c_ph[:, :, None], np.ones((1, 1, 2), dtype="float32")
    )
    (nz0, nz1), (w0, w1), ga, gb = _eval_symbolic(
        [c_ph], [nz_sym, w1_sym, b_a, b_b], [cond_np]
    )
    e_nz0, e_nz1 = ops.nonzero(cond_np)
    assert nz0.dtype == np.int32 and e_nz0.dtype == np.int32
    np.testing.assert_array_equal(nz0, e_nz0)
    np.testing.assert_array_equal(nz1, e_nz1)
    np.testing.assert_array_equal(w0, np.where(cond_np > 0.0)[0])
    np.testing.assert_array_equal(w1, np.where(cond_np > 0.0)[1])
    assert ga.shape == (2, 3, 2) and gb.shape == (2, 3, 2)


def test_symbolic_scatter_and_switch():
    # Symbolic + eager `ops.scatter` with duplicate indices (additive accumulation) + bfloat16.
    idx_np = np.array([[0], [2], [0], [3]], dtype="int32")
    val_np = np.array(
        [[1.0, 2.0], [3.0, 4.0], [0.5, -1.0], [5.0, 6.0]], dtype="float32"
    )
    idx_ph = placeholder((None, 1), "int32")
    val_ph = placeholder((None, 2), "float32")
    sc_sym = ops.scatter(idx_ph, val_ph, (5, 2))
    sc_got = _eval_symbolic([idx_ph, val_ph], sc_sym, [idx_np, val_np])
    sc_ref = ops.scatter(idx_np, val_np, (5, 2))
    np.testing.assert_allclose(sc_got, sc_ref)
    np.testing.assert_allclose(sc_got[0], [1.5, 1.0])

    val_bf_ph = placeholder((None, 2), "bfloat16")
    sc_bf = _eval_symbolic(
        [idx_ph, val_bf_ph],
        ops.scatter(idx_ph, val_bf_ph, (5, 2)),
        [idx_np, val_np.astype(BF16)],
    )
    assert sc_bf.dtype == BF16
    np.testing.assert_allclose(sc_bf.astype("float32"), sc_ref, rtol=1e-2, atol=1e-2)

    # Symbolic + eager `ops.switch` including out-of-bounds index clamping.
    k_ph = placeholder((), "int32")
    v_ph = placeholder((None, 3), "float32")
    branches = [lambda z: z + 1.0, lambda z: z * 2.0, lambda z: z - 5.0]
    sw_sym = ops.switch(k_ph, branches, v_ph)
    v_np = np.array([[2.0, 4.0, 6.0]], dtype="float32")
    for idx_val in (-3, 0, 1, 2, 9):
        got_sw = _eval_symbolic(
            [k_ph, v_ph], sw_sym, [np.array(idx_val, dtype="int32"), v_np]
        )
        ref_sw = ops.switch(idx_val, branches, v_np)
        np.testing.assert_allclose(got_sw, ref_sw)


def _scipy_map_coords(arr, coords, order, fill_mode, fill_value):
    import scipy.ndimage

    padding = [
        (
            max(-int(np.floor(c.min())) + 1, 0),
            max(int(np.ceil(c.max())) + 1 - sz, 0),
        )
        for c, sz in zip(coords, arr.shape)
    ]
    shifted = [c + p[0] for p, c in zip(padding, coords)]
    pad_mode = {
        "nearest": "edge",
        "mirror": "reflect",
        "reflect": "symmetric",
    }.get(fill_mode, fill_mode)
    padded = (
        np.pad(arr, padding, mode=pad_mode, constant_values=fill_value)
        if fill_mode == "constant"
        else np.pad(arr, padding, mode=pad_mode)
    )
    return scipy.ndimage.map_coordinates(
        padded, shifted, order=order, mode=fill_mode, cval=fill_value
    )


def _ref_resize_1d_weights(in_n, out_n, interp, antialias):
    scale = float(out_n) / float(in_n)
    inv_sc = 1.0 / scale
    k_sc = max(inv_sc, 1.0) if antialias else 1.0
    pos = (np.arange(out_n, dtype=np.float64) + 0.5) * inv_sc - 0.5
    u = np.abs(pos[None, :] - np.arange(in_n, dtype=np.float64)[:, None]) / k_sc
    if interp == "bilinear":
        w = np.maximum(0.0, 1.0 - u)
    elif interp == "bicubic":
        w = np.where(
            u < 1.0,
            (1.5 * u - 2.5) * u * u + 1.0,
            np.where(u < 2.0, ((-0.5 * u + 2.5) * u - 4.0) * u + 2.0, 0.0),
        )
    else:
        rad = 3.0 if interp == "lanczos3" else 5.0
        w = np.where(u < rad, np.sinc(u) * np.sinc(u / rad), 0.0)
    s = w.sum(axis=0, keepdims=True)
    return w / np.where(s > 0.0, s, 1.0)


def _ref_resize_np(img, target_hw, interp, antialias=False, data_format="channels_last"):
    was_3d = img.ndim == 3
    x = img[None] if was_3d else img
    if data_format == "channels_first":
        x = np.transpose(x, (0, 2, 3, 1))
    orig_dt = x.dtype
    xf = x.astype(np.float64)
    th, tw = target_hw
    if interp == "nearest":
        iy = np.floor((np.arange(th) + 0.5) * xf.shape[1] / th).astype(int)
        ix = np.floor((np.arange(tw) + 0.5) * xf.shape[2] / tw).astype(int)
        out = xf[:, iy][:, :, ix, :]
    else:
        wh = _ref_resize_1d_weights(xf.shape[1], th, interp, antialias)
        ww = _ref_resize_1d_weights(xf.shape[2], tw, interp, antialias)
        out = np.einsum("bhwc,ho,wp->bopc", xf, wh, ww)
    if data_format == "channels_first":
        out = np.transpose(out, (0, 3, 1, 2))
    if was_3d:
        out = out[0]
    if np.issubdtype(orig_dt, np.integer):
        info = np.iinfo(orig_dt)
        return np.clip(np.round(out), info.min, info.max).astype(orig_dt)
    return out.astype(orig_dt)


def test_image_resize_bicubic_lanczos_antialias_crop_and_pad_aspect_ratio():
    rng = np.random.default_rng(12)
    img4 = rng.uniform(0.0, 1.0, size=(2, 8, 12, 3)).astype("float32")
    ph_static = placeholder((None, 8, 12, 3), "float32")
    ph_dyn_hw = placeholder((None, None, None, 3), "float32")

    for interp in ("nearest", "bilinear", "bicubic", "lanczos3", "lanczos5"):
        outs_by_aa = {}
        for aa in (False, True):
            ref = _ref_resize_np(
                img4, (5, 7), interp, antialias=aa, data_format="channels_last"
            )
            eager = ops.image.resize(
                img4,
                (5, 7),
                interpolation=interp,
                antialias=aa,
                data_format="channels_last",
            )
            sym_s, sym_d = _eval_symbolic(
                [ph_static, ph_dyn_hw],
                [
                    ops.image.resize(
                        ph_static,
                        (5, 7),
                        interpolation=interp,
                        antialias=aa,
                        data_format="channels_last",
                    ),
                    ops.image.resize(
                        ph_dyn_hw,
                        (5, 7),
                        interpolation=interp,
                        antialias=aa,
                        data_format="channels_last",
                    ),
                ],
                [img4, img4],
            )
            np.testing.assert_allclose(eager, ref, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(sym_s, ref, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(sym_d, ref, rtol=1e-5, atol=1e-5)
            outs_by_aa[aa] = sym_s
        if interp != "nearest":
            assert not np.allclose(
                outs_by_aa[True], outs_by_aa[False], atol=1e-4
            )

    # `crop_to_aspect_ratio=True` crops (2, 8, 12, 3) -> center (2, 8, 8, 3) before resizing to (6, 6).
    ref_crop = _ref_resize_np(
        img4[:, :, 2:10, :], (6, 6), "bicubic", antialias=True
    )
    got_crop_s, got_crop_d = _eval_symbolic(
        [ph_static, ph_dyn_hw],
        [
            ops.image.resize(
                ph_static,
                (6, 6),
                interpolation="bicubic",
                antialias=True,
                crop_to_aspect_ratio=True,
                data_format="channels_last",
            ),
            ops.image.resize(
                ph_dyn_hw,
                (6, 6),
                interpolation="bicubic",
                antialias=True,
                crop_to_aspect_ratio=True,
                data_format="channels_last",
            ),
        ],
        [img4, img4],
    )
    np.testing.assert_allclose(got_crop_s, ref_crop, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_crop_d, ref_crop, rtol=1e-5, atol=1e-5)
    assert not np.allclose(
        got_crop_s,
        _ref_resize_np(img4, (6, 6), "bicubic", antialias=True),
        atol=1e-3,
    )

    # `pad_to_aspect_ratio=True` pads (2, 8, 12, 3) -> (2, 12, 12, 3) with fill_value=0.25 before resizing.
    padded_ref_in = np.pad(
        img4,
        ((0, 0), (2, 2), (0, 0), (0, 0)),
        mode="constant",
        constant_values=0.25,
    )
    ref_pad = _ref_resize_np(
        padded_ref_in, (6, 6), "bicubic", antialias=True
    )
    got_pad_s, got_pad_d = _eval_symbolic(
        [ph_static, ph_dyn_hw],
        [
            ops.image.resize(
                ph_static,
                (6, 6),
                interpolation="bicubic",
                antialias=True,
                pad_to_aspect_ratio=True,
                fill_value=0.25,
                data_format="channels_last",
            ),
            ops.image.resize(
                ph_dyn_hw,
                (6, 6),
                interpolation="bicubic",
                antialias=True,
                pad_to_aspect_ratio=True,
                fill_value=0.25,
                data_format="channels_last",
            ),
        ],
        [img4, img4],
    )
    np.testing.assert_allclose(got_pad_s, ref_pad, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_pad_d, ref_pad, rtol=1e-5, atol=1e-5)
    assert not np.allclose(got_pad_s, got_crop_s, atol=1e-3)

    # uint8 3D channels_first resize against independent NumPy reference.
    u8_3d = rng.integers(0, 255, size=(3, 9, 7), dtype="uint8")
    ph_u8 = placeholder((3, 9, 7), "uint8")
    got_u8 = _eval_symbolic(
        [ph_u8],
        ops.image.resize(
            ph_u8, (4, 5), interpolation="bicubic", data_format="channels_first"
        ),
        [u8_3d],
    )
    ref_u8 = _ref_resize_np(
        u8_3d, (4, 5), "bicubic", antialias=False, data_format="channels_first"
    )
    assert got_u8.dtype == np.uint8
    np.testing.assert_allclose(got_u8, ref_u8, atol=1)

    # float64 `resize` (`nearest` + `bilinear`, static & dynamic) and `pad_images` without ORT Resize crash.
    img64 = rng.uniform(-5.0, 5.0, size=(2, 7, 9, 3)).astype("float64")
    ph64_s = placeholder((None, 7, 9, 3), "float64")
    ph64_d = placeholder((None, None, None, 3), "float64")
    for interp64 in ("nearest", "bilinear"):
        ref64 = _ref_resize_np(img64, (4, 5), interp64, antialias=False)
        e64 = ops.image.resize(
            img64, (4, 5), interpolation=interp64, antialias=False, data_format="channels_last"
        )
        s64, d64 = _eval_symbolic(
            [ph64_s, ph64_d],
            [
                ops.image.resize(
                    ph64_s, (4, 5), interpolation=interp64, antialias=False, data_format="channels_last"
                ),
                ops.image.resize(
                    ph64_d, (4, 5), interpolation=interp64, antialias=False, data_format="channels_last"
                ),
            ],
            [img64, img64],
        )
        assert e64.dtype == np.float64 and s64.dtype == np.float64
        np.testing.assert_allclose(e64, ref64, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(s64, ref64, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(d64, ref64, rtol=1e-12, atol=1e-12)
    padded64 = ops.image.pad_images(img64, 1, 2, target_height=10, target_width=13, data_format="channels_last")
    assert padded64.dtype == np.float64 and padded64.shape == (2, 10, 13, 3)


def test_image_hsv_map_coordinates_affine_perspective_blur_elastic_scale_sobel():
    import colorsys
    import scipy.ndimage

    rng = np.random.default_rng(13)
    rgb = rng.uniform(0.05, 0.95, size=(2, 6, 7, 3)).astype("float32")
    rgb_ph = placeholder((None, 6, 7, 3), "float32")

    hsv_sym = ops.image.rgb_to_hsv(rgb_ph, data_format="channels_last")
    rt_sym = ops.image.hsv_to_rgb(hsv_sym, data_format="channels_last")
    hsv_got, rt_got = _eval_symbolic([rgb_ph], [hsv_sym, rt_sym], [rgb])
    hsv_ref = np.zeros_like(rgb)
    for b_i in range(rgb.shape[0]):
        for y_i in range(rgb.shape[1]):
            for x_i in range(rgb.shape[2]):
                r_v, g_v, b_v = rgb[b_i, y_i, x_i]
                hsv_ref[b_i, y_i, x_i] = colorsys.rgb_to_hsv(
                    float(r_v), float(g_v), float(b_v)
                )
    np.testing.assert_allclose(hsv_got, hsv_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        ops.image.rgb_to_hsv(rgb, data_format="channels_last"),
        hsv_ref,
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(rt_got, rgb, rtol=1e-5, atol=1e-5)

    # `map_coordinates` across order in (0, 1) and all 5 fill_modes.
    grid2d = rng.normal(size=(5, 6)).astype("float32")
    coords = np.stack(
        [
            rng.uniform(-1.5, 5.5, size=(4, 3)),
            rng.uniform(-1.5, 6.5, size=(4, 3)),
        ],
        axis=0,
    ).astype("float32")
    g_ph = placeholder((5, 6), "float32")
    c_ph = placeholder((2, None, 3), "float32")
    for order in (0, 1):
        for fmode in ("constant", "nearest", "wrap", "mirror", "reflect"):
            ref_mc = _scipy_map_coords(grid2d, coords, order, fmode, -2.0)
            eager_mc = ops.image.map_coordinates(
                grid2d, coords, order=order, fill_mode=fmode, fill_value=-2.0
            )
            sym_mc = _eval_symbolic(
                [g_ph, c_ph],
                ops.image.map_coordinates(
                    g_ph, c_ph, order=order, fill_mode=fmode, fill_value=-2.0
                ),
                [grid2d, coords],
            )
            np.testing.assert_allclose(eager_mc, ref_mc, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(sym_mc, ref_mc, rtol=1e-5, atol=1e-5)

    # `affine_transform` with full 8-parameter transform (including nonzero c0, c1).
    tr_np = np.array(
        [
            [0.91, 0.12, 0.4737, -0.11, 1.04, -0.2837, 0.17, -0.13],
            [1.08, -0.07, -0.2337, 0.09, 0.94, 0.3737, -0.14, 0.19],
        ],
        dtype="float32",
    )
    yy_a, xx_a, cc_a = np.meshgrid(
        np.arange(6), np.arange(7), np.arange(3), indexing="ij"
    )
    tr_ph = placeholder((None, 8), "float32")
    for interp, order in (("nearest", 0), ("bilinear", 1)):
        ref_af = np.stack(
            [
                _scipy_map_coords(
                    rgb[b_i],
                    np.stack(
                        [
                            tr_np[b_i, 4] * yy_a
                            + tr_np[b_i, 3] * xx_a
                            + tr_np[b_i, 6] * cc_a
                            + tr_np[b_i, 5],
                            tr_np[b_i, 1] * yy_a
                            + tr_np[b_i, 0] * xx_a
                            + tr_np[b_i, 7] * cc_a
                            + tr_np[b_i, 2],
                            cc_a.astype("float64"),
                        ],
                        axis=0,
                    ),
                    order,
                    "constant",
                    0.1,
                )
                for b_i in range(2)
            ],
            axis=0,
        ).astype("float32")
        eager_af = ops.image.affine_transform(
            rgb,
            tr_np,
            interpolation=interp,
            fill_mode="constant",
            fill_value=0.1,
            data_format="channels_last",
        )
        sym_af = _eval_symbolic(
            [rgb_ph, tr_ph],
            ops.image.affine_transform(
                rgb_ph,
                tr_ph,
                interpolation=interp,
                fill_mode="constant",
                fill_value=0.1,
                data_format="channels_last",
            ),
            [rgb, tr_np],
        )
        np.testing.assert_allclose(eager_af, ref_af, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(sym_af, ref_af, rtol=1e-4, atol=1e-4)

    # `perspective_transform` with symbolic points and strong projective denominator (a6, a7 != 0).
    sp = np.array(
        [[[0.0, 0.0], [6.0, 0.0], [6.0, 5.0], [0.0, 5.0]]], dtype="float32"
    )
    ep = np.array(
        [[[0.6, 0.3], [5.4, 0.7], [4.7, 4.5], [0.2, 4.9]]], dtype="float32"
    )
    # Solve 8-DOF homography mapping ep -> sp directly with np.linalg.solve.
    a_mat = []
    b_vec = []
    for (sx_i, sy_i), (ex_i, ey_i) in zip(sp[0], ep[0]):
        a_mat.append([ex_i, ey_i, 1.0, 0.0, 0.0, 0.0, -ex_i * sx_i, -ey_i * sx_i])
        a_mat.append([0.0, 0.0, 0.0, ex_i, ey_i, 1.0, -ex_i * sy_i, -ey_i * sy_i])
        b_vec.extend([sx_i, sy_i])
    h_vec = np.linalg.solve(
        np.asarray(a_mat, dtype="float64"), np.asarray(b_vec, dtype="float64")
    )
    yy_p, xx_p = np.meshgrid(np.arange(6), np.arange(7), indexing="ij")
    den_p = h_vec[6] * xx_p + h_vec[7] * yy_p + 1.0
    xin_p = (h_vec[0] * xx_p + h_vec[1] * yy_p + h_vec[2]) / den_p
    yin_p = (h_vec[3] * xx_p + h_vec[4] * yy_p + h_vec[5]) / den_p
    ref_pt = np.zeros_like(rgb)
    for b_i in range(2):
        for c_i in range(3):
            ref_pt[b_i, :, :, c_i] = _scipy_map_coords(
                rgb[b_i, :, :, c_i],
                np.stack([yin_p, xin_p], axis=0),
                1,
                "constant",
                0.0,
            )

    sp_ph = placeholder((1, 4, 2), "float32")
    ep_ph = placeholder((1, 4, 2), "float32")
    eager_pt = ops.image.perspective_transform(
        rgb, sp, ep, interpolation="bilinear", fill_value=0.0, data_format="channels_last"
    )
    sym_pt = _eval_symbolic(
        [rgb_ph, sp_ph, ep_ph],
        ops.image.perspective_transform(
            rgb_ph,
            sp_ph,
            ep_ph,
            interpolation="bilinear",
            fill_value=0.0,
            data_format="channels_last",
        ),
        [rgb, sp, ep],
    )
    np.testing.assert_allclose(eager_pt, ref_pt, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(sym_pt, ref_pt, rtol=1e-4, atol=1e-4)

    # `gaussian_blur`, `scale_and_translate`, `sobel_edges`, and `elastic_transform`.
    def _gauss_1d(ks, sig):
        x_k = np.arange(-(ks // 2), -(ks // 2) + ks, dtype="float32")
        w_k = np.exp(-0.5 * (x_k / sig) ** 2)
        return w_k / np.sum(w_k)

    ref_gb = scipy.ndimage.convolve1d(
        scipy.ndimage.convolve1d(rgb, _gauss_1d(3, 0.8), axis=1, mode="constant", cval=0.0),
        _gauss_1d(5, 1.2),
        axis=2,
        mode="constant",
        cval=0.0,
    )
    sym_gb = _eval_symbolic(
        [rgb_ph],
        ops.image.gaussian_blur(
            rgb_ph, kernel_size=(3, 5), sigma=(0.8, 1.2), data_format="channels_last"
        ),
        [rgb],
    )
    np.testing.assert_allclose(
        ops.image.gaussian_blur(
            rgb, kernel_size=(3, 5), sigma=(0.8, 1.2), data_format="channels_last"
        ),
        ref_gb,
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(sym_gb, ref_gb, rtol=1e-5, atol=1e-5)

    sc_np = np.array([0.8, 1.2], dtype="float32")
    tr_st = np.array([0.3, -0.4], dtype="float32")
    sc_ph = placeholder((2,), "float32")
    eager_st = ops.image.scale_and_translate(
        rgb, (2, 5, 8, 3), sc_np, tr_st, (1, 2), "lanczos3", antialias=True
    )
    sym_st = _eval_symbolic(
        [rgb_ph, sc_ph],
        ops.image.scale_and_translate(
            rgb_ph, (None, 5, 8, 3), sc_ph, tr_st, (1, 2), "lanczos3", antialias=True
        ),
        [rgb, sc_np],
    )
    np.testing.assert_allclose(sym_st, eager_st, rtol=1e-5, atol=1e-5)
    # Unit-scale integer shift [1.0, -2.0] shifts image interior exactly by (+1, -2).
    shifted_st = _eval_symbolic(
        [rgb_ph],
        ops.image.scale_and_translate(
            rgb_ph,
            (None, 6, 7, 3),
            np.array([1.0, 1.0], dtype="float32"),
            np.array([1.0, -2.0], dtype="float32"),
            (1, 2),
            "linear",
            antialias=False,
        ),
        [rgb],
    )
    np.testing.assert_allclose(shifted_st[:, 1:, :-2, :], rgb[:, :-1, 2:, :], rtol=1e-5, atol=1e-5)

    pad_s = np.pad(rgb, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="symmetric")
    gy_ref = (
        (pad_s[:, 2:, :-2] + 2.0 * pad_s[:, 2:, 1:-1] + pad_s[:, 2:, 2:])
        - (pad_s[:, :-2, :-2] + 2.0 * pad_s[:, :-2, 1:-1] + pad_s[:, :-2, 2:])
    )
    gx_ref = (
        (pad_s[:, :-2, 2:] + 2.0 * pad_s[:, 1:-1, 2:] + pad_s[:, 2:, 2:])
        - (pad_s[:, :-2, :-2] + 2.0 * pad_s[:, 1:-1, :-2] + pad_s[:, 2:, :-2])
    )
    ref_sobel = np.stack([gy_ref, gx_ref], axis=-1)
    sym_sobel = _eval_symbolic(
        [rgb_ph],
        ops.image.sobel_edges(rgb_ph, data_format="channels_last"),
        [rgb],
    )
    np.testing.assert_allclose(
        ops.image.sobel_edges(rgb, data_format="channels_last"),
        ref_sobel,
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(sym_sobel, ref_sobel, rtol=1e-5, atol=1e-5)

    # `elastic_transform`: alpha=0.0 is identity, and seed=42 produces distinct dx != dy displacements.
    el_zero = _eval_symbolic(
        [rgb_ph],
        ops.image.elastic_transform(
            rgb_ph, alpha=0.0, sigma=1.0, seed=42, data_format="channels_last"
        ),
        [rgb],
    )
    np.testing.assert_allclose(el_zero, rgb, rtol=1e-5, atol=1e-5)

    ramp_y = np.broadcast_to(
        np.arange(10, dtype="float32")[None, :, None, None], (1, 10, 10, 1)
    )
    ramp_x = np.broadcast_to(
        np.arange(10, dtype="float32")[None, None, :, None], (1, 10, 10, 1)
    )
    ramp_img = np.concatenate([ramp_y, ramp_x, np.zeros_like(ramp_y)], axis=-1)
    ramp_ph = placeholder((None, 10, 10, 3), "float32")
    el_ramp_sym = _eval_symbolic(
        [ramp_ph],
        ops.image.elastic_transform(
            ramp_ph,
            alpha=0.25,
            sigma=1.5,
            interpolation="bilinear",
            seed=42,
            fill_mode="nearest",
            data_format="channels_last",
        ),
        [ramp_img],
    )
    el_ramp_eager = ops.image.elastic_transform(
        ramp_img,
        alpha=0.25,
        sigma=1.5,
        interpolation="bilinear",
        seed=42,
        fill_mode="nearest",
        data_format="channels_last",
    )
    dy_est_sym = el_ramp_sym[0, 3:-3, 3:-3, 0] - ramp_y[0, 3:-3, 3:-3, 0]
    dx_est_sym = el_ramp_sym[0, 3:-3, 3:-3, 1] - ramp_x[0, 3:-3, 3:-3, 0]
    assert np.max(np.abs(dy_est_sym - dx_est_sym)) > 1e-2
    dy_est_eag = el_ramp_eager[0, 3:-3, 3:-3, 0] - ramp_y[0, 3:-3, 3:-3, 0]
    dx_est_eag = el_ramp_eager[0, 3:-3, 3:-3, 1] - ramp_x[0, 3:-3, 3:-3, 0]
    assert np.max(np.abs(dy_est_eag - dx_est_eag)) > 1e-2

    # Symbolic batch dim `ops.shape(rgb_ph)[0]` in `scale_and_translate` and float64 symbolic `gaussian_blur` / `sobel_edges`.
    dyn_b_st = _eval_symbolic(
        [rgb_ph, sc_ph],
        ops.image.scale_and_translate(
            rgb_ph,
            (ops.shape(rgb_ph)[0], 5, 8, 3),
            sc_ph,
            tr_st,
            (1, 2),
            "lanczos3",
            antialias=True,
        ),
        [rgb, sc_np],
    )
    np.testing.assert_allclose(dyn_b_st, eager_st, rtol=1e-5, atol=1e-5)

    rgb64 = rgb.astype("float64")
    rgb64_ph = placeholder((None, 6, 7, 3), "float64")
    gb64, sb64 = _eval_symbolic(
        [rgb64_ph],
        [
            ops.image.gaussian_blur(
                rgb64_ph, kernel_size=(3, 5), sigma=(0.8, 1.2), data_format="channels_last"
            ),
            ops.image.sobel_edges(rgb64_ph, data_format="channels_last"),
        ],
        [rgb64],
    )
    assert gb64.dtype == np.float64 and sb64.dtype == np.float64
    np.testing.assert_allclose(gb64, ref_gb, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(sb64, ref_sobel, rtol=1e-5, atol=1e-5)


def test_math_spectral_fft_rfft_stft_istft_extract_sequences_and_segments():
    import scipy.signal
    import scipy.special

    rng = np.random.default_rng(14)

    # 1. `fft`, `fft2`, `ifft2`
    r2 = rng.normal(size=(2, 4, 6)).astype("float32")
    i2 = rng.normal(size=(2, 4, 6)).astype("float32")
    r_ph = placeholder((None, 4, 6), "float32")
    i_ph = placeholder((None, 4, 6), "float32")

    f1_sym = ops.fft((r_ph, i_ph))
    f2_sym = ops.fft2((r_ph, i_ph))
    rt2_sym = ops.ifft2(f2_sym)
    (f1_r, f1_i), (f2_r, f2_i), (rt_r, rt_i) = _eval_symbolic(
        [r_ph, i_ph], [f1_sym, f2_sym, rt2_sym], [r2, i2]
    )
    c_f1 = np.fft.fft(r2 + 1j * i2, axis=-1)
    c_f2 = np.fft.fft2(r2 + 1j * i2)
    np.testing.assert_allclose(f1_r, np.real(c_f1), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(f1_i, np.imag(c_f1), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(f2_r, np.real(c_f2), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(f2_i, np.imag(c_f2), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(rt_r, r2, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(rt_i, i2, rtol=1e-5, atol=1e-5)

    # 2. `rfft` and `irfft` across None, 1, 5, 8 + dynamic signal length.
    sig = rng.normal(size=(2, 4, 6)).astype("float32")
    s_dyn = placeholder((None, 4, None), "float32")
    for n_len in (None, 1, 5, 8):
        rr_s, ri_s = _eval_symbolic(
            [s_dyn], ops.rfft(s_dyn, fft_length=n_len), [sig]
        )
        c_r = np.fft.rfft(sig, n=n_len, axis=-1)
        np.testing.assert_allclose(rr_s, np.real(c_r), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(ri_s, np.imag(c_r), rtol=1e-5, atol=1e-5)

    ri_bins_r = rng.normal(size=(2, 4, 3)).astype("float32")
    ri_bins_i = rng.normal(size=(2, 4, 3)).astype("float32")
    br_ph = placeholder((None, 4, None), "float32")
    bi_ph = placeholder((None, 4, None), "float32")
    for n_len in (None, 1, 5, 8):
        ir_got = _eval_symbolic(
            [br_ph, bi_ph],
            ops.irfft((br_ph, bi_ph), fft_length=n_len),
            [ri_bins_r, ri_bins_i],
        )
        ir_ref = np.fft.irfft(ri_bins_r + 1j * ri_bins_i, n=n_len, axis=-1)
        np.testing.assert_allclose(ir_got, ir_ref, rtol=1e-5, atol=1e-5)

    # 3. `stft` + `istft` (hann, hamming, None, center=True/False, explicit length, dynamic shapes).
    wav = rng.normal(size=(2, 24)).astype("float32")
    w_ph = placeholder((None, None), "float32")
    for win in ("hann", "hamming", None):
        win_arr = (
            np.ones(8, dtype="float32")
            if win is None
            else scipy.signal.get_window(win, 8, fftbins=True).astype("float32")
        )
        for center in (True, False):
            sr_sym, si_sym = ops.stft(w_ph, 8, 4, 8, window=win, center=center)
            rec_sym = ops.istft(
                (sr_sym, si_sym), 8, 4, 8, window=win, center=center
            )
            rec_len_sym = ops.istft(
                (sr_sym, si_sym), 8, 4, 8, length=30, window=win, center=center
            )
            (g_sr, g_si), g_rec, g_rec_len = _eval_symbolic(
                [w_ph], [(sr_sym, si_sym), rec_sym, rec_len_sym], [wav]
            )
            sig_in = (
                np.pad(wav, [(0, 0), (4, 4)], mode="reflect") if center else wav
            )
            frames_ref = np.lib.stride_tricks.sliding_window_view(
                sig_in, 8, axis=-1
            )[..., ::4, :]
            z_ref = np.fft.rfft(frames_ref * win_arr, n=8, axis=-1)
            np.testing.assert_allclose(g_sr, np.real(z_ref), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(g_si, np.imag(z_ref), rtol=1e-5, atol=1e-5)
            e_rec = ops.istft(
                (np.real(z_ref).astype("float32"), np.imag(z_ref).astype("float32")),
                8,
                4,
                8,
                window=win,
                center=center,
            )
            np.testing.assert_allclose(g_rec, e_rec, rtol=1e-5, atol=1e-5)
            if center and win in ("hann", "hamming"):
                np.testing.assert_allclose(g_rec, wav, rtol=1e-5, atol=1e-5)
            assert g_rec_len.shape == (2, 30)

    # 4. `extract_sequences`, `segment_*` (with -1 ignored), `in_top_k`, `cdist`, `erfc`, `erfinv`, `logdet`.
    seq64 = np.arange(20, dtype="float64").reshape(2, 10)
    sq_ph = placeholder((None, None), "float64")
    ex_got = _eval_symbolic([sq_ph], ops.extract_sequences(sq_ph, 4, 3), [seq64])
    ex_ref = np.lib.stride_tricks.sliding_window_view(seq64, 4, axis=-1)[..., ::3, :]
    np.testing.assert_allclose(ex_got, ex_ref)

    seg_data = np.array(
        [[1.0, 2.0], [3.0, 4.0], [99.0, 99.0], [5.0, -1.0]], dtype="float32"
    )
    seg_ids = np.array([0, 1, -1, 0], dtype="int32")
    sd_ph = placeholder((None, 2), "float32")
    si_ph = placeholder((None,), "int32")
    s_sum, s_max, s_min, s_prod = _eval_symbolic(
        [sd_ph, si_ph],
        [
            ops.segment_sum(sd_ph, si_ph, num_segments=3),
            ops.segment_max(sd_ph, si_ph, num_segments=3),
            ops.segment_min(sd_ph, si_ph, num_segments=3),
            ops.segment_prod(sd_ph, si_ph, num_segments=3),
        ],
        [seg_data, seg_ids],
    )
    np.testing.assert_allclose(
        s_sum, np.array([[6.0, 1.0], [3.0, 4.0], [0.0, 0.0]], dtype="float32")
    )
    np.testing.assert_allclose(
        s_max,
        np.array([[5.0, 2.0], [3.0, 4.0], [-np.inf, -np.inf]], dtype="float32"),
    )
    np.testing.assert_allclose(
        s_min,
        np.array([[1.0, -1.0], [3.0, 4.0], [np.inf, np.inf]], dtype="float32"),
    )
    np.testing.assert_allclose(
        s_prod, np.array([[5.0, -2.0], [3.0, 4.0], [1.0, 1.0]], dtype="float32")
    )

    preds = np.array([[0.1, 0.7, 0.2], [0.5, 0.4, 0.1]], dtype="float32")
    targs = np.array([1, 1], dtype="int32")
    p_ph = placeholder((None, 3), "float32")
    t_ph = placeholder((None,), "int32")
    itk = _eval_symbolic([t_ph, p_ph], ops.in_top_k(t_ph, p_ph, 1), [targs, preds])
    np.testing.assert_array_equal(itk, np.array([True, False]))

    xa = rng.normal(size=(2, 3, 4)).astype("float32")
    ya = rng.normal(size=(2, 5, 4)).astype("float32")
    xa_ph = placeholder((None, 3, 4), "float32")
    ya_ph = placeholder((None, 5, 4), "float32")
    cd = _eval_symbolic([xa_ph, ya_ph], ops.cdist(xa_ph, ya_ph), [xa, ya])
    cd_ref = np.linalg.norm(xa[:, :, None, :] - ya[:, None, :, :], axis=-1)
    np.testing.assert_allclose(cd, cd_ref, rtol=1e-5, atol=1e-5)

    u_vals = np.array([-0.8, -0.2, 0.0, 0.4, 0.9], dtype="float32")
    u_ph = placeholder((None,), "float32")
    ec_got, ei_got = _eval_symbolic(
        [u_ph], [ops.erfc(u_ph), ops.erfinv(u_ph)], [u_vals]
    )
    np.testing.assert_allclose(
        ec_got, scipy.special.erfc(u_vals), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        ei_got, scipy.special.erfinv(u_vals), rtol=1e-5, atol=1e-5
    )

    spd = np.array([[[4.0, 1.0], [1.0, 3.0]]], dtype="float32")
    np.testing.assert_allclose(
        ops.logdet(spd), np.linalg.slogdet(spd)[1], rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        ops.lgamma(np.array([1.5, 3.0], dtype="float32")),
        scipy.special.gammaln(np.array([1.5, 3.0], dtype="float32")),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        ops.gammainc(
            np.array([1.5, 2.0], dtype="float32"),
            np.array([0.5, 1.2], dtype="float32"),
        ),
        scipy.special.gammainc(
            np.array([1.5, 2.0], dtype="float32"),
            np.array([0.5, 1.2], dtype="float32"),
        ),
        rtol=1e-5,
    )


def test_round2_audit_regressions():
    import scipy.special

    rng = np.random.default_rng(21)

    # 1. `ops.slogdet` symbolic & eager on positive and negative determinants (float32 + float64).
    mats = np.array(
        [
            [[0.0, 2.0], [3.0, 1.0]],  # det = -6.0 -> sign = -1.0
            [[4.0, 1.0], [1.0, 3.0]],  # det = +11.0 -> sign = +1.0
        ],
        dtype="float64",
    )
    m64_ph = placeholder((None, 2, 2), "float64")
    m32_ph = placeholder((None, 2, 2), "float32")
    (s64, l64), (s32, l32) = _eval_symbolic(
        [m64_ph, m32_ph],
        [ops.slogdet(m64_ph), ops.slogdet(m32_ph)],
        [mats, mats.astype("float32")],
    )
    ref_s, ref_l = np.linalg.slogdet(mats)
    np.testing.assert_allclose(s64, ref_s, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(l64, ref_l, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(s32, ref_s.astype("float32"), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(l32, ref_l.astype("float32"), rtol=1e-5, atol=1e-5)
    es, el = ops.slogdet(mats)
    np.testing.assert_allclose(es, ref_s, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(el, ref_l, rtol=1e-12, atol=1e-12)

    # 2. `map_coordinates` with `float16` and `bfloat16` coordinates (eager & symbolic).
    grid = rng.normal(size=(4, 5)).astype("float32")
    coords_f32 = np.array([[[0.5, 2.2], [1.1, 3.0]], [[1.5, 0.7], [2.4, 3.8]]], dtype="float32")
    for c_dt in ("float16", BF16):
        c_cast = coords_f32.astype(c_dt)
        ref_mc = _scipy_map_coords(grid, c_cast.astype("float32"), 1, "constant", 0.0)
        got_eag = ops.image.map_coordinates(grid, c_cast, order=1, fill_mode="constant")
        c_ph = placeholder((2, 2, 2), "bfloat16" if c_dt == BF16 else c_dt)
        got_sym = _eval_symbolic(
            [c_ph],
            ops.image.map_coordinates(grid, c_ph, order=1, fill_mode="constant"),
            [c_cast],
        )
        np.testing.assert_allclose(got_eag, ref_mc, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(got_sym, ref_mc, rtol=1e-2, atol=1e-2)

    # 3. `istft` when `num_frames < nstep` (`M = 1` and `M = 2` with `fft_length=16, stride=4 -> nstep=4`).
    for m_frames in (1, 2):
        r_m = rng.normal(size=(2, m_frames, 9)).astype("float32")
        i_m = rng.normal(size=(2, m_frames, 9)).astype("float32")
        rs_ph = placeholder((None, m_frames, 9), "float32")
        is_ph = placeholder((None, m_frames, 9), "float32")
        rd_ph = placeholder((None, None, 9), "float32")
        id_ph = placeholder((None, None, 9), "float32")
        eag_m = ops.istft((r_m, i_m), 16, 4, 16, window=None, center=False)
        sym_ms, sym_md = _eval_symbolic(
            [rs_ph, is_ph, rd_ph, id_ph],
            [
                ops.istft((rs_ph, is_ph), 16, 4, 16, window=None, center=False),
                ops.istft((rd_ph, id_ph), 16, 4, 16, window=None, center=False),
            ],
            [r_m, i_m, r_m, i_m],
        )
        np.testing.assert_allclose(sym_ms, eag_m, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(sym_md, eag_m, rtol=1e-5, atol=1e-5)
        # Verify tail samples beyond the first stride [4:] are non-zero (not truncated).
        assert np.max(np.abs(sym_ms[..., 4:])) > 1e-2

    # 4. `in_top_k` with non-target NaN (`True`) and target NaN (`False`).
    nan_preds = np.array([[0.1, np.nan, 0.8], [0.1, np.nan, 0.8]], dtype="float32")
    nan_targs = np.array([2, 1], dtype="int32")
    np_ph = placeholder((None, 3), "float32")
    nt_ph = placeholder((None,), "int32")
    nan_sym = _eval_symbolic([nt_ph, np_ph], ops.in_top_k(nt_ph, np_ph, 1), [nan_targs, nan_preds])
    nan_eag = ops.in_top_k(nan_targs, nan_preds, 1)
    np.testing.assert_array_equal(nan_sym, np.array([True, False]))
    np.testing.assert_array_equal(nan_eag, np.array([True, False]))

    # 5. Symbolic `erfinv` near ±1 (`nextafter(1.0, 0.0)`).
    near_one = np.nextafter(np.float32(1.0), np.float32(0.0))
    edge_u = np.array([-near_one, near_one], dtype="float32")
    eu_ph = placeholder((2,), "float32")
    ei_edge = _eval_symbolic([eu_ph], ops.erfinv(eu_ph), [edge_u])
    np.testing.assert_allclose(
        ei_edge, scipy.special.erfinv(edge_u), rtol=5e-3, atol=1e-2
    )

    # 6. `bool` and all-negative `segment_*` + `bool` and 1-D dynamic `scatter`.
    b_data = np.array([[True, False], [False, False], [True, True]], dtype="bool")
    b_ids = np.array([0, 1, 0], dtype="int32")
    bd_ph = placeholder((None, 2), "bool")
    bi_ph = placeholder((None,), "int32")
    bs_sum, bs_max, bs_min, bs_prod = _eval_symbolic(
        [bd_ph, bi_ph],
        [
            ops.segment_sum(bd_ph, bi_ph, num_segments=2),
            ops.segment_max(bd_ph, bi_ph, num_segments=2),
            ops.segment_min(bd_ph, bi_ph, num_segments=2),
            ops.segment_prod(bd_ph, bi_ph, num_segments=2),
        ],
        [b_data, b_ids],
    )
    assert bs_sum.dtype == np.bool_ and bs_max.dtype == np.bool_
    np.testing.assert_array_equal(bs_sum, np.array([[True, True], [False, False]]))
    np.testing.assert_array_equal(bs_min, np.array([[True, False], [False, False]]))
    np.testing.assert_array_equal(bs_prod, np.array([[True, False], [False, False]]))

    neg_only = np.array([-3, -1], dtype="int32")
    nd_ph = placeholder((None,), "float32")
    ni_ph = placeholder((None,), "int32")
    neg_got = _eval_symbolic(
        [nd_ph, ni_ph],
        ops.segment_sum(nd_ph, ni_ph),
        [np.array([1.0, 2.0], dtype="float32"), neg_only],
    )
    assert neg_got.shape == (0,)
    assert ops.segment_sum(np.array([1.0, 2.0], dtype="float32"), neg_only).shape == (0,)

    # `scatter` on `bool` and 1-D dynamic `idx_len is None`.
    sc_b_ph = placeholder((None, 1), "int32")
    sc_v_ph = placeholder((None,), "bool")
    sc_dyn1_idx = placeholder((None,), "int32")
    sc_dyn1_val = placeholder((), "float32")
    got_sc_b, got_sc_1d = _eval_symbolic(
        [sc_b_ph, sc_v_ph, sc_dyn1_idx, sc_dyn1_val],
        [
            ops.scatter(sc_b_ph, sc_v_ph, (4,)),
            ops.scatter(sc_dyn1_idx, sc_dyn1_val, (4,)),
        ],
        [
            np.array([[1], [3], [1]], dtype="int32"),
            np.array([True, False, True], dtype="bool"),
            np.array([2], dtype="int32"),
            np.array(7.5, dtype="float32"),
        ],
    )
    assert got_sc_b.dtype == np.bool_
    np.testing.assert_array_equal(got_sc_b, np.array([False, True, False, False]))
    np.testing.assert_allclose(got_sc_1d, np.array([0.0, 0.0, 7.5, 0.0], dtype="float32"))


def test_phase_c_d_error_validation():
    x_ph = placeholder((3, 4), "float32")
    with pytest.raises(IndexError, match="out of bounds"):
        _ = x_ph[[0, 5]]
    with pytest.raises(IndexError, match="Boolean index"):
        _ = x_ph[placeholder((2, 4), "bool")]
    with pytest.raises(ValueError, match="can't extend empty axis"):
        ops.pad(placeholder((0, 3), "float32"), ((1, 1), (0, 0)), mode="symmetric")
    with pytest.raises(ValueError, match="interpolation"):
        ops.image.resize(np.zeros((4, 4, 3), dtype="float32"), (2, 2), interpolation="invalid")
    with pytest.raises(ValueError, match="Only one of"):
        ops.image.resize(
            np.zeros((4, 4, 3), dtype="float32"),
            (2, 2),
            crop_to_aspect_ratio=True,
            pad_to_aspect_ratio=True,
        )
    with pytest.raises(ValueError, match="same shape"):
        ops.fft((placeholder((2, 4), "float32"), placeholder((2, 5), "float32")))
    with pytest.raises(ValueError, match="size >= 2"):
        ops.irfft((placeholder((2, 1), "float32"), placeholder((2, 1), "float32")))

