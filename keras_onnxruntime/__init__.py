from keras_onnxruntime.version import __version__


def make_generate_function(model, generate_step, static_argnames=()):
    from keras_onnxruntime.src.compile_generate import (
        make_generate_function as _make_generate_function,
    )

    return _make_generate_function(
        model, generate_step, static_argnames=static_argnames
    )


__all__ = ["__version__", "make_generate_function"]
