try:
    import keras  # noqa: F401
except ImportError:
    pass

from keras_onnxruntime.src.version import __version__


def make_generate_function(model, generate_step, static_argnames=()):
    from keras_onnxruntime.src.compile_generate import (
        make_generate_function as _make_generate_function,
    )

    return _make_generate_function(
        model, generate_step, static_argnames=static_argnames
    )


def get_execution_providers():
    from keras_onnxruntime.src.compiler.providers import (
        get_execution_providers as _get_execution_providers,
    )

    return _get_execution_providers()


__all__ = [
    "__version__",
    "get_execution_providers",
    "make_generate_function",
]
