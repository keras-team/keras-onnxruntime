__version__ = "3.17.0.dev0"


def _ensure_keras_imported():
    try:
        import keras  # noqa: F401
    except ImportError:
        pass


def make_generate_function(model, generate_step, static_argnames=()):
    _ensure_keras_imported()
    from keras_onnxruntime.src.compile_generate import (
        make_generate_function as _make_generate_function,
    )

    return _make_generate_function(
        model, generate_step, static_argnames=static_argnames
    )


def get_execution_providers():
    _ensure_keras_imported()
    from keras_onnxruntime.src.compiler.providers import (
        get_execution_providers as _get_execution_providers,
    )

    return _get_execution_providers()


__all__ = [
    "__version__",
    "get_execution_providers",
    "make_generate_function",
]
