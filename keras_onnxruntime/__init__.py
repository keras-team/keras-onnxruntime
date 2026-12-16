__version__ = "3.17.0.dev0"


def get_execution_providers():
    from keras_onnxruntime.src.compiler.providers import (
        get_execution_providers as _get_execution_providers,
    )

    return _get_execution_providers()


__all__ = [
    "__version__",
    "get_execution_providers",
]
