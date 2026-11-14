_ONNX_BUILDERS = {}

def register_onnx_builder(keras_op_name):
    def decorator(func):
        _ONNX_BUILDERS[keras_op_name] = func
        return func
    return decorator

def get_builder(keras_op_name):
    return _ONNX_BUILDERS.get(keras_op_name)
