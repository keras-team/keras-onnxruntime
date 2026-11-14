from onnx import helper, TensorProto
from .registry import register_onnx_builder

@register_onnx_builder("Dense")
def build_dense(builder, layer, input_name):
    i = builder.node_count
    
    w = layer.kernel.numpy()
    b = layer.bias.numpy()
    
    w_name = f'w_{i}'
    w_init = helper.make_tensor(w_name, TensorProto.FLOAT, w.shape, w.flatten())
    builder.add_initializer(w_name, w_init)
    
    b_name = f'b_{i}'
    b_init = helper.make_tensor(b_name, TensorProto.FLOAT, b.shape, b.flatten())
    builder.add_initializer(b_name, b_init)
    
    matmul_out = f'matmul_{i}'
    builder.add_node('MatMul', [input_name, w_name], [matmul_out])
    
    add_out = f'add_{i}'
    builder.add_node('Add', [matmul_out, b_name], [add_out])
    
    current_input = add_out
    
    if layer.activation.__name__ == "relu":
        relu_out = f'relu_{i}'
        builder.add_node('Relu', [add_out], [relu_out])
        current_input = relu_out
        
    return current_input
