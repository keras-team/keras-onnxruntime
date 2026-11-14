import onnx
from onnx import helper, TensorProto
import onnxruntime as ort
from .registry import get_builder

class ONNXGraphBuilder:
    def __init__(self, model):
        self.model = model
        self.nodes = []
        self.initializers = []
        self.tensor_mapping = {}
        self.tensor_count = 0
        self.node_count = 0

    def get_tensor_name(self, tensor_or_name):
        if isinstance(tensor_or_name, str):
            return tensor_or_name
        tid = id(tensor_or_name)
        if tid not in self.tensor_mapping:
            self.tensor_mapping[tid] = f"t_{self.tensor_count}"
            self.tensor_count += 1
        return self.tensor_mapping[tid]

    def add_node(self, op_type, input_names, output_names, **kwargs):
        node = helper.make_node(op_type, input_names, output_names, name=f"{op_type}_{self.node_count}", **kwargs)
        self.nodes.append(node)
        self.node_count += 1
        return node
    
    def add_initializer(self, name, tensor_proto):
        self.initializers.append(tensor_proto)

    def build_from_sequential(self, x):
        input_shape = [None] + list(x.shape[1:])
        X = helper.make_tensor_value_info('input', TensorProto.FLOAT, input_shape)
        
        current_input = 'input'
        
        # Traverse layers (naive Sequential trace for now)
        for layer in getattr(self.model, "layers", []):
            op_name = layer.__class__.__name__
            builder_fn = get_builder(op_name)
            if not builder_fn:
                raise NotImplementedError(f"ONNX builder for {op_name} is not implemented yet.")
            
            # The builder is responsible for appending nodes to this builder instance
            current_input = builder_fn(self, layer, current_input)
            
        output_shape = [None, self.model.layers[-1].units]
        Y = helper.make_tensor_value_info('output', TensorProto.FLOAT, output_shape)
        
        if self.nodes:
            self.nodes[-1].output[0] = 'output'
            
        graph_def = helper.make_graph(self.nodes, 'keras_onnx_model', [X], [Y], self.initializers)
        opset = helper.make_opsetid("", 13)
        model_def = helper.make_model(graph_def, producer_name='keras-onnxruntime', opset_imports=[opset])
        model_def.ir_version = 9
        
        return ort.InferenceSession(model_def.SerializeToString())
