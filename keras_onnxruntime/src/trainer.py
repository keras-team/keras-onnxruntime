import numpy as np
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort
from keras.src.trainers.trainer import BaseTrainer

class Trainer(BaseTrainer):
    def predict_on_batch(self, x):
        if not hasattr(self, "_ort_session"):
            self._build_ort_session(x)
        
        input_name = self._ort_session.get_inputs()[0].name
        batch_outputs = self._ort_session.run(None, {input_name: np.asarray(x)})
        return batch_outputs[0]

    def _build_ort_session(self, x):
        # A Proof-of-Concept ONNX compiler for Phase 5.
        # This translates a Keras Sequential model with Dense layers into ONNX.
        
        input_shape = [None] + list(x.shape[1:])
        X = helper.make_tensor_value_info('input', TensorProto.FLOAT, input_shape)
        
        nodes = []
        initializers = []
        current_input = 'input'
        
        for i, layer in enumerate(getattr(self, "layers", [])):
            if layer.__class__.__name__ == "Dense":
                w = layer.kernel.numpy()
                b = layer.bias.numpy()
                
                w_name = f'w_{i}'
                w_init = helper.make_tensor(w_name, TensorProto.FLOAT, w.shape, w.flatten())
                initializers.append(w_init)
                
                b_name = f'b_{i}'
                b_init = helper.make_tensor(b_name, TensorProto.FLOAT, b.shape, b.flatten())
                initializers.append(b_init)
                
                matmul_out = f'matmul_{i}'
                matmul_node = helper.make_node('MatMul', [current_input, w_name], [matmul_out])
                nodes.append(matmul_node)
                
                add_out = f'add_{i}'
                add_node = helper.make_node('Add', [matmul_out, b_name], [add_out])
                nodes.append(add_node)
                
                current_input = add_out
                
                if layer.activation.__name__ == "relu":
                    relu_out = f'relu_{i}'
                    relu_node = helper.make_node('Relu', [add_out], [relu_out])
                    nodes.append(relu_node)
                    current_input = relu_out
        
        output_shape = [None, self.layers[-1].units]
        Y = helper.make_tensor_value_info('output', TensorProto.FLOAT, output_shape)
        
        # We explicitly rename the final node's output to match the graph's declared output name
        if nodes:
            nodes[-1].output[0] = 'output'
        
        graph_def = helper.make_graph(
            nodes,
            'keras_onnx_model',
            [X],
            [Y],
            initializers
        )
        
        opset = helper.make_opsetid("", 13)
        model_def = helper.make_model(graph_def, producer_name='keras-onnxruntime', opset_imports=[opset])
        model_def.ir_version = 9
        self._ort_session = ort.InferenceSession(model_def.SerializeToString())

    def predict(self, x, batch_size=None, verbose="auto", steps=None, callbacks=None):
        return self.predict_on_batch(x)
