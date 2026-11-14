import numpy as np
from keras.src.trainers.trainer import BaseTrainer
from .compiler import ONNXGraphBuilder

class Trainer(BaseTrainer):
    def predict_on_batch(self, x):
        if not hasattr(self, "_ort_session"):
            self._build_ort_session(x)
        
        input_name = self._ort_session.get_inputs()[0].name
        batch_outputs = self._ort_session.run(None, {input_name: np.asarray(x)})
        return batch_outputs[0]

    def _build_ort_session(self, x):
        builder = ONNXGraphBuilder(self)
        self._ort_session = builder.build_from_sequential(x)

    def predict(self, x, batch_size=None, verbose="auto", steps=None, callbacks=None):
        return self.predict_on_batch(x)
