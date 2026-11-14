import numpy as np
from keras.src import tree
from keras.src.trainers.trainer import BaseTrainer

from .compiler import build_session
from .compiler import placeholder
from .variable import assignment_count


class Trainer(BaseTrainer):
    def __init__(self):
        super().__init__()
        self._ort_session = None
        self._ort_input_names = None
        self._ort_output_structure = None
        self._ort_output_present = None
        self._ort_cache_key = None

    def _ort_signature(self, x, arrays):
        """Everything a built session depends on besides the input values.

        * The inputs: their nesting (a model may branch on it), and each
          array's dtype, rank and dimensions. The batch dimension is left
          out because the graph keeps it dynamic.
        * The layers: adding or removing one changes the graph.
        * The weights: they are constants in the graph.
        """
        specs = [(a.dtype.str, a.ndim, a.shape[1:]) for a in arrays]
        inputs = tree.pack_sequence_as(x, specs)
        layers = tuple(id(layer) for layer in self._flatten_layers(include_self=False))
        return inputs, layers, assignment_count()

    def _build_ort_session(self, x, arrays):
        """Traces the model by calling it once on placeholders."""
        placeholders = [
            placeholder((None,) + a.shape[1:] if a.ndim else (), a.dtype)
            for a in arrays
        ]
        inputs = tree.pack_sequence_as(x, placeholders)
        if self._call_has_training_arg:
            outputs = self(inputs, training=False)
        else:
            outputs = self(inputs)
        flat_outputs = tree.flatten(outputs)
        # A model may return `None` for some outputs; those are not part of
        # the graph and are put back when the results are packed.
        self._ort_output_present = [output is not None for output in flat_outputs]
        self._ort_session, self._ort_input_names = build_session(
            placeholders, [output for output in flat_outputs if output is not None]
        )
        self._ort_output_structure = outputs
        # Read after tracing: building the model creates and assigns weights.
        self._ort_cache_key = self._ort_signature(x, arrays)

    def predict_on_batch(self, x):
        arrays = [np.asarray(a) for a in tree.flatten(x)]
        if (
            self._ort_session is None
            or self._ort_cache_key != self._ort_signature(x, arrays)
        ):
            self._build_ort_session(x, arrays)
        results = iter(
            self._ort_session.run(None, dict(zip(self._ort_input_names, arrays)))
        )
        flat_outputs = [
            next(results) if present else None
            for present in self._ort_output_present
        ]
        return tree.pack_sequence_as(self._ort_output_structure, flat_outputs)

    def predict(self, x, batch_size=None, verbose="auto", steps=None, callbacks=None):
        return self.predict_on_batch(x)
