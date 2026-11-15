import numpy as np
from keras.src import callbacks as callbacks_module
from keras.src import tree
from keras.src.trainers.data_adapters import data_adapter_utils
from keras.src.trainers.epoch_iterator import EpochIterator
from keras.src.trainers.trainer import BaseTrainer

from .compiler import build_session
from .compiler import placeholder
from .variable import assignment_count


def _is_nested_array(x):
    if isinstance(x, (np.ndarray, np.generic)):
        return True
    if isinstance(x, (tuple, list)):
        return bool(x) and all(_is_nested_array(v) for v in x)
    if isinstance(x, dict):
        return bool(x) and all(_is_nested_array(v) for v in x.values())
    return False


def _is_array_batch(x):
    if isinstance(x, (int, float, bool)):
        return True
    return _is_nested_array(x)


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

    def _predict_batch(self, x):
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

    def predict_step(self, data):
        x, _, _ = data_adapter_utils.unpack_x_y_sample_weight(data)
        return self._predict_batch(x)

    def predict_on_batch(self, x):
        return self._predict_batch(x)

    def predict(self, x, batch_size=None, verbose="auto", steps=None, callbacks=None):
        is_arrays = _is_array_batch(x)
        if (
            is_arrays
            and batch_size is None
            and steps is None
            and callbacks is None
            and type(self).predict_step is Trainer.predict_step
        ):
            return self._predict_batch(x)

        epoch_iterator = EpochIterator(
            x=x,
            batch_size=batch_size,
            steps_per_epoch=steps,
            shuffle=False,
            steps_per_execution=self.steps_per_execution,
        )
        if not isinstance(callbacks, callbacks_module.CallbackList):
            callbacks = callbacks_module.CallbackList(
                callbacks,
                add_progbar=verbose != 0,
                verbose=verbose,
                epochs=1,
                steps=epoch_iterator.num_batches,
                model=self,
            )

        self.stop_predicting = False
        callbacks.on_predict_begin()
        batches = []
        for begin_step, end_step, data in epoch_iterator:
            callbacks.on_predict_batch_begin(begin_step)
            step_outputs = [self.predict_step(d) for d in data]
            batch_out = (
                step_outputs[0]
                if len(step_outputs) == 1
                else self._concat_batch_outputs(step_outputs)
            )
            batches.append(batch_out)
            callbacks.on_predict_batch_end(end_step, {"outputs": batch_out})
            if self.stop_predicting:
                break
        callbacks.on_predict_end()

        if not batches:
            if is_arrays:
                return self.predict_step((x,))
            return []
        if len(batches) == 1:
            return batches[0]
        return self._concat_batch_outputs(batches)

    @staticmethod
    def _concat_batch_outputs(batches):
        flat_per_step = [tree.flatten(b) for b in batches]
        merged_flat = [
            None
            if col[0] is None
            else np.concatenate([np.atleast_1d(c) for c in col], axis=0)
            for col in zip(*flat_per_step)
        ]
        return tree.pack_sequence_as(batches[0], merged_flat)
