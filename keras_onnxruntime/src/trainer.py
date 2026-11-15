import numpy as np
from keras.src import backend
from keras.src import callbacks as callbacks_module
from keras.src import tree
from keras.src.backend.common import standardize_dtype
from keras.src.backend.common.keras_tensor import KerasTensor
from keras.src.trainers.data_adapters import data_adapter_utils
from keras.src.trainers.epoch_iterator import EpochIterator
from keras.src.trainers.trainer import BaseTrainer
from keras.src.utils import traceback_utils
from keras.src.utils.python_utils import pythonify_logs

from .compiler import build_session
from .compiler import placeholder
from .compiler import run_session
from .core import convert_to_numpy
from .core import is_tensor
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
        self.test_function = None
        self.predict_function = None

    def _ort_signature(self, x, arrays):
        """Everything a built session depends on besides the input values.

        * The inputs: their nesting (a model may branch on it), and each
          array's dtype, rank and dimensions. The batch dimension is left
          out because the graph keeps it dynamic.
        * The layers: adding or removing one changes the graph.
        * The weights: they are constants in the graph.
        """
        specs = [(standardize_dtype(a.dtype), a.ndim, a.shape[1:]) for a in arrays]
        inputs = tree.pack_sequence_as(x, specs)
        layers = tuple(
            id(layer) for layer in self._flatten_layers(include_self=False)
        )
        return inputs, layers, assignment_count()

    def _build_ort_session(self, x, arrays):
        """Traces the model by calling it once on placeholders."""
        from .compiler.tensor import tracing_scope

        placeholders = [
            placeholder((None,) + a.shape[1:] if a.ndim else (), a.dtype)
            for a in arrays
        ]
        inputs = tree.pack_sequence_as(x, placeholders)
        with tracing_scope():
            if self._call_has_training_arg:
                outputs = self(inputs, training=False)
            else:
                outputs = self(inputs)
        flat_outputs = tree.flatten(outputs)
        # A model may return `None` for some outputs; those are not part of
        # the graph and are put back when the results are packed.
        self._ort_output_present = [
            output is not None for output in flat_outputs
        ]
        self._ort_session, self._ort_input_names = build_session(
            placeholders,
            [output for output in flat_outputs if output is not None],
        )
        self._ort_output_structure = tree.map_structure(lambda _: None, outputs)
        # Read after tracing: building the model creates and assigns weights.
        self._ort_cache_key = self._ort_signature(x, arrays)

    def _predict_batch(self, x):
        if getattr(self, "run_eagerly", False):
            out = (
                self(x, training=False)
                if self._call_has_training_arg
                else self(x)
            )
            return tree.map_structure(
                lambda v: None if v is None else convert_to_numpy(v), out
            )
        arrays = [np.asarray(a) for a in tree.flatten(x)]
        if (
            self._ort_session is None
            or self._ort_cache_key != self._ort_signature(x, arrays)
        ):
            self._build_ort_session(x, arrays)
        results = iter(
            run_session(self._ort_session, self._ort_input_names, arrays)
        )
        flat_outputs = [
            next(results) if present else None
            for present in self._ort_output_present
        ]
        return tree.pack_sequence_as(self._ort_output_structure, flat_outputs)

    def _symbolic_build(self, data_batch):
        model_unbuilt = not all(
            layer.built for layer in self._flatten_layers()
        )
        compile_metrics_unbuilt = (
            self._compile_metrics is not None
            and not self._compile_metrics.built
        )
        compile_loss_unbuilt = (
            self._compile_loss is not None and not self._compile_loss.built
        )
        if model_unbuilt or compile_metrics_unbuilt or compile_loss_unbuilt:

            def to_symbolic_input(v):
                if is_tensor(v):
                    return KerasTensor(v.shape, standardize_dtype(v.dtype))
                return v

            data_batch = tree.map_structure(to_symbolic_input, data_batch)
            x, y, sample_weight = data_adapter_utils.unpack_x_y_sample_weight(
                data_batch
            )
            try:
                y_pred = backend.compute_output_spec(self, x)
            except Exception as e:
                raise RuntimeError(
                    "Unable to automatically build the model. "
                    "Please build it yourself before calling "
                    "fit/evaluate/predict."
                ) from e
            if compile_metrics_unbuilt:
                backend.compute_output_spec(
                    self.compute_metrics,
                    x,
                    y,
                    y_pred,
                    sample_weight=sample_weight,
                )
            if compile_loss_unbuilt:
                backend.compute_output_spec(
                    self._compute_loss,
                    x,
                    y,
                    y_pred,
                    sample_weight=sample_weight,
                )
        self._post_build()

    def test_step(self, data):
        x, y, sample_weight = data_adapter_utils.unpack_x_y_sample_weight(data)
        if _is_array_batch(x) and not getattr(self, "run_eagerly", False):
            y_pred = self._predict_batch(x)
        elif self._call_has_training_arg:
            y_pred = self(x, training=False)
        else:
            y_pred = self(x)
        loss = self._compute_loss(
            x=x, y=y, y_pred=y_pred, sample_weight=sample_weight, training=False
        )
        self._loss_tracker.update_state(
            loss, sample_weight=tree.flatten(x)[0].shape[0]
        )
        return self.compute_metrics(x, y, y_pred, sample_weight=sample_weight)

    def make_test_function(self, force=False):
        if self.test_function is not None and not force:
            return self.test_function

        def one_test_step(data):
            return self.test_step(data[0])

        def multi_test_steps(data):
            logs = {}
            for single_step_data in data:
                logs = one_test_step([single_step_data])
            return logs

        self.test_function = (
            multi_test_steps if self.steps_per_execution > 1 else one_test_step
        )
        return self.test_function

    def fit(self, *args, **kwargs):
        raise NotImplementedError(
            "fit is not implemented for the onnxruntime backend."
        )

    def train_on_batch(self, *args, **kwargs):
        raise NotImplementedError(
            "train_on_batch is not implemented for the onnxruntime backend."
        )

    @traceback_utils.filter_traceback
    def evaluate(
        self,
        x=None,
        y=None,
        batch_size=None,
        verbose="auto",
        sample_weight=None,
        steps=None,
        callbacks=None,
        return_dict=False,
        **kwargs,
    ):
        use_cached_eval_dataset = kwargs.pop("_use_cached_eval_dataset", False)
        if kwargs:
            raise ValueError(f"Arguments not recognized: {kwargs}")

        if use_cached_eval_dataset:
            epoch_iterator = self._eval_epoch_iterator
        else:
            epoch_iterator = EpochIterator(
                x=x,
                y=y,
                sample_weight=sample_weight,
                batch_size=batch_size,
                steps_per_epoch=steps,
                shuffle=False,
                steps_per_execution=self.steps_per_execution,
            )

        if not all(layer.built for layer in self._flatten_layers()):
            for _, _, data in epoch_iterator:
                self._symbolic_build(data[0])
                break

        if not isinstance(callbacks, callbacks_module.CallbackList):
            callbacks = callbacks_module.CallbackList(
                callbacks,
                add_progbar=verbose != 0,
                verbose=verbose,
                epochs=1,
                steps=epoch_iterator.num_batches,
                model=self,
            )

        self.make_test_function()
        self.stop_evaluating = False
        callbacks.on_test_begin()
        logs = {}
        self.reset_metrics()
        for begin_step, end_step, data in epoch_iterator:
            callbacks.on_test_batch_begin(begin_step)
            logs = self.test_function(data)
            callbacks.on_test_batch_end(end_step, logs)
            if self.stop_evaluating:
                break
        logs = pythonify_logs(self._get_metrics_result_or_logs(logs))
        callbacks.on_test_end(logs)

        if return_dict:
            return logs
        return self._flatten_metrics_in_order(logs)

    def test_on_batch(
        self,
        x,
        y=None,
        sample_weight=None,
        return_dict=False,
    ):
        self._assert_compile_called("test_on_batch")
        data = (x, y, sample_weight)
        self._symbolic_build(data)
        self.make_test_function()
        self.reset_metrics()
        logs = pythonify_logs(self.test_function([data]))
        if return_dict:
            return logs
        return self._flatten_metrics_in_order(logs)

    def predict_step(self, data):
        x, _, _ = data_adapter_utils.unpack_x_y_sample_weight(data)
        return self._predict_batch(x)

    def predict_on_batch(self, x):
        return self._predict_batch(x)

    @traceback_utils.filter_traceback
    def predict(
        self, x, batch_size=None, verbose="auto", steps=None, callbacks=None
    ):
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
