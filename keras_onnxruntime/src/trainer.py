import collections
import collections.abc
import threading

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
from keras_onnxruntime.src.compiler import build_session
from keras_onnxruntime.src.compiler import placeholder
from keras_onnxruntime.src.compiler import provider_cache_key
from keras_onnxruntime.src.compiler import resolve_providers
from keras_onnxruntime.src.compiler import run_session
from keras_onnxruntime.src.ops.core import cap_to_32bit
from keras_onnxruntime.src.ops.core import convert_to_numpy
from keras_onnxruntime.src.ops.core import convert_to_tensor
from keras_onnxruntime.src.ops.core import is_tensor
from keras_onnxruntime.src.tensor import ONNXTensor
from keras_onnxruntime.src.variable import assignment_count


class _LeafSpec:
    __slots__ = ("key",)

    def __init__(self, dtype, ndim, tail_shape):
        self.key = (dtype, ndim, tail_shape)


def _freeze_hashable_atom(val):
    try:
        hash(val)
    except TypeError:
        return ("obj", type(val), id(val))
    return ("val", type(val), val)


def _freeze_packed_inputs(node):
    if isinstance(node, _LeafSpec):
        return ("leaf", node.key)
    if node is None:
        return ("none", None)
    if isinstance(node, collections.abc.Mapping):
        return (
            "map",
            type(node),
            tuple(
                (_freeze_hashable_atom(k), _freeze_packed_inputs(v))
                for k, v in node.items()
            ),
        )
    if isinstance(node, (list, tuple, collections.deque)):
        return (
            "seq",
            type(node),
            getattr(node, "_fields", None),
            tuple(_freeze_packed_inputs(v) for v in node),
        )
    if tree.is_nested(node):
        tree_flatten_fn = getattr(node, "tree_flatten", None)
        if callable(tree_flatten_fn):
            children, aux = tree_flatten_fn()
            return (
                "custom_cls",
                type(node),
                _freeze_packed_inputs(aux),
                tuple(_freeze_packed_inputs(c) for c in children),
            )
        return (
            "custom",
            type(node),
            tuple(
                (
                    tuple(_freeze_hashable_atom(p) for p in path),
                    _freeze_packed_inputs(v),
                )
                for path, v in tree.flatten_with_path(node)
            ),
        )
    return _freeze_hashable_atom(node)


def _is_nested_array(x):
    if isinstance(x, (ONNXTensor, np.ndarray, np.generic)):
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
        self._ort_lock = threading.Lock()
        self._ort_session_cache = {}
        self._ort_state_key = None
        self._ort_session = None
        self._ort_input_names = None
        self._ort_output_structure = None
        self._ort_output_present = None
        self._ort_cache_key = None
        self.test_function = None
        self.predict_function = None

    def _ort_signature(self, x, arrays, providers_key=None):
        """Everything a built session depends on besides the input values.

        * The inputs: their nesting (a model may branch on it), and each
          array's dtype, rank and dimensions. The batch dimension is left
          out because the graph keeps it dynamic.
        * The layers: adding or removing one changes the graph.
        * The weights: they are constants in the graph.
        * The execution providers: changing `keras.device(...)` or
          `KERAS_ORT_PROVIDERS` requires a session bound to those providers.
        """
        specs = [
            _LeafSpec(standardize_dtype(a.dtype), a.ndim, a.shape[1:])
            for a in arrays
        ]
        inputs = _freeze_packed_inputs(tree.pack_sequence_as(x, specs))
        layers = tuple(
            id(layer) for layer in self._flatten_layers(include_self=False)
        )
        if providers_key is None:
            providers_key = provider_cache_key(resolve_providers())
        return inputs, layers, assignment_count(), providers_key

    def _build_ort_bundle(self, x, arrays, resolved_providers):
        """Traces the model and builds an isolated session bundle."""
        from keras_onnxruntime.src.compiler.tracing import tracing_scope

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
        output_present = [output is not None for output in flat_outputs]
        session, input_names = build_session(
            placeholders,
            [output for output in flat_outputs if output is not None],
            providers=resolved_providers,
        )
        output_structure = tree.map_structure(lambda _: None, outputs)
        return session, input_names, output_structure, output_present

    def _record_active_bundle(self, cache_key, bundle):
        session, input_names, output_structure, output_present = bundle
        state_key = cache_key[1:3]
        if self._ort_state_key is not None and state_key != self._ort_state_key:
            self._ort_session_cache.clear()
        self._ort_state_key = state_key
        self._ort_session_cache[cache_key] = bundle
        self._ort_session = session
        self._ort_input_names = input_names
        self._ort_output_structure = output_structure
        self._ort_output_present = output_present
        self._ort_cache_key = cache_key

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
        # Resolve and validate execution providers once up front before tracing.
        resolved_providers = resolve_providers()
        providers_key = provider_cache_key(resolved_providers)
        arrays = [convert_to_tensor(a) for a in tree.flatten(x)]
        sig_key = self._ort_signature(x, arrays, providers_key=providers_key)
        with self._ort_lock:
            bundle = self._ort_session_cache.get(sig_key)
            if bundle is not None:
                self._ort_session = bundle[0]
                self._ort_input_names = bundle[1]
                self._ort_output_structure = bundle[2]
                self._ort_output_present = bundle[3]
                self._ort_cache_key = sig_key
        if bundle is None:
            bundle = self._build_ort_bundle(x, arrays, resolved_providers)
            # Re-read signature after tracing: building an unbuilt model
            # creates weights.
            post_key = self._ort_signature(
                x, arrays, providers_key=providers_key
            )
            with self._ort_lock:
                self._record_active_bundle(post_key, bundle)
        session, input_names, output_structure, output_present = bundle
        results = iter(run_session(session, input_names, arrays))
        flat_outputs = [
            next(results) if present else None for present in output_present
        ]
        return tree.pack_sequence_as(output_structure, flat_outputs)

    def _symbolic_build(self, data_batch):
        model_unbuilt = not all(layer.built for layer in self._flatten_layers())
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
                    return KerasTensor(v.shape, cap_to_32bit(v.dtype))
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
        self._assert_compile_called("evaluate")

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
            epoch_iterator.reset()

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
