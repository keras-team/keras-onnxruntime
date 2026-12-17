import sys

from keras.src import tree
from keras_onnxruntime.src.compiler import is_symbolic
from keras_onnxruntime.src.ops import core
from keras_onnxruntime.src.ops import numpy as numpy_ops
from keras_onnxruntime.src.tensor import wrap_module_eager_outputs


def _swap_batch_timestep(x):
    axes = list(range(len(x.shape)))
    axes[0], axes[1] = 1, 0
    return numpy_ops.transpose(x, axes)


def _unstack_time(x, time_steps, go_backwards):
    steps = [x[i] for i in range(time_steps)]
    if go_backwards:
        steps.reverse()
    return steps


def _expand_mask(mask_t, target_t):
    if tree.is_nested(mask_t):
        raise ValueError(f"mask_t is expected to be tensor, but got {mask_t}")
    if tree.is_nested(target_t):
        raise ValueError(
            f"target_t is expected to be tensor, but got {target_t}"
        )
    rank_diff = len(target_t.shape) - len(mask_t.shape)
    for _ in range(rank_diff):
        mask_t = numpy_ops.expand_dims(mask_t, -1)
    return mask_t


def rnn(
    step_function,
    inputs,
    initial_states,
    go_backwards=False,
    mask=None,
    constants=None,
    unroll=False,
    input_length=None,
    time_major=False,
    zero_output_for_mask=False,
    return_all_outputs=True,
):
    del input_length
    if not time_major:
        inputs = tree.map_structure(_swap_batch_timestep, inputs)

    flattened_inputs = tree.flatten(inputs)
    time_steps = flattened_inputs[0].shape[0]
    if time_steps is None:
        if unroll:
            raise ValueError("Unrolling requires a fixed number of timesteps.")
        if any(is_symbolic(t) for t in flattened_inputs):
            raise NotImplementedError(
                "Dynamic timestep length in symbolic RNN tracing is not "
                "implemented yet for the onnxruntime backend."
            )

    if mask is not None:
        mask = core.convert_to_tensor(mask)
        if mask.dtype != "bool":
            mask = core.cast(mask, "bool")
        if len(mask.shape) == 2:
            mask = numpy_ops.expand_dims(mask, axis=-1)
        if not time_major:
            mask = _swap_batch_timestep(mask)

    constants = tuple(constants) if constants is not None else ()
    states = tuple(initial_states)

    if time_steps == 0:
        sample_in = tree.map_structure(
            lambda t: (
                numpy_ops.zeros_like(t[:1])[0] if t.shape[0] == 0 else t[0]
            ),
            inputs,
        )
        zero_step_out, _ = step_function(sample_in, states + constants)
        last_output = tree.map_structure(numpy_ops.zeros_like, zero_step_out)
        outputs = tree.map_structure(
            lambda o: numpy_ops.zeros((0,) + tuple(o.shape), dtype=o.dtype),
            last_output,
        )
        if not time_major:
            outputs = tree.map_structure(_swap_batch_timestep, outputs)
        return last_output, outputs, list(states)

    if tree.is_nested(inputs):
        unstacked = tree.map_structure(
            lambda t: _unstack_time(t, time_steps, go_backwards), inputs
        )
        flat_unstacked = tree.flatten_up_to(inputs, unstacked)

        def get_step_input(step_idx):
            step_flat = [seq[step_idx] for seq in flat_unstacked]
            return tree.pack_sequence_as(inputs, step_flat)
    else:
        seq_steps = _unstack_time(inputs, time_steps, go_backwards)

        def get_step_input(step_idx):
            return seq_steps[step_idx]

    mask_steps = (
        _unstack_time(mask, time_steps, go_backwards)
        if mask is not None
        else None
    )

    successive_outputs = []
    prev_output = None
    for step_idx in range(time_steps):
        inp = get_step_input(step_idx)
        output, new_states = step_function(inp, tuple(states) + constants)
        new_states = tuple(new_states)

        if mask_steps is not None:
            mask_t = mask_steps[step_idx]
            # Collapse trailing mask dim if >1 via `any`, matching valid token.
            valid_mask = (
                numpy_ops.any(mask_t, axis=-1, keepdims=True)
                if mask_t.shape[-1] != 1
                else mask_t
            )
            if zero_output_for_mask:
                fallback = tree.map_structure(numpy_ops.zeros_like, output)
            elif prev_output is not None:
                fallback = prev_output
            elif unroll:
                fallback = tree.map_structure(numpy_ops.zeros_like, output)
            else:
                state0 = (
                    states[-1][0] if tree.is_nested(states[0]) else states[0]
                )
                fallback = state0

            output = tree.map_structure(
                lambda o, fb: numpy_ops.where(
                    _expand_mask(valid_mask, o), o, fb
                ),
                output,
                fallback,
            )
            flat_states = tree.flatten(states)
            flat_new = tree.flatten(new_states)
            merged_states = [
                numpy_ops.where(_expand_mask(valid_mask, ns), ns, s)
                for s, ns in zip(flat_states, flat_new)
            ]
            states = tuple(tree.pack_sequence_as(states, merged_states))
        else:
            states = new_states

        prev_output = output
        if return_all_outputs:
            successive_outputs.append(output)
        else:
            successive_outputs = [output]

    last_output = successive_outputs[-1]
    if len(successive_outputs) == 1:
        outputs = tree.map_structure(
            lambda o: numpy_ops.expand_dims(o, axis=0), successive_outputs[0]
        )
    else:
        flat_per_t = [tree.flatten(o) for o in successive_outputs]
        stacked_flat = [
            numpy_ops.stack(list(col), axis=0) for col in zip(*flat_per_t)
        ]
        outputs = tree.pack_sequence_as(successive_outputs[0], stacked_flat)

    if not time_major:
        outputs = tree.map_structure(_swap_batch_timestep, outputs)

    return last_output, outputs, list(states)


def lstm(*args, **kwargs):
    raise NotImplementedError


def gru(*args, **kwargs):
    raise NotImplementedError


def bidirectional_lstm(*args, **kwargs):
    raise NotImplementedError


def bidirectional_gru(*args, **kwargs):
    raise NotImplementedError


def cudnn_ok(*args, **kwargs):
    return False


wrap_module_eager_outputs(sys.modules[__name__], exclude=("cudnn_ok",))
