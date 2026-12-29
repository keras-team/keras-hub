"""Reference parity checks for transformers checkpoint converters.

The machinery behind `TestCase.run_reference_parity_test`. A tiny
transformers model is built from a small config, every saved tensor is
redrawn from a keyed random generator, and the checkpoint is loaded through
keras-hub's converter. Both models then run on the
same inputs and their outputs are compared position by position.

torch, transformers and safetensors are imported inside functions, so that
importing this module needs none of them.
"""

import contextlib
import hashlib
import math
import os
import random
import tempfile
import traceback

import keras
import numpy as np

from keras_hub.src.models.backbone import Backbone

# Largest per-position error of a correct port, relative to the scale of the
# output (see `per_position_error`). Over the 18 families on three backends,
# on macOS CPUs, the float32 noise of correct ports measured at most 1.1e-5
# under revealing (Mixtral on TensorFlow). Against a float64 reference, the
# rounding errors of the two sides add up to at most 1.7e-5 under revealing
# (Mixtral), so kernels that round as much keep a margin of 6 times. Qwen3
# and XLM-RoBERTa measure 1.5e-5 and 1.1e-5 under revealing, but not from
# noise: that is what their known epsilon defects leave, the same on every
# backend, and it drops to 2.3e-6 and 1.6e-6 once the defect is fixed.
PARITY_THRESHOLD = 1e-4
# The negative control must move every output by more than this.
NEGATIVE_CONTROL_MIN_ERROR = 1e-2
# Where to look first when the outputs differ.
FAILURE_HINT = (
    "Weights drawn at full scale: look for a swapped, transposed or "
    "mis-split tensor, layers in the wrong order, or a computation that "
    "differs from transformers (an activation, an attention scale, mask "
    "or window, a position encoding)."
)
# Length of the four input rows, long enough for every padding pattern.
SEQUENCE_LENGTH = 17
# Input ids are drawn from [MIN_TOKEN_ID, vocab_size), so that no special
# token id set in a config appears in the inputs.
MIN_TOKEN_ID = 5
# Seeds the weight draws, the inputs and the Keras initializers.
SEED = 0

STATUS_TEXT = {
    "shape": "shapes differ",
    "nonfinite_keras": "NaN or inf in the Keras output",
    "nonfinite_reference": "NaN or inf in the reference output",
    "missing_keras": "missing from Keras output",
    "missing_reference": "missing from reference output",
}


def judge_checks(comparisons):
    """Judges the parity checks.

    `comparisons` maps each check that ran to the comparison of its
    outputs.

    Returns:
        A list of strings: the failures, each with a hint.
    """
    if "revealing" not in comparisons:
        return []
    failure = check_parity(comparisons["revealing"])
    if failure is None:
        return []
    return [f"revealing: {failure}\n  {FAILURE_HINT}"]


def unit_draw(seed, key, shape):
    """Draws zero-mean, unit-variance noise keyed by `seed` and `key`.

    The generator is seeded from the SHA-256 of the key, and each value is
    the sum of four raw 53-bit integers, centred and scaled, so the draw is
    the same on every platform and numpy version.
    """
    digest = hashlib.sha256(f"{int(seed)}\x00{key}".encode("utf-8")).digest()
    generator = np.random.PCG64(int.from_bytes(digest[:16], "little"))
    size = int(np.prod(shape))
    raw = generator.random_raw(4 * size).reshape(4, size)
    raw >>= np.uint64(11)
    total = raw.sum(axis=0, dtype=np.uint64)
    draw = (total.astype("float64") * 2.0**-53 - 2.0) * np.sqrt(3.0)
    return draw.reshape(shape)


def read_safetensors(path):
    """Returns `(tensors, metadata)` of a safetensors file."""
    from safetensors import safe_open

    with safe_open(path, framework="np") as file:
        tensors = {key: file.get_tensor(key) for key in file.keys()}
        return tensors, file.metadata()


def marker_roles(model, directory):
    """Finds where each saved tensor comes from, with one marker save.

    `model` must be disposable: every float parameter and persistent buffer is
    overwritten in place with its own integer code, the model is saved to
    `directory`, and the codes are read back. Tied tensors share a storage and
    so a code. Returns a dict from saved key to `(kind, attribute)`, with kind
    `"parameter"` or `"buffer"`, or to `None` for an empty or integer tensor.
    """
    import torch

    state_keys = set(model.state_dict())
    sources, seen = {}, set()
    with torch.no_grad():
        for module_name, module in model.named_modules():
            prefix = f"{module_name}." if module_name else ""
            tensors = [
                ("parameter", name, tensor)
                for name, tensor in module.named_parameters(recurse=False)
            ] + [
                ("buffer", name, tensor)
                for name, tensor in module.named_buffers(recurse=False)
                if prefix + name in state_keys
            ]
            for kind, name, tensor in tensors:
                if (
                    not tensor.dtype.is_floating_point
                    or tensor.numel() == 0
                    or tensor.data_ptr() in seen
                ):
                    continue
                seen.add(tensor.data_ptr())
                code = len(sources) + 1
                sources[code] = (kind, name)
                tensor.fill_(code)
        model.save_pretrained(directory)
    marked, _ = read_safetensors(os.path.join(directory, "model.safetensors"))
    roles = {}
    for key, value in marked.items():
        if value.size == 0 or not np.issubdtype(value.dtype, np.floating):
            roles[key] = None
            continue
        first = value.flat[0]
        code = float(first)
        if not np.all(value == first) or code not in sources:
            raise ValueError(
                f"Cannot tell which module the saved tensor `{key}` comes from."
            )
        roles[key] = sources[int(code)]
    return roles


def redraw(path, roles):
    """Rewrites a safetensors file with keyed random values.

    Matrices get `min(0.6, 1.2 / sqrt(min(shape[0], shape[-1])))` times a
    unit draw. Vectors get their constructed value (if constant, else 0) plus
    0.25 times a unit draw. Running statistics are redrawn; other buffers
    are kept. The metadata, which holds the aliases of tied weights, is
    kept.
    """
    from safetensors.numpy import save_file

    tensors, metadata = read_safetensors(path)
    for key in sorted(tensors):
        value, role = tensors[key], roles[key]
        if role is None:
            continue
        kind, name = role
        if kind == "buffer":
            if name == "running_var":
                noise = unit_draw(SEED, key, value.shape) / np.sqrt(12.0)
                new_value = 0.5 + np.clip(noise + 0.5, 0.0, 1.0)
            elif name == "running_mean":
                new_value = 0.25 * unit_draw(SEED, key, value.shape)
            else:
                continue
        else:
            noise = unit_draw(SEED, key, value.shape)
            if value.ndim >= 2:
                std = 1.2 / np.sqrt(min(value.shape[0], value.shape[-1]))
                new_value = min(0.6, std) * noise
            else:
                flat = value.ravel()
                constant = bool(np.all(flat == flat[0]))
                new_value = (float(flat[0]) if constant else 0.0) + 0.25 * noise
        tensors[key] = np.asarray(new_value).astype(value.dtype)
    save_file(tensors, path, metadata=metadata)


@contextlib.contextmanager
def _seeded_python_random(seed):
    """Seeds Python's `random` module locally and restores its state."""
    state = random.getstate()
    random.seed(seed)
    try:
        yield
    finally:
        random.setstate(state)


def build_reference(reference_class, config, directory):
    """Saves a tiny reference model to `directory`; returns it reloaded.

    The model is built from `config` and saved with `save_pretrained`. Its
    weights are redrawn, and it is loaded again in float32 with the library
    default attention implementation.
    """
    import torch
    import transformers

    model_class = getattr(transformers, reference_class)
    reference_config = model_class.config_class(**config)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        model = model_class(reference_config).eval()
        model.save_pretrained(directory)
        with tempfile.TemporaryDirectory() as scratch:
            roles = marker_roles(model, scratch)
        del model
        path = os.path.join(directory, "model.safetensors")
        redraw(path, roles)
        model, info = model_class.from_pretrained(
            directory,
            dtype=torch.float32,
            local_files_only=True,
            output_loading_info=True,
        )
    for name in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        if info.get(name):
            raise ValueError(
                f"Reloading the reference gave {name}: {sorted(info[name])}"
            )
    return model.eval()


def text_inputs(vocabulary_size):
    """Returns `(token_ids, padding_mask)`, four rows of `SEQUENCE_LENGTH`.

    Row 0 is all valid, row 1 is right-padded, row 2 is left-padded and row
    3 has a hole and right padding.
    """
    rng = np.random.default_rng(SEED)
    shape = (4, SEQUENCE_LENGTH)
    token_ids = rng.integers(MIN_TOKEN_ID, vocabulary_size, size=shape)
    padding_mask = np.ones(shape, dtype="int32")
    padding_mask[1, 11:] = 0
    padding_mask[2, :6] = 0
    padding_mask[3, 3:6] = 0
    padding_mask[3, 14:] = 0
    return token_ids.astype("int32"), padding_mask


def keras_inputs(backbone, token_ids, padding_mask):
    """Returns the inputs of `backbone`, with segment ids if it takes them.

    Segment ids are 0 in the first half of each row and 1 in the second.
    """
    segment_ids = np.zeros_like(token_ids)
    segment_ids[:, SEQUENCE_LENGTH // 2 :] = 1
    inputs = {
        "token_ids": token_ids,
        "padding_mask": padding_mask,
        "segment_ids": segment_ids,
    }
    return {name: inputs[name] for name in backbone.input if name in inputs}


def reference_outputs(model, inputs, include_logits=False):
    """Runs the reference on Keras-style inputs; returns numpy outputs.

    `hidden` is the last hidden state of the base model, `pooled` its pooled
    output if it has one, and `logits` the output of the head when
    `include_logits` is true and the model has a head.
    """
    import torch

    kwargs = {
        "input_ids": torch.tensor(inputs["token_ids"], dtype=torch.long),
        "attention_mask": torch.tensor(
            inputs["padding_mask"], dtype=torch.long
        ),
    }
    if "segment_ids" in inputs:
        kwargs["token_type_ids"] = torch.tensor(
            inputs["segment_ids"], dtype=torch.long
        )
    outputs = {}
    with torch.no_grad():
        base_outputs = model.base_model(**kwargs)
        outputs["hidden"] = base_outputs.last_hidden_state.numpy()
        if getattr(base_outputs, "pooler_output", None) is not None:
            outputs["pooled"] = base_outputs.pooler_output.numpy()
        if include_logits and model.base_model is not model:
            logits = getattr(model(**kwargs), "logits", None)
            if logits is not None:
                outputs["logits"] = logits.numpy()
    return outputs


def keras_outputs(backbone, task, inputs):
    """Runs the Keras models; returns numpy outputs named as the reference."""
    outputs = {}
    backbone_outputs = backbone(inputs, training=False)
    if isinstance(backbone_outputs, dict):
        outputs["hidden"] = backbone_outputs["sequence_output"]
        if "pooled_output" in backbone_outputs:
            outputs["pooled"] = backbone_outputs["pooled_output"]
    else:
        outputs["hidden"] = backbone_outputs
    if task is not None:
        outputs["logits"] = task(inputs, training=False)
    return {k: keras.ops.convert_to_numpy(v) for k, v in outputs.items()}


def per_position_error(keras_output, reference_output, padding_mask=None):
    """Compares two outputs position by position, in float64.

    At each position where `padding_mask` (shape `(batch, positions)`, if
    given) is not 0, the largest absolute difference is divided by the root
    mean square of the reference at that position, so that the error does
    not depend on the scale of the output. Where the reference is zero, the
    output must be zero too. The error is the largest of these values.

    Returns:
        A tuple `(status, error)`: `status` is `"ok"`, `"shape"`,
        `"nonfinite_keras"` or `"nonfinite_reference"`, and `error` is a
        float if `status` is `"ok"`, else `None`.
    """
    keras_output = np.asarray(keras_output, dtype="float64")
    reference_output = np.asarray(reference_output, dtype="float64")
    if keras_output.shape != reference_output.shape:
        return "shape", None
    if padding_mask is not None:
        valid = np.asarray(padding_mask).astype(bool)
        keras_output = keras_output[valid]
        reference_output = reference_output[valid]
    if not np.isfinite(reference_output).all():
        return "nonfinite_reference", None
    if not np.isfinite(keras_output).all():
        return "nonfinite_keras", None
    width = reference_output.shape[-1]
    keras_output = keras_output.reshape(-1, width)
    reference_output = reference_output.reshape(-1, width)
    rms = np.sqrt(np.mean(reference_output**2, axis=-1))
    difference = np.abs(keras_output - reference_output).max(axis=-1)
    error = difference / np.maximum(rms, np.finfo("float64").tiny)
    return "ok", float(error.max())


def compare_outputs(keras_outputs, reference_outputs, padding_mask):
    """Returns `{name: (status, error)}` for `hidden` and all outputs."""
    names = dict.fromkeys(("hidden", *reference_outputs, *keras_outputs))
    comparison = {}
    for name in names:
        if name not in reference_outputs:
            comparison[name] = ("missing_reference", None)
        elif name not in keras_outputs:
            comparison[name] = ("missing_keras", None)
        else:
            reference = reference_outputs[name]
            comparison[name] = per_position_error(
                keras_outputs[name],
                reference,
                padding_mask if np.ndim(reference) == 3 else None,
            )
    return comparison


def largest_error(comparison):
    """Returns the largest error of a comparison; inf if empty or invalid."""
    return max(
        (
            error if status == "ok" and math.isfinite(error) else float("inf")
            for status, error in comparison.values()
        ),
        default=float("inf"),
    )


def check_parity(comparison):
    """Returns `None` if all outputs are within the threshold."""
    if largest_error(comparison) <= PARITY_THRESHOLD:
        return None
    return (
        f"per-position error above {PARITY_THRESHOLD:.0e}: "
        f"{format_comparison(comparison)}"
    )


def format_comparison(comparison):
    """Formats a comparison as, e.g., `"hidden 1.23e-06, logits 3.40e-06"`."""
    return ", ".join(
        f"{name} {error:.2e}"
        if status == "ok"
        else f"{name}: {STATUS_TEXT[status]}"
        for name, (status, error) in comparison.items()
    )


def load_model(directory, task_cls=None):
    """Loads a checkpoint as a user would; returns `(backbone, task)`."""
    with _seeded_python_random(SEED):
        if task_cls is None:
            return Backbone.from_preset(directory), None
        task = task_cls.from_preset(directory, preprocessor=None)
    return task.backbone, task


def describe_load_failure(load_call, error):
    """Describes an exception raised by `from_preset`.

    Prints the exception chain, with up to the last three frames outside
    this file for each exception.
    """
    import transformers

    lines = []
    prefix = f"load: `{load_call}` raised "
    exc = traceback.TracebackException.from_exception(error, compact=True)
    while exc is not None:
        lines.append(prefix + "".join(exc.format_exception_only()).rstrip())
        frames = [frame for frame in exc.stack if frame.filename != __file__]
        lines += [
            line.rstrip("\n") for line in traceback.format_list(frames[-3:])
        ]
        if exc.__cause__ is not None:
            exc = exc.__cause__
            prefix = "Caused by: "
        elif not exc.__suppress_context__ and exc.__context__ is not None:
            exc = exc.__context__
            prefix = "During handling of: "
        else:
            exc = None
    lines.append(
        "  The checkpoint was written by `save_pretrained` of transformers "
        f"{transformers.__version__}. No check after the load ran."
    )
    return "\n".join(lines)


def checked_load(directory, backbone_cls, task_cls):
    """Loads a checkpoint.

    Returns a tuple `(backbone, task, problem)`. `problem` describes
    an exception raised by `from_preset`, or a load that returned other
    classes than `backbone_cls` and `task_cls`; it is `None` if the load
    worked.
    """
    load_call = f"{(task_cls or Backbone).__name__}.from_preset"
    try:
        backbone, task = load_model(directory, task_cls)
    except Exception as e:
        return None, None, describe_load_failure(load_call, e)
    loaded = (type(backbone), type(task) if task_cls else None)
    wanted = (backbone_cls, task_cls)
    problem = None
    if loaded != wanted:
        problem = (
            f"load: `{load_call}` returned "
            f"{' and '.join(c.__name__ for c in loaded if c)}, expected "
            f"{' and '.join(c.__name__ for c in wanted if c)}."
        )
    return backbone, task, problem


def check_negative_control(backbone, task, inputs, reference, padding_mask):
    """Rolls the rows of the token embedding by one and compares again.

    Returns `(error, problems)`: the smallest per-output error with the rows
    rolled (or `inf` if the comparison is invalid), and a problem if the
    comparison is invalid or any output is not above
    `NEGATIVE_CONTROL_MIN_ERROR`. If the backbone has no token embedding,
    returns `0.0` and reports the missing layer.
    """
    token_embedding = backbone.token_embedding
    if token_embedding is None:
        return 0.0, ["negative control: backbone has no token embedding."]
    embeddings = token_embedding.embeddings
    original = np.array(keras.ops.convert_to_numpy(embeddings.value))
    embeddings.assign(np.roll(original, 1, axis=0))
    try:
        rolled = keras_outputs(backbone, task, inputs)
    finally:
        embeddings.assign(original)
    comparison = compare_outputs(rolled, reference, padding_mask)
    if not math.isfinite(largest_error(comparison)):
        return float("inf"), [
            f"negative control: invalid comparison after rolling "
            f"`{embeddings.path}`: {format_comparison(comparison)}"
        ]
    name, (_, error) = min(comparison.items(), key=lambda item: item[1][1])
    if error > NEGATIVE_CONTROL_MIN_ERROR:
        return error, []
    return error, [
        f"negative control: rolling the rows of `{embeddings.path}` moved "
        f"{name} by only {error:.2e} (needs more than "
        f"{NEGATIVE_CONTROL_MIN_ERROR:.0e}). The comparison is blind: a bug "
        "in the parity test machinery, not in the model."
    ]


def run_checks(
    model_type,
    reference_class,
    config,
    backbone_cls,
    task_cls,
    directory,
):
    """Runs the parity checks of one `model_type`.

    The arguments are those of `TestCase.run_reference_parity_test`, and
    `directory` is an empty directory for the checkpoints. Returns a tuple
    `(problems, comparisons, notes)`: the failures other than a parity
    failure (a failed load,
    a wrong test argument, test machinery that does not work), the
    comparison of the outputs under each check that ran, and what was
    measured.
    """
    problems, comparisons, notes = [], {}, []
    path = os.path.join(directory, "revealing")
    model = build_reference(reference_class, config, path)
    saved_model_type = model.config.model_type
    if saved_model_type != model_type:
        problems.append(
            f"`{reference_class}` saves model_type `{saved_model_type}`, not "
            f"`{model_type}`."
        )
        return problems, comparisons, notes
    token_ids, padding_mask = text_inputs(model.config.vocab_size)

    # Every Keras load and call runs on the CPU: on a GPU, JAX and
    # TensorFlow compute float32 matmuls in reduced precision by default.
    with keras.device("cpu"):
        backbone, task, problem = checked_load(path, backbone_cls, task_cls)
        if problem is not None:
            problems.append(problem)
            return problems, comparisons, notes
        inputs = keras_inputs(backbone, token_ids, padding_mask)
        reference = reference_outputs(
            model, inputs, include_logits=task_cls is not None
        )
        if task_cls is not None and "logits" not in reference:
            problems.append(
                f"`{reference_class}` has no logits to compare with "
                f"`{task_cls.__name__}`; save a class with a head."
            )
            return problems, comparisons, notes
        outputs = keras_outputs(backbone, task, inputs)
        comparison = compare_outputs(outputs, reference, padding_mask)
        comparisons["revealing"] = comparison
        notes.append(f"revealing: {format_comparison(comparison)}")
        if check_parity(comparison) is None:
            error, control_problems = check_negative_control(
                backbone, task, inputs, reference, padding_mask
            )
            notes.append(f"negative control minimum: {error:.2g}")
            problems += control_problems
        else:
            notes.append("negative control: not run, as no parity check passed")
    return problems, comparisons, notes
