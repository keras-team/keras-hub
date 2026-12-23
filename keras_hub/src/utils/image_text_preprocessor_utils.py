"""Shared `_call_python`/`_call_tf` helpers for image-text preprocessors."""

import keras
import numpy as np
from keras import ops

from keras_hub.src.utils.tensor_utils import ascii_lower_python_strings
from keras_hub.src.utils.tensor_utils import normalize_python_strings
from keras_hub.src.utils.tensor_utils import tf


def _is_empty_prompt(prompts):
    if isinstance(prompts, (list, tuple)):
        return not prompts or all(_is_empty_prompt(x) for x in prompts)
    if isinstance(prompts, np.ndarray):
        return prompts.size == 0
    if tf is not None and isinstance(prompts, tf.RaggedTensor):
        flat = prompts.flat_values.shape
        return prompts.shape[0] == 0 or (
            flat.rank is not None and 0 in tuple(flat)
        )
    if tf is not None and isinstance(prompts, tf.Tensor):
        return prompts.shape.rank is not None and 0 in tuple(prompts.shape)
    if ops.is_tensor(prompts):
        return 0 in tuple(prompts.shape)
    return False


def prepare_python_text_inputs(
    prompts, normalize, *, normalizer=ascii_lower_python_strings
):
    """Validate and normalize text prompts for Python preprocessing.

    Args:
        prompts: Text prompt scalar, sequence, array, or tensor.
        normalize: Apply `normalizer` if `True`; otherwise decode/unwrap only.
        normalizer: Callable applied when `normalize` is `True`.

    Returns:
        Normalized Python string or nested `list` of `str`.

    Raises:
        ValueError: If `prompts` is empty or contains non-string values or
            dtypes.
        UnicodeDecodeError: If byte inputs are not valid UTF-8.
    """
    if _is_empty_prompt(prompts):
        name = type(prompts).__name__
        if hasattr(prompts, "shape") and hasattr(prompts, "dtype"):
            detail = (
                f"{name} (shape={tuple(prompts.shape)}, dtype={prompts.dtype})"
            )
        else:
            detail = name
        raise ValueError(f"Expected string prompts. Received empty {detail}.")
    if not normalize:
        return normalize_python_strings(prompts)
    if normalizer is ascii_lower_python_strings:
        return normalizer(prompts)
    return normalizer(normalize_python_strings(prompts))


def pack_image_text_inputs(
    layer, prompts, images, y, sample_weight, sequence_length
):
    """Tokenize prompts, run `image_converter` if set, and pack outputs.

    Args:
        layer: Preprocessor with `tokenizer`, `packer`, and `image_converter`.
        prompts: Normalized prompts ready for `layer.tokenizer`.
        images: Image input or `None` (skips `image_converter` when `None`).
        y: Optional target labels.
        sample_weight: Optional sample weights.
        sequence_length: Optional sequence length overriding `layer`.

    Returns:
        Packed `(x, y, sample_weight)` outputs via `pack_x_y_sample_weight`.
    """
    tokens = layer.tokenizer(prompts)
    if images is not None and layer.image_converter:
        images = layer.image_converter(images)
    token_ids, padding_mask = layer.packer(
        tokens,
        sequence_length=sequence_length or layer.sequence_length,
        add_start_value=layer.add_start_token,
        add_end_value=layer.add_end_token,
    )
    x = {"token_ids": token_ids, "padding_mask": padding_mask, "images": images}
    return keras.utils.pack_x_y_sample_weight(x, y, sample_weight)


def call_image_text_python(
    layer,
    x,
    y,
    sample_weight,
    sequence_length,
    *,
    normalize,
    normalizer=ascii_lower_python_strings,
):
    """Run eager Python preprocessing for an image-text preprocessor.

    Args:
        layer: Preprocessor with `tokenizer`, `packer`, and `image_converter`.
        x: Input dict containing `"prompts"` and `"images"`.
        y: Optional target labels.
        sample_weight: Optional sample weights.
        sequence_length: Optional sequence length overriding `layer`.
        normalize: Apply `normalizer` to `x["prompts"]` when `True`.
        normalizer: Callable applied when `normalize` is `True`.

    Returns:
        Packed `(x, y, sample_weight)` outputs via `pack_x_y_sample_weight`.
    """
    prompts = prepare_python_text_inputs(
        x["prompts"], normalize, normalizer=normalizer
    )
    return pack_image_text_inputs(
        layer, prompts, x["images"], y, sample_weight, sequence_length
    )


def call_image_text_tf(
    layer,
    x,
    y,
    sample_weight,
    sequence_length,
    *,
    normalize,
    normalizer=None,
):
    """Run TensorFlow preprocessing for an image-text preprocessor.

    Args:
        layer: Preprocessor with `tokenizer`, `packer`, and `image_converter`.
        x: Input dict containing `"prompts"` and `"images"`.
        y: Optional target labels.
        sample_weight: Optional sample weights.
        sequence_length: Optional sequence length overriding `layer`.
        normalize: Apply `normalizer` (or `tf.strings.lower`) to prompts.
        normalizer: Optional callable overriding `tf.strings.lower`.

    Returns:
        Packed `(x, y, sample_weight)` outputs via `pack_x_y_sample_weight`.
    """
    prompts = x["prompts"]
    if isinstance(prompts, tuple):
        prompts = tf.convert_to_tensor(list(prompts))
    if normalize:
        fn = normalizer if normalizer is not None else tf.strings.lower
        prompts = fn(prompts)
    return pack_image_text_inputs(
        layer, prompts, x["images"], y, sample_weight, sequence_length
    )
