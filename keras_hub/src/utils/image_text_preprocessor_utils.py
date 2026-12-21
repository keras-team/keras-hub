"""Shared `_call_python`/`_call_tf` helpers for image-text preprocessors."""

import keras

from keras_hub.src.utils.tensor_utils import ascii_lower_python_strings
from keras_hub.src.utils.tensor_utils import convert_preprocessing_numeric
from keras_hub.src.utils.tensor_utils import prepare_python_text_inputs
from keras_hub.src.utils.tensor_utils import tf


def pack_image_text_inputs(
    layer, prompts, images, y, sample_weight, sequence_length
):
    """Tokenize prompts, convert images/labels, and pack preprocessor outputs.

    `convert_preprocessing_numeric` is a no-op on the TF route because
    `@preprocessing_function` runs `_call_tf` inside `no_convert_scope()`, so
    callers on the TF route must be decorated with `@preprocessing_function`.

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
    images, y, sample_weight = convert_preprocessing_numeric(
        (images, y, sample_weight)
    )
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
    prompts, use_tf = prepare_python_text_inputs(
        x["prompts"], layer.tokenizer, normalize, normalizer=normalizer
    )
    if use_tf:
        return layer._call_tf(
            x, y, sample_weight, sequence_length=sequence_length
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
